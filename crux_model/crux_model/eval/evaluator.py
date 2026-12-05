"""
Comprehensive 7-Pillar Evaluation Suite (`CruxEvaluator`) for `급소 (CRUX)`.

Metrics reported:
1. Per-axis MAE, RMSE, Pearson r, Spearman rho (Survival, [-100..+100] Disruption, Efficiency, Composite)
2. Per-domain audit breakdown (`_audit_domain` read STRICTLY here for diagnostic reporting, NEVER fed to model)
3. Graveyard Detection ROC-AUC, PR-AUC & Graveyard False-Positive Rate
4. Twin "Public Execution" Ranking Accuracy (overall + hard surface lookalikes >= 0.45)
5. Adversarial Hype Immunity Audit (composite drift & |delta| under fluff injection)
6. Uncertainty Calibration: Expected Calibration Error (ECE) + corr(pred_std, abs_err)
7. Non-LLM Latent Planner Lift: energy drop, predicted efficiency/composite lift & pivot diversity
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
import torch.nn.functional as F

from crux_model.config import CruxConfig, load_config
from crux_model.data.streaming_dataset import JointCruxDataModule
from crux_model.models.crux_brain import CruxBrain


def _unwrap_model(model):
    while hasattr(model, "module"):
        model = model.module
    return model


def _get_autocast_ctx(device: torch.device, precision: str):
    from contextlib import nullcontext
    if device.type != "cuda" or precision == "fp32":
        return nullcontext()
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    return torch.amp.autocast(device_type="cuda", dtype=dtype)


def _safe_corr(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    if a.size < 3 or np.std(a) < 1e-8 or np.std(b) < 1e-8:
        return 0.0, 0.0
    pr = float(pearsonr(a, b).statistic)
    sr = float(spearmanr(a, b).statistic)
    if math.isnan(pr):
        pr = 0.0
    if math.isnan(sr):
        sr = 0.0
    return pr, sr


def _compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    if probs.size == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        if not mask.any():
            continue
        acc = float(labels[mask].mean())
        conf = float(probs[mask].mean())
        ece += (mask.sum() / probs.size) * abs(acc - conf)
    return float(ece)


def _move_tensor_batch(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    return {
        k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
        for k, v in batch.items()
    }


class CruxEvaluator:
    def __init__(self, cfg: CruxConfig, device: torch.device):
        self.cfg = cfg
        self.device = device
        self.dm = JointCruxDataModule(cfg.data)

    @torch.no_grad()
    def evaluate(
        self,
        model: CruxBrain,
        split: str = "val",
        max_batches: Optional[int] = None,
        run_planner_lift: bool = True,
    ) -> Dict[str, Any]:
        raw = _unwrap_model(model)
        was_training = raw.training
        raw.eval()

        item_loader = self.dm.build_item_loader(
            split=split,
            batch_size=self.cfg.data.item_batch_size,
            enable_hype_aug=True,
            include_audit_domain=True,  # Strictly ONLY read inside post-hoc evaluator
            repeat=False,
        )
        twin_loader = self.dm.build_twin_loader(
            split=split,
            batch_size=self.cfg.data.twin_batch_size,
            min_surface_similarity=0.0,
            hard_twin_boost=1.0,
            include_audit_domain=False,
            repeat=False,
        )

        # Item accumulators
        all_preds: List[np.ndarray] = []
        all_targets: List[np.ndarray] = []
        all_stds: List[np.ndarray] = []
        all_buckets: List[np.ndarray] = []
        all_bucket_probs: List[np.ndarray] = []
        all_energies: List[np.ndarray] = []
        all_domains: List[str] = []

        # Hype accumulators
        hype_comp_drifts: List[np.ndarray] = []
        hype_energy_drifts: List[np.ndarray] = []

        # Planner lift accumulators on graveyard / weak boards
        lift_energy_drops: List[float] = []
        lift_comp_gains: List[float] = []
        lift_eff_gains: List[float] = []
        lift_diversities: List[float] = []

        autocast_ctx = _get_autocast_ctx(self.device, self.cfg.train.precision)

        for b_idx, batch in enumerate(item_loader):
            if max_batches is not None and b_idx >= max_batches:
                break
            domains = list(batch.get("_audit_domain", []))
            tb = _move_tensor_batch(batch, self.device)

            with autocast_ctx:
                out = raw.forward_item(tb, compute_flow=False, compute_hype=True, eq_steps=self.cfg.model.eq_steps_eval)

            preds = out["preds"].float().cpu().numpy()
            targets = tb["targets"].float().cpu().numpy()
            stds = out["std"].float().cpu().numpy()
            b_probs = out["bucket_probs"].float().cpu().numpy()
            buckets = tb["outcome_bucket"].long().cpu().numpy()
            energies = out["energy"].float().cpu().numpy()

            all_preds.append(preds)
            all_targets.append(targets)
            all_stds.append(stds)
            all_buckets.append(buckets)
            all_bucket_probs.append(b_probs)
            all_energies.append(energies)
            if domains:
                all_domains.extend(domains)
            else:
                all_domains.extend(["unknown"] * preds.shape[0])

            if "hype_preds" in out and "hype_energy" in out:
                hp = out["hype_preds"].float().cpu().numpy()
                he = out["hype_energy"].float().cpu().numpy()
                ref_p = out.get("hype_ref_preds", out["preds"]).float().cpu().numpy()
                ref_e = out.get("hype_ref_energy", out["energy"]).float().cpu().numpy()
                hype_comp_drifts.append(hp[:, 3] - ref_p[:, 3])
                hype_energy_drifts.append(he - ref_e)

            # Evaluate Latent Planner Lift on the first few graveyard cases in evaluation
            if run_planner_lift and b_idx < 4:
                weak_mask = (tb["outcome_bucket"] == 0) | (tb["targets"][:, 3] < 0.45)
                if weak_mask.any():
                    weak_idx = torch.nonzero(weak_mask, as_tuple=False).squeeze(-1)[:4]
                    z_b_weak = out["z_board"][weak_idx]
                    orig_comp = out["preds"][weak_idx, 3]
                    orig_eff = out["preds"][weak_idx, 2]
                    orig_e = out["energy"][weak_idx]

                    piv = raw.discover_pivots(
                        z_board=z_b_weak,
                        num_pivots=self.cfg.inference.num_pivots,
                        oversample_factor=1,
                        flow_steps=max(4, min(8, self.cfg.inference.flow_steps)),
                        cfg_scale=self.cfg.inference.cfg_scale,
                        guidance_steps=0,
                    )
                    best_idx = torch.argmin(piv["pivot_energies"], dim=-1)
                    rows = torch.arange(z_b_weak.shape[0], device=z_b_weak.device)
                    best_e = piv["pivot_energies"][rows, best_idx]
                    best_comp = piv["pivot_preds"][rows, best_idx, 3]
                    best_eff = piv["pivot_preds"][rows, best_idx, 2]

                    lift_energy_drops.extend((orig_e - best_e).cpu().tolist())
                    lift_comp_gains.extend((best_comp - orig_comp).cpu().tolist())
                    lift_eff_gains.extend((best_eff - orig_eff).cpu().tolist())

                    K = piv["pivot_deltas"].shape[1]
                    if K > 1:
                        dn = F.normalize(piv["pivot_deltas"], dim=-1)
                        sim = torch.bmm(dn, dn.transpose(1, 2))
                        eye = torch.eye(K, device=dn.device).unsqueeze(0)
                        off = (sim * (1.0 - eye)).sum(dim=(1, 2)) / (K * (K - 1))
                        lift_diversities.extend((1.0 - off).clamp(0.0, 2.0).cpu().tolist())

        # Accumulate Twins
        twin_energy_wins: List[float] = []
        twin_comp_wins: List[float] = []
        twin_surfs: List[float] = []
        twin_abs_egaps: List[float] = []
        twin_exact_ties = 0

        for t_idx, tbatch in enumerate(twin_loader):
            if max_batches is not None and t_idx >= max_batches:
                break
            tb = _move_tensor_batch(tbatch, self.device)
            with autocast_ctx:
                tout = raw.forward_twin(tb, eq_steps=self.cfg.model.eq_steps_eval)
            w_e = tout["win"]["energy"].float()
            l_e = tout["lose"]["energy"].float()
            w_c = tout["win"]["preds"][:, 3].float()
            l_c = tout["lose"]["preds"][:, 3].float()
            twin_energy_wins.extend((w_e < l_e).float().cpu().tolist())
            twin_comp_wins.extend((w_c > l_c).float().cpu().tolist())
            twin_surfs.extend(tb["surface_similarity"].float().cpu().tolist())
            twin_abs_egaps.extend(torch.abs(l_e - w_e).cpu().tolist())
            twin_exact_ties += int((w_e == l_e).sum().item())

        preds_np = np.concatenate(all_preds, axis=0) if all_preds else np.zeros((0, 4), dtype=np.float32)
        targets_np = np.concatenate(all_targets, axis=0) if all_targets else np.zeros((0, 4), dtype=np.float32)
        stds_np = np.concatenate(all_stds, axis=0) if all_stds else np.zeros((0, 4), dtype=np.float32)
        buckets_np = np.concatenate(all_buckets, axis=0) if all_buckets else np.zeros((0,), dtype=np.int64)
        bprobs_np = np.concatenate(all_bucket_probs, axis=0) if all_bucket_probs else np.zeros((0, 3), dtype=np.float32)

        # 1. Per-axis metrics
        axis_names = ["survival", "disruption", "efficiency", "composite"]
        axis_metrics: Dict[str, Dict[str, float]] = {}
        for j, aname in enumerate(axis_names):
            if preds_np.shape[0] > 0:
                p = preds_np[:, j]
                y = targets_np[:, j]
                err = p - y
                mae = float(np.abs(err).mean())
                rmse = float(np.sqrt((err ** 2).mean()))
                pr, sr = _safe_corr(p, y)
            else:
                mae = rmse = pr = sr = 0.0
            axis_metrics[aname] = {
                "mae": round(mae, 5),
                "mae_100": round(mae * 100.0, 2),
                "rmse_100": round(rmse * 100.0, 2),
                "pearson_r": round(pr, 4),
                "spearman_rho": round(sr, 4),
            }

        # 2. Per-domain audit breakdown
        domain_metrics: Dict[str, Dict[str, Any]] = {}
        dom_arr = np.array(all_domains, dtype=object)
        for dom in sorted(set(all_domains)):
            mask = dom_arr == dom
            n_d = int(mask.sum())
            if n_d == 0:
                continue
            d_mae = float(np.abs(preds_np[mask, 3] - targets_np[mask, 3]).mean()) * 100.0
            d_pr, _ = _safe_corr(preds_np[mask, 3], targets_np[mask, 3])
            domain_metrics[dom] = {
                "n": n_d,
                "composite_mae_100": round(d_mae, 2),
                "composite_pearson_r": round(d_pr, 4),
            }

        # 3. Graveyard Detection AUC & False-Positive Rate
        is_graveyard = (buckets_np == 0).astype(np.int64)
        grave_prob = bprobs_np[:, 0] if bprobs_np.shape[0] > 0 else np.zeros((0,))
        if is_graveyard.size > 0 and 0 < is_graveyard.sum() < is_graveyard.size:
            grave_roc_auc = float(roc_auc_score(is_graveyard, grave_prob))
            grave_pr_auc = float(average_precision_score(is_graveyard, grave_prob))
        else:
            grave_roc_auc = 0.5
            grave_pr_auc = float(is_graveyard.mean()) if is_graveyard.size else 0.0

        grave_mask = buckets_np == 0
        if grave_mask.any():
            fp_rate_70 = float((preds_np[grave_mask, 3] >= 0.70).mean())
            fp_rate_55 = float((preds_np[grave_mask, 3] >= 0.55).mean())
        else:
            fp_rate_70 = fp_rate_55 = 0.0

        # 4. Twin ranking
        twin_e_arr = np.array(twin_energy_wins, dtype=np.float64)
        twin_c_arr = np.array(twin_comp_wins, dtype=np.float64)
        twin_s_arr = np.array(twin_surfs, dtype=np.float64)
        twin_acc_overall = float(twin_e_arr.mean()) if twin_e_arr.size else 0.0
        twin_comp_acc = float(twin_c_arr.mean()) if twin_c_arr.size else 0.0
        hard_mask = twin_s_arr >= 0.45
        twin_acc_hard = float(twin_e_arr[hard_mask].mean()) if hard_mask.any() else twin_acc_overall
        median_abs_egap = float(np.median(twin_abs_egaps)) if twin_abs_egaps else 0.0

        # 5. Hype immunity
        if hype_comp_drifts:
            h_cd = np.concatenate(hype_comp_drifts)
            h_ed = np.concatenate(hype_energy_drifts)
            hype_signed_drift = float(h_cd.mean())
            hype_abs_drift = float(np.abs(h_cd).mean())
            hype_energy_abs = float(np.abs(h_ed).mean())
        else:
            hype_signed_drift = hype_abs_drift = hype_energy_abs = 0.0

        # 6. Calibration
        is_breakthrough = (buckets_np == 2).astype(np.float64)
        win_prob = bprobs_np[:, 2] if bprobs_np.shape[0] > 0 else np.zeros((0,))
        ece_win = _compute_ece(win_prob, is_breakthrough)
        if preds_np.shape[0] > 3:
            abs_err_mean = np.abs(preds_np - targets_np).mean(axis=-1)
            std_mean = stds_np.mean(axis=-1)
            unc_err_corr, _ = _safe_corr(std_mean, abs_err_mean)
        else:
            unc_err_corr = 0.0

        # 7. Planner lift
        planner_stats = {
            "num_boards_tested": len(lift_energy_drops),
            "mean_energy_drop": round(float(np.mean(lift_energy_drops)), 4) if lift_energy_drops else 0.0,
            "mean_composite_lift_100": round(float(np.mean(lift_comp_gains)) * 100.0, 2) if lift_comp_gains else 0.0,
            "mean_efficiency_lift_100": round(float(np.mean(lift_eff_gains)) * 100.0, 2) if lift_eff_gains else 0.0,
            "mean_pivot_diversity": round(float(np.mean(lift_diversities)), 4) if lift_diversities else 0.0,
        }

        # Unified selection score for checkpointing (`ckpt_best.pt`)
        selection_score = (
            twin_acc_overall * 1.5
            + grave_roc_auc * 1.0
            + (1.0 - axis_metrics["composite"]["mae"]) * 1.0
            - fp_rate_55 * 0.8
            - hype_abs_drift * 0.5
        )

        if was_training:
            raw.train()

        return {
            "split": split,
            "n_items": int(preds_np.shape[0]),
            "n_twins": int(twin_e_arr.size),
            "selection_score": round(float(selection_score), 5),
            "axes": axis_metrics,
            "domains_audit_only": domain_metrics,
            "graveyard": {
                "roc_auc": round(grave_roc_auc, 4),
                "pr_auc": round(grave_pr_auc, 4),
                "fp_rate_ge55": round(fp_rate_55, 4),
                "fp_rate_ge70": round(fp_rate_70, 4),
            },
            "twins": {
                "energy_rank_acc": round(twin_acc_overall, 4),
                "composite_rank_acc": round(twin_comp_acc, 4),
                "hard_twin_rank_acc_ge045": round(twin_acc_hard, 4),
                "hard_twin_count": int(hard_mask.sum()),
                "median_abs_energy_gap": round(median_abs_egap, 5),
                "exact_ties": int(twin_exact_ties),
            },
            "hype_immunity": {
                "mean_signed_composite_drift_100": round(hype_signed_drift * 100.0, 3),
                "mean_abs_composite_drift_100": round(hype_abs_drift * 100.0, 3),
                "mean_abs_energy_drift": round(hype_energy_abs, 4),
            },
            "calibration": {
                "breakthrough_ece": round(ece_win, 4),
                "uncertainty_error_pearson_r": round(unc_err_corr, 4),
            },
            "planner_lift": planner_stats,
        }


def format_eval_markdown(report: Dict[str, Any]) -> str:
    lines = [
        f"# CRUX Evaluation Report (`split={report['split']}`)",
        f"- Items evaluated: **{report['n_items']:,}** | Twins evaluated: **{report['n_twins']:,}**",
        f"- Model Selection Score: **{report['selection_score']:.4f}**\n",
        "## 1. Per-Axis Forecast Quality",
        "| Axis | MAE (x100) | RMSE (x100) | Pearson r | Spearman rho |",
        "|---|---:|---:|---:|---:|",
    ]
    for ax, v in report["axes"].items():
        lines.append(
            f"| {ax} | {v['mae_100']:.2f} | {v['rmse_100']:.2f} | {v['pearson_r']:.4f} | {v['spearman_rho']:.4f} |"
        )
    g = report["graveyard"]
    t = report["twins"]
    h = report["hype_immunity"]
    c = report["calibration"]
    p = report["planner_lift"]
    lines.extend([
        "\n## 2. Graveyard / Twin / Hype / Calibration / Planner Diagnostics",
        f"- **Graveyard ROC-AUC**: {g['roc_auc']:.4f} | PR-AUC: {g['pr_auc']:.4f} | FP>=55%: {g['fp_rate_ge55']:.2%} | FP>=70%: {g['fp_rate_ge70']:.2%}",
        f"- **Twin Ranking Accuracy**: Energy `{t['energy_rank_acc']:.2%}` | Composite `{t['composite_rank_acc']:.2%}` | Hard Twins (>=0.45 sim, n={t['hard_twin_count']}) `{t['hard_twin_rank_acc_ge045']:.2%}`",
        f"- **Hype Immunity**: Signed Drift `{h['mean_signed_composite_drift_100']:+.2f}` pts | Abs Drift `{h['mean_abs_composite_drift_100']:.2f}` pts",
        f"- **Calibration**: Breakthrough ECE `{c['breakthrough_ece']:.4f}` | Corr(Uncertainty, Error) `{c['uncertainty_error_pearson_r']:.4f}`",
        f"- **Latent Planner Lift** (n={p['num_boards_tested']}): Energy Drop `{p['mean_energy_drop']:+.4f}` | Comp Lift `{p['mean_composite_lift_100']:+.2f}` pts | Eff Lift `{p['mean_efficiency_lift_100']:+.2f}` pts | Diversity `{p['mean_pivot_diversity']:.4f}`",
        "\n## 3. Per-Domain Post-Hoc Audit Breakdown (Never Fed to Model)",
        "| Domain | N | Composite MAE (x100) | Pearson r |",
        "|---|---:|---:|---:|",
    ])
    for dom, v in report["domains_audit_only"].items():
        lines.append(f"| {dom} | {v['n']:,} | {v['composite_mae_100']:.2f} | {v['composite_pearson_r']:.4f} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained CRUX checkpoint")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to .pt checkpoint")
    parser.add_argument("--split", type=str, default="val", choices=["val", "test"])
    parser.add_argument("--max-batches", type=int, default=128)
    parser.add_argument("--output-json", type=str, default=None)
    parser.add_argument("--output-md", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = CruxBrain(cfg.model).to(device)
    from crux_model.train.checkpoint import load_checkpoint
    load_checkpoint(args.checkpoint, model, map_location=device)

    ev = CruxEvaluator(cfg, device)
    report = ev.evaluate(model, split=args.split, max_batches=args.max_batches)
    md = format_eval_markdown(report)
    print(md, flush=True)

    if args.output_json:
        p = Path(args.output_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.output_md:
        p = Path(args.output_md)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(md, encoding="utf-8")


if __name__ == "__main__":
    main()
