"""
Pure Non-LLM Strategic Diagnosis & Pivot Discovery Engine (`CruxPlanner`).
Takes raw UTF-8 text (`baseline_text`, optional `proposal_text`), runs `CruxBrain` +
Flow/Energy/Diversity search, extracts UTF-8 byte-span bottlenecks & bloat, looks up
matching historical precedents, and returns a locked `CruxPrescription`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F

from crux_model.config import CruxConfig, load_config
from crux_model.data.byte_codec import decode_byte_spans, encode_utf8_bytes
from crux_model.inference.prescription import (
    AxisForecast,
    BottleneckSpan,
    CruxPrescription,
    PivotCandidate,
)
from crux_model.inference.retrieval import PrecedentIndex
from crux_model.models.crux_brain import CruxBrain


def _to_axis_forecast(preds: torch.Tensor, stds: torch.Tensor) -> AxisForecast:
    p = preds.detach().float().cpu().tolist()
    s = stds.detach().float().cpu().tolist()
    return AxisForecast(
        survival_pct=round(float(p[0]) * 100.0, 1),
        survival_std_pct=round(float(s[0]) * 100.0, 1),
        disruption_cd100=round(float(p[1]) * 100.0, 1),
        disruption_std_cd100=round(float(s[1]) * 100.0, 1),
        efficiency_pct=round(float(p[2]) * 100.0, 1),
        efficiency_std_pct=round(float(s[2]) * 100.0, 1),
        composite_pct=round(float(p[3]) * 100.0, 1),
        composite_std_pct=round(float(s[3]) * 100.0, 1),
    )


def _classify_verdict(grave_prob: float, break_prob: float, composite: float) -> str:
    if grave_prob >= 0.55 or composite < 0.38:
        return "GRAVEYARD_RISK"
    if break_prob >= 0.45 or composite >= 0.65:
        return "HIGH_LEVERAGE_CRUX"
    return "BORDERLINE_ME_TOO"


class CruxPlanner:
    def __init__(
        self,
        cfg: CruxConfig,
        model: CruxBrain,
        device: torch.device,
        precedent_index: Optional[PrecedentIndex] = None,
    ):
        self.cfg = cfg
        self.model = model.to(device).eval()
        self.device = device
        self.index = precedent_index

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        config_path: Optional[str | Path] = None,
        index_dir: Optional[str | Path] = None,
        device: Optional[torch.device] = None,
        use_ema: bool = True,
    ) -> "CruxPlanner":
        dev = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(Path(checkpoint_path), map_location=dev, weights_only=False)

        if config_path is not None:
            cfg = load_config(config_path)
        else:
            # Reconstruct config from checkpoint metadata via temporary dict merge
            from crux_model.config import _merge_dataclass, CruxConfig, DataConfig, InferenceConfig, LossConfig, ModelConfig, StageConfig, TrainConfig, TranslatorConfig

            raw_cfg = ckpt.get("config") or {}
            t_raw = dict(raw_cfg.get("train") or {})
            for sn in ("stage1", "stage2", "stage3"):
                if sn in t_raw and isinstance(t_raw[sn], dict):
                    t_raw[sn] = _merge_dataclass(StageConfig, t_raw[sn])
            t_def = TrainConfig()
            train_obj = TrainConfig(**{k: t_raw.get(k, getattr(t_def, k)) for k in TrainConfig.__dataclass_fields__})
            cfg = CruxConfig(
                name=str(raw_cfg.get("name", "crux_loaded")),
                model=_merge_dataclass(ModelConfig, raw_cfg.get("model")),
                data=_merge_dataclass(DataConfig, raw_cfg.get("data")),
                loss=_merge_dataclass(LossConfig, raw_cfg.get("loss")),
                train=train_obj,
                inference=_merge_dataclass(InferenceConfig, raw_cfg.get("inference")),
                translator=_merge_dataclass(TranslatorConfig, raw_cfg.get("translator")),
            )
            cfg.validate()

        model = CruxBrain(cfg.model)
        state = ckpt["ema"] if (use_ema and ckpt.get("ema") is not None) else ckpt["model"]
        model.load_state_dict(state, strict=True)

        idx = PrecedentIndex.load(index_dir) if index_dir is not None else None
        return cls(cfg=cfg, model=model, device=dev, precedent_index=idx)

    @torch.no_grad()
    def diagnose_and_plan(
        self,
        baseline_text: str,
        proposal_text: Optional[str] = None,
        eq_steps: Optional[int] = None,
        num_pivots: Optional[int] = None,
    ) -> CruxPrescription:
        inf = self.cfg.inference
        b_ids_np, b_mask_np = encode_utf8_bytes(baseline_text, self.cfg.data.max_baseline_bytes)
        b_ids = torch.from_numpy(b_ids_np).unsqueeze(0).to(self.device)
        b_mask = torch.from_numpy(b_mask_np).unsqueeze(0).to(self.device)

        has_prop = bool(proposal_text and proposal_text.strip())
        if has_prop:
            p_ids_np, p_mask_np = encode_utf8_bytes(proposal_text, self.cfg.data.max_proposal_bytes)
            p_ids = torch.from_numpy(p_ids_np).unsqueeze(0).to(self.device)
            p_mask = torch.from_numpy(p_mask_np).unsqueeze(0).to(self.device)
            out = self.model.forward_pair(
                baseline_bytes=b_ids,
                baseline_mask=b_mask,
                proposal_bytes=p_ids,
                proposal_mask=p_mask,
                struct_channels=None,
                scalars=None,
                force_drop_struct=True,
                eq_steps=eq_steps or self.cfg.model.eq_steps_eval,
                compute_lm_loss=False,
            )
        else:
            out = self.model.encode_board_only(
                baseline_bytes=b_ids,
                baseline_mask=b_mask,
                eq_steps=eq_steps or self.cfg.model.eq_steps_eval,
            )

        z_board = out["z_board"]
        delta_cur = out["delta"]
        preds_0 = out["preds"][0]
        stds_0 = out["std"][0]
        bprobs_0 = out["bucket_probs"][0].float().cpu().tolist()
        energy_0 = float(out["energy"][0].item())

        # Extract UTF-8 valid human-readable bottleneck, crux, and bloat spans
        bn_raw = decode_byte_spans(
            baseline_text,
            out["byte_bottleneck_board"][0].float().cpu().numpy(),
            max_len=self.cfg.data.max_baseline_bytes,
            top_k=inf.top_bottleneck_spans,
        )
        board_bns = [BottleneckSpan(**sp, role="board_bottleneck") for sp in bn_raw]

        prop_crux_spans = []
        prop_bloat_spans = []
        if has_prop and proposal_text is not None:
            crux_raw = decode_byte_spans(
                proposal_text,
                out["byte_crux_prop"][0].float().cpu().numpy(),
                max_len=self.cfg.data.max_proposal_bytes,
                top_k=inf.top_bottleneck_spans,
            )
            bloat_raw = decode_byte_spans(
                proposal_text,
                out["byte_bloat_prop"][0].float().cpu().numpy(),
                max_len=self.cfg.data.max_proposal_bytes,
                top_k=inf.top_bloat_spans,
            )
            prop_crux_spans = [BottleneckSpan(**sp, role="proposal_crux") for sp in crux_raw]
            prop_bloat_spans = [BottleneckSpan(**sp, role="proposal_bloat") for sp in bloat_raw]

        # Discover K surgical intervention pivots via Flow + Energy/Parsimony/Diversity guidance
        k_pivots = num_pivots or inf.num_pivots
        piv_out = self.model.discover_pivots(
            z_board=z_board,
            num_pivots=k_pivots,
            oversample_factor=inf.oversample_factor,
            flow_steps=inf.flow_steps,
            cfg_scale=inf.cfg_scale,
            guidance_steps=inf.guidance_steps,
            guidance_lr=inf.guidance_lr,
            bloat_weight=inf.guidance_bloat_weight,
            unc_weight=inf.guidance_unc_weight,
            diversity_weight=inf.guidance_diversity_weight,
        )

        # Sort returned pivots by lowest energy
        piv_energies = piv_out["pivot_energies"][0]
        order = torch.argsort(piv_energies, descending=False)
        cur_delta_norm = F.normalize(delta_cur, dim=-1)

        pivots = []
        for rank_i, idx_t in enumerate(order.tolist(), start=1):
            p_delta = piv_out["pivot_deltas"][0, idx_t]
            p_preds = piv_out["pivot_preds"][0, idx_t]
            p_stds = piv_out["pivot_stds"][0, idx_t]
            p_e = float(piv_out["pivot_energies"][0, idx_t].item())
            p_comp = float(piv_out["pivot_complexity"][0, idx_t].item())
            p_bp = piv_out["pivot_bucket_probs"][0, idx_t].float().cpu().tolist()

            nov = float(1.0 - F.cosine_similarity(cur_delta_norm, F.normalize(p_delta.unsqueeze(0), dim=-1)).item())
            win_precs = (
                self.index.search(p_delta, query_board=z_board[0], top_k=2, outcome_filter=2)
                if self.index is not None
                else []
            )
            pivots.append(
                PivotCandidate(
                    rank=rank_i,
                    energy=round(p_e, 4),
                    predicted_complexity_pct=round(p_comp * 100.0, 1),
                    breakthrough_prob_pct=round(float(p_bp[2]) * 100.0, 1),
                    forecast=_to_axis_forecast(p_preds, p_stds),
                    composite_lift_pct=round((float(p_preds[3].item()) - float(preds_0[3].item())) * 100.0, 1),
                    efficiency_lift_pct=round((float(p_preds[2].item()) - float(preds_0[2].item())) * 100.0, 1),
                    disruption_lift_cd100=round((float(p_preds[1].item()) - float(preds_0[1].item())) * 100.0, 1),
                    novelty_vs_proposal=round(max(0.0, nov), 4),
                    matched_win_precedents=win_precs,
                )
            )

        grave_warnings = (
            self.index.search(delta_cur[0], query_board=z_board[0], top_k=inf.top_precedents, outcome_filter=0)
            if self.index is not None
            else []
        )
        break_matches = (
            self.index.search(delta_cur[0], query_board=z_board[0], top_k=inf.top_precedents, outcome_filter=2)
            if self.index is not None
            else []
        )

        verdict = _classify_verdict(float(bprobs_0[0]), float(bprobs_0[2]), float(preds_0[3].item()))
        return CruxPrescription(
            baseline_text=baseline_text,
            proposal_text=proposal_text or "(None provided — open board exploration)",
            verdict_tier=verdict,
            energy=round(energy_0, 4),
            graveyard_prob_pct=round(float(bprobs_0[0]) * 100.0, 1),
            mid_prob_pct=round(float(bprobs_0[1]) * 100.0, 1),
            breakthrough_prob_pct=round(float(bprobs_0[2]) * 100.0, 1),
            equilibrium_ponder_steps=round(float(out["ponder_cost"].item()), 2),
            forecast=_to_axis_forecast(preds_0, stds_0),
            board_bottlenecks=board_bns,
            proposal_crux_spans=prop_crux_spans,
            proposal_bloat_spans=prop_bloat_spans,
            similar_graveyard_warnings=grave_warnings,
            similar_breakthroughs=break_matches,
            surgical_pivots=pivots,
        )
