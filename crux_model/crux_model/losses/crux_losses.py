"""
Multi-Objective Loss & Latent-GRPO Reward Engine for `급소 (CRUX)`:
1. Calibrated Heteroscedastic 4-Axis Regression (Survival, [-1,+1] Disruption, Efficiency, Composite)
2. Graveyard-Asymmetric Focal Classification + False-Positive Dead-Idea Penalty
3. Twin 'Public Execution' Contrastive Ranking & Axis-Delta Consistency + Diff Alignment
4. JEPA / VICReg Anti-Collapse Regularization (variance + covariance decorrelation)
5. Adversarial Hype-Vaccination Invariance Loss (asymmetric upward inflation penalty)
6. Auxiliary Byte-Surprise LM + Equilibrium Ponder + Sparsemax Sparsity
7. Winner-Weighted Conditional Rectified Flow Matching + Stage-3 Advantage-Weighted Latent GRPO
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from crux_model.config import LossConfig


class CruxLossEngine(nn.Module):
    def __init__(self, cfg: LossConfig):
        super().__init__()
        self.cfg = cfg
        self.register_buffer(
            "axis_weights",
            torch.tensor(cfg.axis_weights, dtype=torch.float32) / (sum(cfg.axis_weights) / 4.0),
            persistent=False,
        )
        self.register_buffer(
            "bucket_weights",
            torch.tensor(cfg.bucket_class_weights, dtype=torch.float32),
            persistent=False,
        )

    def _vicreg_loss(self, z: torch.Tensor) -> torch.Tensor:
        if z.shape[0] < 2:
            return z.new_zeros(())
        zf = z.float()
        std = torch.sqrt(zf.var(dim=0, unbiased=False) + 1e-4)
        std_loss = torch.relu(1.0 - std).mean()

        zc = zf - zf.mean(dim=0, keepdim=True)
        B, D = zc.shape
        cov = (zc.T @ zc) / max(1, B - 1)
        off_diag = cov - torch.diag(torch.diag(cov))
        cov_loss = off_diag.pow(2).sum() / max(1, D)
        return self.cfg.vicreg_std_weight * std_loss + self.cfg.vicreg_cov_weight * cov_loss

    def compute_item_loss(
        self,
        out: Dict[str, torch.Tensor],
        batch: Dict[str, torch.Tensor],
        hype_mult: float = 1.0,
        fp_mult: float = 1.0,
    ) -> Dict[str, torch.Tensor]:
        preds = out["preds"].float()          # [B, 4] -> (surv[0..1], disr[-1..1], eff[0..1], comp[0..1])
        log_var = out["log_var"].float()      # [B, 4]
        targets = batch["targets"].float()    # [B, 4]
        sw = batch["sample_weight"].float().clamp(min=0.1)  # [B]
        bucket = batch["outcome_bucket"].long()             # [B]

        # 1. Calibrated 4-axis SmoothL1 + Shifted Positive Gaussian NLL
        ax_w = self.axis_weights.to(preds.device).view(1, 4)
        sw_2d = sw.unsqueeze(-1)
        sl1 = F.smooth_l1_loss(preds, targets, beta=self.cfg.smooth_l1_beta, reduction="none") * ax_w
        l_sl1 = (sl1 * sw_2d).mean()

        sq_err = (preds - targets).pow(2)
        # +2.0 shifts min possible NLL (0.5 * -4.0 = -2.0) to 0.0 without changing any gradients
        nll = 0.5 * (torch.exp(-log_var) * sq_err + log_var) + 2.0
        l_nll = (nll * ax_w * sw_2d).mean()
        l_reg = self.cfg.w_reg_smooth_l1 * l_sl1 + self.cfg.w_reg_nll * l_nll

        # 2. Graveyard-Asymmetric Focal Cross-Entropy + False-Positive Graveyard Penalty
        ce = F.cross_entropy(out["bucket_logits"].float(), bucket, reduction="none")
        pt = torch.exp(-ce.clamp(max=20.0))
        bw = self.bucket_weights.to(preds.device)[bucket]
        l_focal = (((1.0 - pt) ** self.cfg.focal_gamma) * ce * bw * sw).mean()

        is_graveyard = (bucket == 0).float()
        fp_excess = torch.relu(preds[:, 3] - self.cfg.graveyard_fp_threshold)
        l_fp = (fp_excess.pow(2) * is_graveyard * sw).mean()
        l_bucket = self.cfg.w_bucket_focal * l_focal + (self.cfg.w_graveyard_fp * fp_mult) * l_fp

        # 3. Structural Diff Alignment (`added - removed`)
        if "struct_channels" in batch and "diff_pred" in out:
            sc = batch["struct_channels"].float()
            true_diff = sc[:, 2, :] - sc[:, 1, :]
            valid_mask = true_diff.norm(dim=-1) > 1e-4
            if valid_mask.any():
                cos = F.cosine_similarity(out["diff_pred"].float()[valid_mask], true_diff[valid_mask], dim=-1)
                l_diff = (1.0 - cos).mean()
            else:
                l_diff = preds.new_zeros(())
        else:
            l_diff = preds.new_zeros(())

        # 4. JEPA / VICReg Anti-Collapse on `z_board` & `delta`
        l_vicreg = 0.5 * (self._vicreg_loss(out["z_board"]) + self._vicreg_loss(out["delta"]))

        # 5. Adversarial Hype-Vaccination Invariance (struct-matched raw-text reference)
        if "hype_energy" in out and "hype_preds" in out:
            h_e = out["hype_energy"].float()
            c_e = out.get("hype_ref_energy", out["energy"]).float().detach()
            h_p = out["hype_preds"].float()
            c_p = out.get("hype_ref_preds", preds).float().detach()
            h_d = out["hype_delta"].float()
            c_d = out.get("hype_ref_delta", out["delta"]).float().detach()

            sym_e = F.smooth_l1_loss(h_e, c_e, beta=0.05)
            # Strongly penalize artificial upward inflation of survival/composite when fluff is injected
            asym_up = torch.relu(h_p[:, 3] - c_p[:, 3]).pow(2).mean() + torch.relu(h_p[:, 0] - c_p[:, 0]).pow(2).mean()
            latent_drift = F.mse_loss(h_d, c_d) * 0.25
            l_hype = sym_e + self.cfg.hype_upward_penalty * asym_up + latent_drift
        else:
            l_hype = preds.new_zeros(())

        # 6. Auxiliary Byte-Surprise LM + Target-Centered Ponder + Sparsemax Sparsity
        # Penalizing raw `ponder_cost` monotonically collapsed halting to step 0 (ponder=1.0).
        # Target-centered quadratic regularization keeps multi-step equilibrium settling alive!
        l_byte_lm = out.get("byte_lm_loss", preds.new_zeros(())).float()
        ponder_steps = out.get("ponder_cost", preds.new_zeros(())).float()
        target_ponder = float(getattr(self.cfg, "target_ponder_steps", 3.0))
        l_ponder_reg = (ponder_steps - target_ponder).pow(2)

        alpha_b = out["alpha_board_slots"].float().clamp(min=1e-7)
        alpha_pc = out["alpha_prop_crux"].float().clamp(min=1e-7)
        alpha_pb = out["alpha_prop_bloat"].float().clamp(min=1e-7)
        ent_b = -(alpha_b * torch.log(alpha_b)).sum(dim=-1).mean()
        ent_pc = -(alpha_pc * torch.log(alpha_pc)).sum(dim=-1).mean()
        ent_pb = -(alpha_pb * torch.log(alpha_pb)).sum(dim=-1).mean()
        l_sparsity = (ent_b + ent_pc + ent_pb) / 3.0
        l_aux = (
            self.cfg.w_byte_lm * l_byte_lm
            + self.cfg.w_ponder * l_ponder_reg
            + self.cfg.w_slot_sparsity * l_sparsity
        )

        # 7. Conditional Rectified Flow Matching Loss
        l_flow = out.get("flow_loss", preds.new_zeros(())).float()

        total = (
            l_reg
            + l_bucket
            + self.cfg.w_item_diff_cos * l_diff
            + self.cfg.w_vicreg * l_vicreg
            + (self.cfg.w_hype_invariance * hype_mult) * l_hype
            + l_aux
            + self.cfg.w_flow * l_flow
        )

        return {
            "total": total,
            "reg": l_reg.detach(),
            "sl1": l_sl1.detach(),
            "nll": l_nll.detach(),
            "bucket": l_bucket.detach(),
            "graveyard_fp": l_fp.detach(),
            "diff_cos": l_diff.detach(),
            "vicreg": l_vicreg.detach(),
            "hype": l_hype.detach(),
            "aux": l_aux.detach(),
            "byte_lm": l_byte_lm.detach(),
            "ponder": ponder_steps.detach(),
            "flow": l_flow.detach(),
        }

    def compute_twin_loss(
        self,
        twin_out: Dict[str, Dict[str, torch.Tensor]],
        batch: Dict[str, torch.Tensor],
        twin_mult: float = 1.0,
    ) -> Dict[str, torch.Tensor]:
        win = twin_out["win"]
        lose = twin_out["lose"]

        pw = batch["pair_weight"].float().clamp(min=0.1)
        surf = batch["surface_similarity"].float().clamp(0.0, 1.0)
        gap = batch["score_gap"].float().clamp(0.05, 1.0)

        # Hard-twin surface similarity multiplier (up to 3x gradient on surface lookalikes!)
        hard_mult = pw * (1.0 + 2.0 * surf)

        e_win = win["energy"].float()
        e_lose = lose["energy"].float()
        margin = self.cfg.twin_margin * gap

        # Lower energy MUST correspond to winner: enforce (E_win - E_lose) <= -margin
        # Pairwise label smoothing (eps=0.05) prevents overconfident memorization of repeated
        # training winners and noisy real-world outcome labels.
        eps_ls = 0.05
        pos_rank = F.softplus(self.cfg.twin_beta * (e_win - e_lose + margin))
        neg_rank = F.softplus(self.cfg.twin_beta * (e_lose - e_win + margin))
        l_rank = (hard_mult * ((1.0 - eps_ls) * pos_rank + eps_ls * neg_rank)).mean()

        # Direct composite ranking margin so energy & composite stay tightly co-aligned
        c_win = win["preds"].float()[:, 3]
        c_lose = lose["preds"].float()[:, 3]
        comp_margin = 0.25 * gap
        pos_comp = F.softplus(6.0 * (c_lose - c_win + comp_margin))
        neg_comp = F.softplus(6.0 * (c_win - c_lose + comp_margin))
        l_comp_rank = (hard_mult * ((1.0 - eps_ls) * pos_comp + eps_ls * neg_comp)).mean()

        # Explicit 4-axis gap consistency
        pred_gap = win["preds"].float() - lose["preds"].float()
        true_gap = batch["winner_targets"].float() - batch["loser_targets"].float()
        l_delta = (pw.unsqueeze(-1) * F.smooth_l1_loss(pred_gap, true_gap, beta=0.05, reduction="none")).mean()

        # Contrastive diff cosine alignment against `(winner_only - loser_only)` elements
        true_diff_gap = batch["winner_diff_vec"].float() - batch["loser_diff_vec"].float()
        pred_diff_gap = win["diff_pred"].float() - lose["diff_pred"].float()
        valid = true_diff_gap.norm(dim=-1) > 1e-4
        if valid.any():
            l_twin_diff = (1.0 - F.cosine_similarity(pred_diff_gap[valid], true_diff_gap[valid], dim=-1)).mean()
        else:
            l_twin_diff = e_win.new_zeros(())

        # Also supervise absolute twin targets gently so twin batches anchor scale calibration too
        l_abs = 0.5 * (
            F.smooth_l1_loss(win["preds"].float(), batch["winner_targets"].float(), beta=0.05)
            + F.smooth_l1_loss(lose["preds"].float(), batch["loser_targets"].float(), beta=0.05)
        )

        # Light auxiliary byte-LM supervision on twin proposals so the byte encoder learns from twin texts directly
        l_twin_lm = 0.5 * (
            win.get("byte_lm_loss", e_win.new_zeros(())).float()
            + lose.get("byte_lm_loss", e_win.new_zeros(())).float()
        )

        w_comp_rank = float(getattr(self.cfg, "w_twin_comp_rank", 1.0))
        total = twin_mult * (
            self.cfg.w_twin_rank * l_rank
            + w_comp_rank * l_comp_rank
            + self.cfg.w_twin_delta * l_delta
            + self.cfg.w_twin_diff_cos * l_twin_diff
            + 0.3 * l_abs
        ) + (0.02 * l_twin_lm)

        rank_acc = (e_win < e_lose).float().mean().detach()
        comp_acc = (c_win > c_lose).float().mean().detach()
        abs_e_gap_med = torch.median(torch.abs(e_lose - e_win)).detach()
        exact_ties = (e_win == e_lose).float().sum().detach()

        return {
            "total": total,
            "twin_rank": l_rank.detach(),
            "twin_comp_rank": l_comp_rank.detach(),
            "twin_delta": l_delta.detach(),
            "twin_diff": l_twin_diff.detach(),
            "twin_acc": rank_acc,
            "twin_comp_acc": comp_acc,
            "energy_gap_med": abs_e_gap_med,
            "exact_ties": exact_ties,
        }


def compute_crux_grpo_loss(
    policy_flow,
    ref_flow,
    reward_world,
    z_board: torch.Tensor,
    loss_cfg: LossConfig,
    cfg_scale: float = 1.5,
) -> Dict[str, torch.Tensor]:
    """
    Stage-3 Advantage-Weighted Latent GRPO Policy Optimization over continuous interventions.

    1. Sample `G` candidate interventions per board from current `policy_flow` (no grad).
    2. Score every candidate using the FROZEN calibrated `reward_world`:
       R = w_s*Surv + w_d*Disr + w_e*Eff - w_bloat*Complexity - w_unc*Std + w_div*SiblingNovelty
    3. Compute group-relative normalized advantages `A = (R - mean_G) / (std_G + 1e-4)`.
    4. Reinforce high-advantage directions via Advantage-Weighted Rectified Flow update
       anchored by an exact velocity KL penalty against the frozen Stage-2 `ref_flow`.
    """
    B, D = z_board.shape
    G = loss_cfg.grpo_group_size
    device = z_board.device
    z_b = z_board.detach()

    with torch.no_grad():
        deltas, _ = policy_flow.sample_interventions(
            z_board=z_b,
            num_samples=G,
            steps=loss_cfg.grpo_flow_steps,
            cfg_scale=cfg_scale,
            energy_fn=None,
            guidance_steps=0,
            with_grad_flow=False,
        )  # [B, G, D]

        z_flat = z_b.unsqueeze(1).expand(B, G, D).reshape(B * G, D)
        ev = reward_world.evaluate_intervention(z_flat, deltas.reshape(B * G, D))

        preds = ev["preds"].view(B, G, 4)
        comp = ev["pred_complexity"].view(B, G)
        unc = ev["std"].mean(dim=-1).view(B, G)

        # Pairwise cosine novelty within each board's rollout group
        if G > 1:
            normed = F.normalize(deltas, dim=-1)
            sim = torch.bmm(normed, normed.transpose(1, 2))  # [B, G, G]
            eye = torch.eye(G, device=device).unsqueeze(0)
            mean_sim = (sim * (1.0 - eye)).sum(dim=-1) / (G - 1)
            diversity_bonus = (1.0 - mean_sim).clamp(0.0, 2.0)
        else:
            diversity_bonus = comp.new_zeros((B, G))

        rewards = (
            loss_cfg.grpo_w_survival * preds[:, :, 0]
            + loss_cfg.grpo_w_disruption * preds[:, :, 1]
            + loss_cfg.grpo_w_efficiency * preds[:, :, 2]
            - loss_cfg.grpo_w_bloat * comp
            - loss_cfg.grpo_w_uncertainty * unc
            + loss_cfg.grpo_w_diversity * diversity_bonus
        )  # [B, G]

        mean_r = rewards.mean(dim=-1, keepdim=True)
        std_r = rewards.std(dim=-1, keepdim=True, unbiased=False).clamp(min=1e-4)
        advantages = ((rewards - mean_r) / std_r).clamp(-3.0, 3.0)
        # Positive soft-weight emphasizing relative winners inside each rollout group
        adv_weights = torch.exp(advantages.clamp(-2.0, 2.0)).reshape(B * G)
        adv_weights = adv_weights / adv_weights.mean().clamp(min=1e-4)

    # Policy gradient update via advantage-weighted flow matching + ref-flow velocity KL anchor
    x1_raw = deltas.reshape(B * G, D).detach().float()
    x1 = x1_raw * torch.rsqrt(x1_raw.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    x0 = torch.randn_like(x1)
    t = torch.rand((B * G,), device=device, dtype=torch.float32)
    xt = (1.0 - t.unsqueeze(-1)) * x0 + t.unsqueeze(-1) * x1
    v_target = x1 - x0

    tgt_cond = torch.tensor([[0.88, 0.78, 0.90, 0.90]], device=device, dtype=torch.float32).expand(B * G, -1)
    z_flat = z_b.unsqueeze(1).expand(B, G, D).reshape(B * G, D)

    v_policy = policy_flow.predict_velocity(xt, t, z_flat, cond_targets=tgt_cond)
    with torch.no_grad():
        v_ref = ref_flow.predict_velocity(xt, t, z_flat, cond_targets=tgt_cond)

    per_mse = (v_policy - v_target).pow(2).mean(dim=-1)
    aw_loss = (per_mse * adv_weights).mean()
    kl_loss = (v_policy - v_ref).pow(2).mean()
    total = aw_loss + loss_cfg.grpo_kl_coef * kl_loss

    return {
        "total": total,
        "grpo_aw_loss": aw_loss.detach(),
        "grpo_kl_loss": kl_loss.detach(),
        "mean_reward": rewards.mean().detach(),
        "reward_std": rewards.std(dim=-1).mean().detach(),
        "mean_diversity": diversity_bonus.mean().detach(),
    }
