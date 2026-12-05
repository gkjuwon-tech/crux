"""
Calibrated Latent World-Transition & Planning Energy Head (`CruxEnergyWorldHead`).

Crucial mathematical bounds matching verified CRUX Parquet schema:
- `survival`    -> `sigmoid` in `[0, 1]`
- `disruption`  -> `tanh`    in `[-1, +1]`   (CD-index spans -100..+100!)
- `efficiency`  -> `sigmoid` in `[0, 1]`
- `composite`   -> `sigmoid` in `[0, 1]`
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from crux_model.config import ModelConfig
from crux_model.models.layers import RMSNorm, SwiGLU, sparsemax


class TransitionResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.0):
        super().__init__()
        self.norm = RMSNorm(dim)
        self.ffn = SwiGLU(dim, dim * 2, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.ffn(self.norm(x))


class CruxEnergyWorldHead(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        D = cfg.d_model
        H = cfg.world_hidden

        # Learned attention pooling for settled board and proposal states
        self.board_pool_proj = nn.Linear(D, 1, bias=False)
        self.prop_pool_proj = nn.Linear(D, 1, bias=False)

        # Sparsemax bottleneck / crux / bloat slot scorers
        self.board_bottleneck_scorer = nn.Sequential(
            nn.Linear(D * 2, D // 2),
            nn.SiLU(),
            nn.Linear(D // 2, 1),
        )
        self.prop_crux_scorer = nn.Sequential(
            nn.Linear(D * 2, D // 2),
            nn.SiLU(),
            nn.Linear(D // 2, 1),
        )
        self.prop_bloat_scorer = nn.Sequential(
            nn.Linear(D * 2, D // 2),
            nn.SiLU(),
            nn.Linear(D // 2, 1),
        )

        # Unified latent intervention delta synthesis
        self.delta_fusion = nn.Sequential(
            RMSNorm(D * 4),
            nn.Linear(D * 4, D),
            RMSNorm(D),
            nn.SiLU(),
            nn.Linear(D, D),
            RMSNorm(D),
        )
        self.board_state_proj = nn.Sequential(
            RMSNorm(D * 2),
            nn.Linear(D * 2, D),
            RMSNorm(D),
        )

        # Standalone World-Transition Predictor: evaluates ANY `(z_board, delta)` pair!
        self.trans_in = nn.Sequential(
            nn.Linear(D * 4, H),
            RMSNorm(H),
            nn.SiLU(),
        )
        self.trans_blocks = nn.ModuleList([TransitionResBlock(H, dropout=cfg.dropout) for _ in range(3)])
        self.trans_norm = RMSNorm(H)

        # Separated target heads respecting exact bounded ranges
        self.head_survival = nn.Linear(H, 1)
        self.head_disruption = nn.Linear(H, 1)  # tanh -> [-1, +1]
        self.head_efficiency = nn.Linear(H, 1)
        self.head_composite = nn.Linear(H, 1)
        self.head_log_var = nn.Linear(H, 4)
        nn.init.zeros_(self.head_log_var.weight)
        nn.init.zeros_(self.head_log_var.bias)
        self.head_bucket = nn.Linear(H, 3)  # [graveyard, mid, breakthrough]
        self.head_complexity = nn.Linear(H, 1)
        self.head_energy = nn.Linear(H, 1)

        # Structural diff alignment predictor (aligns latent delta to 512-d added - removed vec)
        self.diff_proj = nn.Sequential(
            nn.Linear(D, H // 2),
            nn.SiLU(),
            nn.Linear(H // 2, cfg.struct_dim),
        )

    def extract_latents_and_attributions(
        self,
        h_eq: torch.Tensor,
        board_ctx_vec: torch.Tensor,
        w_byte2slot_board: torch.Tensor,
        w_byte2slot_prop: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        M = self.cfg.n_slots
        S_board_eq = h_eq[:, :M, :]
        S_prop_eq = h_eq[:, M : 2 * M, :]
        s_crux = h_eq[:, 2 * M, :]
        s_sub = h_eq[:, 2 * M + 1, :]
        s_add = h_eq[:, 2 * M + 2, :]
        s_energy = h_eq[:, 2 * M + 3, :]

        # Attention-pooled latents
        w_b = F.softmax(self.board_pool_proj(S_board_eq).squeeze(-1).float(), dim=-1).to(h_eq.dtype)
        w_p = F.softmax(self.prop_pool_proj(S_prop_eq).squeeze(-1).float(), dim=-1).to(h_eq.dtype)

        z_board_pooled = torch.bmm(w_b.unsqueeze(1), S_board_eq).squeeze(1)
        z_board = self.board_state_proj(torch.cat([z_board_pooled, board_ctx_vec], dim=-1))
        z_prop = torch.bmm(w_p.unsqueeze(1), S_prop_eq).squeeze(1)

        # Sparsemax bottleneck attribution on board slots & prop crux/bloat slots
        crux_exp = s_crux.unsqueeze(1).expand(-1, M, -1)
        sub_exp = s_sub.unsqueeze(1).expand(-1, M, -1)
        add_exp = s_add.unsqueeze(1).expand(-1, M, -1)

        logits_board_bn = self.board_bottleneck_scorer(torch.cat([S_board_eq, crux_exp], dim=-1)).squeeze(-1)
        logits_prop_crux = self.prop_crux_scorer(torch.cat([S_prop_eq, add_exp], dim=-1)).squeeze(-1)
        logits_prop_bloat = self.prop_bloat_scorer(torch.cat([S_prop_eq, sub_exp], dim=-1)).squeeze(-1)

        alpha_board_slots = sparsemax(logits_board_bn, dim=-1)  # [B, M]
        alpha_prop_crux = sparsemax(logits_prop_crux, dim=-1)    # [B, M]
        alpha_prop_bloat = sparsemax(logits_prop_bloat, dim=-1)  # [B, M]

        # Focused slot readouts feed directly into intervention delta so sparsemax heads learn
        # genuinely discriminative bottleneck/crux/bloat localization from end-to-end losses!
        z_board_bn = torch.bmm(alpha_board_slots.to(h_eq.dtype).unsqueeze(1), S_board_eq).squeeze(1)
        z_prop_crux = torch.bmm(alpha_prop_crux.to(h_eq.dtype).unsqueeze(1), S_prop_eq).squeeze(1)
        z_prop_bloat = torch.bmm(alpha_prop_bloat.to(h_eq.dtype).unsqueeze(1), S_prop_eq).squeeze(1)

        # Back-project slot sparsemax weights to raw UTF-8 byte positions via W_byte2slot [B, M, L]
        byte_bottleneck_board = torch.bmm(
            alpha_board_slots.float().unsqueeze(1), w_byte2slot_board.float()
        ).squeeze(1)
        byte_crux_prop = torch.bmm(
            alpha_prop_crux.float().unsqueeze(1), w_byte2slot_prop.float()
        ).squeeze(1)
        byte_bloat_prop = torch.bmm(
            alpha_prop_bloat.float().unsqueeze(1), w_byte2slot_prop.float()
        ).squeeze(1)

        # Unified continuous intervention latent `delta`, strictly pinned to unit-RMS sphere
        # to match `z_board` and Rectified Flow's `x0 ~ N(0, I)` without radial drift.
        meta_cat = torch.cat([s_crux, s_sub + 0.5 * z_prop_bloat, s_add + 0.5 * z_prop_crux, s_energy], dim=-1)
        delta_raw = (z_prop_crux - z_board_bn) + 0.5 * (z_prop - z_board) + self.delta_fusion(meta_cat)
        delta_f = delta_raw.float()
        delta = (delta_f * torch.rsqrt(delta_f.pow(2).mean(dim=-1, keepdim=True) + 1e-6)).to(h_eq.dtype)

        return {
            "z_board": z_board,
            "z_prop": z_prop,
            "z_crux": s_crux,
            "delta_sub": s_sub,
            "delta_add": s_add,
            "delta": delta,
            "alpha_board_slots": alpha_board_slots,
            "alpha_prop_crux": alpha_prop_crux,
            "alpha_prop_bloat": alpha_prop_bloat,
            "byte_bottleneck_board": byte_bottleneck_board,
            "byte_crux_prop": byte_crux_prop,
            "byte_bloat_prop": byte_bloat_prop,
        }

    def evaluate_intervention(self, z_board: torch.Tensor, delta: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Fast reusable latent transition & planning energy evaluator.
        Supports evaluating `N` candidate `delta` vectors cleanly in parallel during search/GRPO.
        """
        pair_feat = torch.cat([z_board, delta, z_board * delta, torch.abs(z_board - delta)], dim=-1)
        h = self.trans_in(pair_feat)
        for blk in self.trans_blocks:
            h = blk(h)
        h = self.trans_norm(h)

        # Compute bounded targets & planning energy in TRUE FP32 (autocast disabled!)
        # Without disabling autocast, nn.Linear under BF16 autocast downcasts scalar outputs back
        # to 7-bit mantissa BF16, causing massive ranking tie collapse.
        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            h_f = h.float()

            def _fp32_linear(layer: nn.Linear, x: torch.Tensor) -> torch.Tensor:
                b = layer.bias.float() if layer.bias is not None else None
                return F.linear(x, layer.weight.float(), b)

            surv = torch.sigmoid(_fp32_linear(self.head_survival, h_f))          # [B, 1] in [0, 1]
            disr = torch.tanh(_fp32_linear(self.head_disruption, h_f))           # [B, 1] in [-1, 1]
            eff = torch.sigmoid(_fp32_linear(self.head_efficiency, h_f))         # [B, 1] in [0, 1]
            comp = torch.sigmoid(_fp32_linear(self.head_composite, h_f))         # [B, 1] in [0, 1]
            preds = torch.cat([surv, disr, eff, comp], dim=-1)                   # [B, 4]

            log_var = torch.clamp(_fp32_linear(self.head_log_var, h_f), min=-4.0, max=1.5)  # [B, 4]
            std = torch.exp(0.5 * log_var)
            bucket_logits = _fp32_linear(self.head_bucket, h_f)                  # [B, 3]
            bucket_probs = F.softmax(bucket_logits, dim=-1)
            pred_complexity = torch.sigmoid(_fp32_linear(self.head_complexity, h_f)).squeeze(-1)  # [B]

            # Planning energy E(z_board, delta): LOWER = higher survival/disruption/efficiency, lower bloat/risk
            # Soft-bound raw_energy to (-2, +2) so it refines the terrain without cancelling out or exploding.
            raw_energy_unbounded = _fp32_linear(self.head_energy, h_f).squeeze(-1)
            raw_energy = 2.0 * torch.tanh(raw_energy_unbounded / 2.0)
            energy = (
                raw_energy
                - 1.5 * comp.squeeze(-1)
                - 0.5 * eff.squeeze(-1)
                - 0.4 * disr.squeeze(-1)
                + 0.4 * pred_complexity
            )

        diff_pred = self.diff_proj(delta.float() if delta.dtype != self.diff_proj[0].weight.dtype else delta)

        return {
            "preds": preds,                         # [B, 4] -> (survival, disruption, efficiency, composite)
            "log_var": log_var,                     # [B, 4]
            "std": std,                             # [B, 4]
            "bucket_logits": bucket_logits,         # [B, 3]
            "bucket_probs": bucket_probs,           # [B, 3]
            "pred_complexity": pred_complexity,     # [B]
            "energy": energy,                       # [B]
            "diff_pred": diff_pred,                 # [B, struct_dim]
        }

    def forward(
        self,
        h_eq: torch.Tensor,
        board_ctx_vec: torch.Tensor,
        w_byte2slot_board: torch.Tensor,
        w_byte2slot_prop: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        latents = self.extract_latents_and_attributions(
            h_eq=h_eq,
            board_ctx_vec=board_ctx_vec,
            w_byte2slot_board=w_byte2slot_board,
            w_byte2slot_prop=w_byte2slot_prop,
        )
        world = self.evaluate_intervention(latents["z_board"], latents["delta"])
        return {**latents, **world}
