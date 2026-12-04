"""
Conditional Rectified Flow-Matching + Energy/Diversity Intervention Generator (`CruxFlowGenerator`).

Synthesizes novel surgical intervention latents `delta ~ p(delta | z_board, desired_targets)`
in continuous latent space without autoregressive LLM token generation.
Supports:
1. Conditional Rectified Flow Matching training (`v_theta(delta_t, t, z_board, cond)`) with CFG dropout
2. Heun/Midpoint ODE sampling with Classifier-Free Guidance (CFG)
3. Test-time Energy + Parsimony + GFlowNet-Diversity-Repulsion gradient refinement against
   `CruxEnergyWorldHead.evaluate_intervention`
"""

from __future__ import annotations

from typing import Callable, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from crux_model.config import ModelConfig
from crux_model.models.layers import RMSNorm, SinusoidalTimeEmbedding


class AdaLNFlowBlock(nn.Module):
    """Residual block modulated via Adaptive Layer/RMS Norm Zero (AdaLN-Zero)."""

    def __init__(self, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = RMSNorm(hidden_dim)
        self.lin1 = nn.Linear(hidden_dim, hidden_dim * 2)
        self.lin2 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.ada = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim * 3),
        )
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        raw_shift, raw_scale, raw_gate = self.ada(cond).chunk(3, dim=-1)
        shift = 2.0 * torch.tanh(raw_shift / 2.0)
        scale = 2.0 * torch.tanh(raw_scale / 2.0)
        gate = 2.0 * torch.tanh(raw_gate / 2.0)
        h = self.norm1(x) * (1.0 + scale) + shift
        h = self.lin2(self.drop(F.silu(self.lin1(h))))
        return x + gate * h


class CruxFlowGenerator(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        D = cfg.d_model
        H = cfg.flow_hidden

        self.time_emb = SinusoidalTimeEmbedding(H)
        self.board_proj = nn.Sequential(
            nn.Linear(D, H),
            nn.SiLU(),
            nn.Linear(H, H),
        )
        # Condition on 4 target axes: [survival, disruption, efficiency, composite]
        self.target_proj = nn.Sequential(
            nn.Linear(4, H // 2),
            nn.SiLU(),
            nn.Linear(H // 2, H),
        )
        self.null_target_emb = nn.Parameter(torch.randn(1, H) * 0.02)

        self.in_proj = nn.Linear(D + D, H)  # [delta_t, z_board]
        self.blocks = nn.ModuleList([AdaLNFlowBlock(H, dropout=cfg.dropout) for _ in range(cfg.flow_layers)])
        self.out_norm = RMSNorm(H)
        self.out_proj = nn.Linear(H, D)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def predict_velocity(
        self,
        delta_t: torch.Tensor,
        t: torch.Tensor,
        z_board: torch.Tensor,
        cond_targets: Optional[torch.Tensor] = None,
        drop_cond_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B = delta_t.shape[0]
        device = delta_t.device
        dtype = self.in_proj.weight.dtype

        t_feat = self.time_emb(t)
        b_feat = self.board_proj(z_board.to(dtype))

        if cond_targets is None:
            c_feat = self.null_target_emb.expand(B, -1).to(dtype)
        else:
            c_feat = self.target_proj(cond_targets.to(dtype))
            if drop_cond_mask is not None:
                null_feat = self.null_target_emb.expand(B, -1).to(dtype)
                m = drop_cond_mask.view(B, 1).bool()
                c_feat = torch.where(m, null_feat, c_feat)

        cond = t_feat + b_feat + c_feat
        cond_f = cond.float()
        cond = (cond_f * torch.rsqrt(cond_f.pow(2).mean(dim=-1, keepdim=True) + 1e-6)).to(dtype)
        h = self.in_proj(torch.cat([delta_t.to(dtype), z_board.to(dtype)], dim=-1))
        for blk in self.blocks:
            h = blk(h, cond)
        v = self.out_proj(self.out_norm(h))
        return v.float()

    def compute_flow_matching_loss(
        self,
        z_board: torch.Tensor,
        delta_real: torch.Tensor,
        targets: torch.Tensor,
        sample_weight: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Rectified Flow Matching objective weighted toward high-composite / breakthrough interventions.
        """
        B, D = delta_real.shape
        device = delta_real.device

        # Detach board/delta targets so Flow trains cleanly without destabilizing representation encoder
        z_b = z_board.detach()
        x1 = delta_real.detach().float()
        x0 = torch.randn_like(x1)
        t = torch.rand((B,), device=device, dtype=torch.float32)

        xt = (1.0 - t.unsqueeze(-1)) * x0 + t.unsqueeze(-1) * x1
        v_target = x1 - x0

        drop_mask = torch.rand((B,), device=device) < self.cfg.flow_cond_drop_prob
        v_pred = self.predict_velocity(xt, t, z_b, cond_targets=targets.detach(), drop_cond_mask=drop_mask)

        per_sample_mse = (v_pred - v_target).pow(2).mean(dim=-1)

        # Concentrate generative capacity on proven breakthroughs & high efficiency
        comp_true = targets[:, 3].detach().float().clamp(0.0, 1.0)
        eff_true = targets[:, 2].detach().float().clamp(0.0, 1.0)
        winner_focus = torch.relu(comp_true - 0.45) * 2.0 + torch.relu(eff_true - 0.50) * 1.0 + 0.15
        if sample_weight is not None:
            winner_focus = winner_focus * sample_weight.detach().float()

        loss = (per_sample_mse * winner_focus).sum() / winner_focus.sum().clamp(min=1e-6)
        return {
            "flow_loss": loss,
            "flow_mse": per_sample_mse.mean().detach(),
        }

    def sample_interventions(
        self,
        z_board: torch.Tensor,
        target_profile: Optional[torch.Tensor] = None,
        num_samples: int = 4,
        steps: int = 12,
        cfg_scale: float = 2.0,
        energy_fn: Optional[Callable[[torch.Tensor, torch.Tensor], Dict[str, torch.Tensor]]] = None,
        guidance_steps: int = 4,
        guidance_lr: float = 0.12,
        bloat_weight: float = 0.50,
        unc_weight: float = 0.25,
        diversity_weight: float = 0.35,
        noise: Optional[torch.Tensor] = None,
        with_grad_flow: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generate `[B, K, D]` candidate surgical interventions via Heun ODE integration
        with CFG + optional energy/parsimony/diversity refinement.
        Returns `(deltas_cand [B, K, D], init_noise [B, K, D])`.
        """
        B, D = z_board.shape
        K = num_samples
        device = z_board.device

        if target_profile is None:
            # Default ambitious CRUX target: high survival (0.88), positive disruption (+0.78),
            # high efficiency (0.90), high composite (0.90)
            target_profile = torch.tensor(
                [[0.88, 0.78, 0.90, 0.90]], device=device, dtype=torch.float32
            ).expand(B, -1)

        if noise is None:
            x = torch.randn((B, K, D), device=device, dtype=torch.float32)
        else:
            x = noise.clone().float()
        x0_saved = x.clone()

        z_flat = z_board.unsqueeze(1).expand(B, K, D).reshape(B * K, D)
        tgt_flat = target_profile.unsqueeze(1).expand(B, K, 4).reshape(B * K, 4)

        def _ode_step_fn(cur_x: torch.Tensor) -> torch.Tensor:
            dt = 1.0 / max(1, steps)
            state = cur_x.reshape(B * K, D)
            for s in range(steps):
                t_val = torch.full((B * K,), s * dt, device=device, dtype=torch.float32)
                v_cond = self.predict_velocity(state, t_val, z_flat, cond_targets=tgt_flat)
                if cfg_scale != 1.0:
                    v_uncond = self.predict_velocity(state, t_val, z_flat, cond_targets=None)
                    v1 = v_uncond + cfg_scale * (v_cond - v_uncond)
                else:
                    v1 = v_cond

                # Heun midpoint correction except last step
                if s < steps - 1:
                    mid = state + dt * v1
                    t_next = torch.full((B * K,), (s + 1) * dt, device=device, dtype=torch.float32)
                    v_cond2 = self.predict_velocity(mid, t_next, z_flat, cond_targets=tgt_flat)
                    if cfg_scale != 1.0:
                        v_uncond2 = self.predict_velocity(mid, t_next, z_flat, cond_targets=None)
                        v2 = v_uncond2 + cfg_scale * (v_cond2 - v_uncond2)
                    else:
                        v2 = v_cond2
                    state = state + 0.5 * dt * (v1 + v2)
                else:
                    state = state + dt * v1
            return state.view(B, K, D)

        if with_grad_flow:
            deltas = _ode_step_fn(x)
        else:
            with torch.no_grad():
                deltas = _ode_step_fn(x)

        # Energy + Parsimony + GFlowNet Diversity-Repulsion Refinement (at inference time)
        if energy_fn is not None and guidance_steps > 0 and not with_grad_flow:
            deltas_opt = deltas.detach().clone().requires_grad_(True)
            for _ in range(guidance_steps):
                with torch.enable_grad():
                    ev = energy_fn(z_flat, deltas_opt.reshape(B * K, D))
                    energy = ev["energy"].view(B, K)
                    comp = ev["pred_complexity"].view(B, K)
                    unc = ev["std"].mean(dim=-1).view(B, K)

                    if K > 1:
                        normed = F.normalize(deltas_opt, dim=-1)
                        sim = torch.bmm(normed, normed.transpose(1, 2))  # [B, K, K]
                        off_diag = sim - torch.eye(K, device=device).unsqueeze(0)
                        repulsion = torch.relu(off_diag - 0.35).pow(2).mean(dim=(1, 2))
                    else:
                        repulsion = energy.new_zeros((B,))

                    obj = (
                        energy.mean(dim=-1)
                        + bloat_weight * comp.mean(dim=-1)
                        + unc_weight * unc.mean(dim=-1)
                        + diversity_weight * repulsion
                    ).sum()

                grad = torch.autograd.grad(obj, deltas_opt)[0]
                grad_norm = grad.norm(dim=-1, keepdim=True).clamp(min=1.0)
                deltas_step = deltas_opt - guidance_lr * (grad / grad_norm)
                deltas_step = deltas_step * torch.rsqrt(deltas_step.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                deltas_opt = deltas_step.detach().requires_grad_(True)

            deltas = deltas_opt.detach()

        return deltas, x0_saved
