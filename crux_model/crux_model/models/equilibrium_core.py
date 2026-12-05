"""
Text-Conditioned Dynamic Equilibrium Core (`DynamicEquilibriumBrain`).

Zero domain hardcoding. Zero layer-1/layer-2/layer-3 hand-written scripts.
All problem framing, cross-constraint coupling, and thinking-depth iteration happen
in ONE continuous neural core whose operators (FiLM + low-rank weights + relational
slot-to-slot edge biases) are dynamically generated from the input board text.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from crux_model.config import ModelConfig
from crux_model.models.layers import FiLMModulator, QKNormMultiHeadAttention, RMSNorm, SwiGLU


class DynamicEquilibriumBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ffn_mult: float, hyper_rank: int, dropout: float):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = QKNormMultiHeadAttention(
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout,
            use_rope=False,
            hyper_rank=hyper_rank,
        )
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, int(d_model * ffn_mult), dropout=dropout)
        self.film = FiLMModulator()
        self.inj_proj = nn.Linear(d_model, d_model, bias=False)
        # Zero-init residual scales guarantee deep-loop stability from step 0
        self.res_scale_attn = nn.Parameter(torch.zeros(1))
        self.res_scale_ffn = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        h: torch.Tensor,
        h0: torch.Tensor,
        edge_bias: torch.Tensor,
        gamma: torch.Tensor,
        beta: torch.Tensor,
        q_lora: Tuple[torch.Tensor, torch.Tensor],
        v_lora: Tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        # Input injection keeps raw board & proposal constraints anchored across thinking steps
        h_in = self.norm1(h + self.inj_proj(h0))
        h_in = self.film(h_in, gamma, beta)
        attn_out = self.attn(h_in, attn_bias=edge_bias, q_lora=q_lora, v_lora=v_lora)
        h = h + torch.tanh(self.res_scale_attn + 0.1) * attn_out
        ffn_out = self.ffn(self.norm2(h))
        h = h + torch.tanh(self.res_scale_ffn + 0.1) * ffn_out
        return h


class DynamicHyperController(nn.Module):
    """
    Reads the pooled board state `z_board_ctx` and dynamically synthesizes:
    1. Per-layer FiLM scale/shift `(gamma_l, beta_l)`
    2. Per-layer dynamic low-rank attention operators `(A_q, B_q, A_v, B_v)`
    3. Dynamic slot-to-slot relational edge bias `E_rel [B, H, N, N]`
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.core_layers = cfg.core_layers
        self.rank = cfg.hyper_rank

        # Attention pool for baseline context
        self.pool_q = nn.Parameter(torch.randn(1, 1, cfg.d_model) * 0.02)
        self.pool_k = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.pool_v = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.ctx_norm = RMSNorm(cfg.d_model)

        self.ctx_mlp = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.SiLU(),
            nn.Linear(cfg.d_model, cfg.d_model),
            RMSNorm(cfg.d_model),
        )

        # Compact controller bottleneck prevents O(L * D^2 * R) parameter explosion at 450M/1B scale
        self.ctrl_dim = max(32, min(96, cfg.d_model // 12))
        self.ctrl_proj = nn.Sequential(
            nn.Linear(cfg.d_model, self.ctrl_dim),
            nn.SiLU(),
        )

        # FiLM params per layer: 2 * d_model
        self.film_gen = nn.Linear(self.ctrl_dim, cfg.core_layers * 2 * cfg.d_model)
        nn.init.zeros_(self.film_gen.weight)
        nn.init.zeros_(self.film_gen.bias)

        # Low-rank Q/V operator generators per layer:
        # For each layer & each of (Q, V): A [D, R] + B [R, D] -> 4 * R * D per layer
        per_layer_lora = 4 * cfg.hyper_rank * cfg.d_model
        self.lora_gen = nn.Linear(self.ctrl_dim, cfg.core_layers * per_layer_lora, bias=True)
        nn.init.normal_(self.lora_gen.weight, std=0.01)
        nn.init.zeros_(self.lora_gen.bias)

        # Dynamic node-to-node edge graph bias generator
        edge_dim = max(32, cfg.n_heads * 8)
        self.edge_node_q = nn.Linear(cfg.d_model, edge_dim, bias=False)
        self.edge_node_k = nn.Linear(cfg.d_model, edge_dim, bias=False)
        self.edge_ctx_bias = nn.Linear(cfg.d_model, edge_dim, bias=False)
        self.edge_dim = edge_dim

    def pool_board(self, board_slots: torch.Tensor) -> torch.Tensor:
        B, M, D = board_slots.shape
        q = self.pool_q.expand(B, -1, -1)
        k = self.pool_k(board_slots)
        v = self.pool_v(board_slots)
        attn = F.softmax(torch.bmm(q.float(), k.transpose(1, 2).float()) / (D ** 0.5), dim=-1).to(v.dtype)
        return self.ctx_norm(torch.bmm(attn, v).squeeze(1))

    def forward(self, board_slots: torch.Tensor, joint_h0: torch.Tensor) -> Dict[str, object]:
        B, N, D = joint_h0.shape
        ctx = self.ctx_mlp(self.pool_board(board_slots))  # [B, D]
        ctrl = self.ctrl_proj(ctx)  # [B, ctrl_dim]

        film_all = self.film_gen(ctrl).view(B, self.core_layers, 2, D)
        gammas = [torch.tanh(film_all[:, l, 0, :]) * 0.5 for l in range(self.core_layers)]
        betas = [torch.tanh(film_all[:, l, 1, :]) * 0.5 for l in range(self.core_layers)]

        lora_all = self.lora_gen(ctrl).view(B, self.core_layers, 4, D, self.rank)
        q_loras: List[Tuple[torch.Tensor, torch.Tensor]] = []
        v_loras: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for l in range(self.core_layers):
            qa = torch.tanh(lora_all[:, l, 0])
            qb = torch.tanh(lora_all[:, l, 1]).transpose(1, 2)  # [B, R, D]
            va = torch.tanh(lora_all[:, l, 2])
            vb = torch.tanh(lora_all[:, l, 3]).transpose(1, 2)
            q_loras.append((qa, qb))
            v_loras.append((va, vb))

        # Dynamic relational edge matrix E_rel [B, H, N, N]
        ctx_shift = self.edge_ctx_bias(ctx).unsqueeze(1)  # [B, 1, edge_dim]
        eq = self.edge_node_q(joint_h0) + ctx_shift
        ek = self.edge_node_k(joint_h0) - ctx_shift
        hd_e = self.edge_dim // self.n_heads
        eq = eq.view(B, N, self.n_heads, hd_e).permute(0, 2, 1, 3)  # [B, H, N, hd_e]
        ek = ek.view(B, N, self.n_heads, hd_e).permute(0, 2, 1, 3)
        edge_bias = torch.matmul(eq.float(), ek.transpose(-2, -1).float()) / (hd_e ** 0.5)
        edge_bias = torch.tanh(edge_bias) * 1.5  # [B, H, N, N] in fp32

        # Compact signature for dynamic operator diversity verification
        hyper_signature = torch.cat(
            [
                film_all.reshape(B, -1)[:, :32],
                lora_all.reshape(B, -1)[:, :32],
                edge_bias[:, 0, :, :4].reshape(B, -1)[:, :32],
            ],
            dim=-1,
        )

        return {
            "ctx": ctx,
            "gammas": gammas,
            "betas": betas,
            "q_loras": q_loras,
            "v_loras": v_loras,
            "edge_bias": edge_bias,
            "hyper_signature": hyper_signature,
        }


class DynamicEquilibriumBrain(nn.Module):
    """
    Runs shared dynamic reasoning blocks iteratively over:
        [S_board (M), S_prop (M), s_crux (1), s_sub (1), s_add (1), s_energy (1)]
    until neural state settles toward equilibrium, weighted by a learned ponder gate.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        D = cfg.d_model
        N_tot = cfg.n_slots * 2 + 4

        # Special strategic meta-tokens: [CRUX, SUB, ADD, ENERGY]
        self.meta_tokens = nn.Parameter(torch.randn(1, 4, D) * 0.02)
        self.node_type_emb = nn.Parameter(torch.randn(1, N_tot, D) * 0.01)

        self.hyper_ctrl = DynamicHyperController(cfg)
        self.blocks = nn.ModuleList(
            [
                DynamicEquilibriumBlock(
                    d_model=D,
                    n_heads=cfg.n_heads,
                    ffn_mult=cfg.ffn_mult,
                    hyper_rank=cfg.hyper_rank,
                    dropout=cfg.dropout,
                )
                for _ in range(cfg.core_layers)
            ]
        )

        # Learned halting / ponder gate conditioned on summary of special tokens + delta residual
        self.halt_head = nn.Sequential(
            RMSNorm(D + 1),
            nn.Linear(D + 1, D // 4),
            nn.SiLU(),
            nn.Linear(D // 4, 1),
        )
        # Bias < 0 starts p_0 around ~0.23 so the core actually settles across multiple steps
        # instead of immediately collapsing onto step 0 (which previously severed encoder gradients).
        nn.init.constant_(self.halt_head[-1].bias, -1.2)
        self.out_norm = RMSNorm(D)

    def _run_step(
        self,
        h: torch.Tensor,
        h0: torch.Tensor,
        hyper: Dict[str, object],
    ) -> torch.Tensor:
        edge_bias = hyper["edge_bias"]
        gammas = hyper["gammas"]
        betas = hyper["betas"]
        q_loras = hyper["q_loras"]
        v_loras = hyper["v_loras"]

        for l_idx, blk in enumerate(self.blocks):
            if self.cfg.grad_checkpointing and self.training and torch.is_grad_enabled():
                h = grad_checkpoint(
                    blk,
                    h,
                    h0,
                    edge_bias,
                    gammas[l_idx],
                    betas[l_idx],
                    q_loras[l_idx],
                    v_loras[l_idx],
                    use_reentrant=False,
                )
            else:
                h = blk(
                    h,
                    h0,
                    edge_bias,
                    gammas[l_idx],
                    betas[l_idx],
                    q_loras[l_idx],
                    v_loras[l_idx],
                )
        return h

    def forward(
        self,
        board_slots: torch.Tensor,
        prop_slots: torch.Tensor,
        num_steps: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        B = board_slots.shape[0]
        if num_steps is None:
            T = self.cfg.eq_steps_train if self.training else self.cfg.eq_steps_eval
        else:
            T = int(num_steps)
        T = max(1, T)

        meta = self.meta_tokens.expand(B, -1, -1)
        h0 = torch.cat([board_slots, prop_slots, meta], dim=1) + self.node_type_emb

        hyper = self.hyper_ctrl(board_slots, h0)

        h = h0
        states = []
        halt_probs = []
        residuals = []

        # Truncate backpropagation cleanly when T > backprop_last_k during training
        k_grad = self.cfg.backprop_last_k if self.training else T
        no_grad_until = max(0, T - k_grad)

        remaining = torch.ones((B, 1), device=h.device, dtype=torch.float32)
        expected_steps = torch.zeros((B,), device=h.device, dtype=torch.float32)

        for t in range(T):
            h_prev = h
            if self.training and t < no_grad_until:
                with torch.no_grad():
                    h = self._run_step(h, h0, hyper)
            else:
                h = self._run_step(h, h0, hyper)

            # Residual convergence measure: L2 norm of delta divided by sqrt(D)
            res = (h.float() - h_prev.float()).pow(2).mean(dim=(1, 2)).sqrt().clamp(0.0, 20.0)
            residuals.append(res)

            # Ponder halt probability over meta summary + residual
            meta_pool = h[:, -4:, :].mean(dim=1)
            halt_in = torch.cat([meta_pool, res.to(h.dtype).unsqueeze(-1)], dim=-1)
            p_t = torch.sigmoid(self.halt_head(halt_in).float())  # [B, 1]
            if t == T - 1:
                w_t = remaining
            else:
                w_t = remaining * p_t
                remaining = remaining * (1.0 - p_t)

            expected_steps = expected_steps + (t + 1) * w_t.squeeze(-1)
            halt_probs.append(w_t.squeeze(-1))
            states.append(h)

        # Ponder-weighted equilibrium state + final state residual safety
        h_eq = torch.zeros_like(h0)
        for t in range(T):
            w = halt_probs[t].to(h_eq.dtype).view(B, 1, 1)
            h_eq = h_eq + w * states[t]

        h_eq = self.out_norm(h_eq)
        mean_ponder = expected_steps.mean()
        final_residual = residuals[-1].mean()

        return {
            "h_eq": h_eq,
            "board_ctx_vec": hyper["ctx"],
            "hyper_signature": hyper["hyper_signature"],
            "ponder_cost": mean_ponder,
            "final_residual": final_residual,
            "residuals": torch.stack(residuals, dim=1),  # [B, T]
        }
