"""
Core Differentiable Primitives for `급소 (CRUX)`:
- `RMSNorm` (FP32-safe under BF16/FP16)
- `SwiGLU` feed-forward block
- `RotaryEmbedding1D` (RoPE for byte & slot positions)
- `QKNormMultiHeadAttention` & `QKNormCrossAttention` (BF16/FP16 safe)
- `sparsemax` (exact differentiable Euclidean projection onto probability simplex)
- `HyperLoRALinear` & `FiLMModulator` (per-input dynamic text-conditioned neural weights)
- `SinusoidalTimeEmbedding` (for continuous rectified flow matching)
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x_fp32 = x.float()
        normed = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed.to(dtype)) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        self.w_gate_up = nn.Linear(dim, hidden_dim * 2, bias=False)
        self.w_down = nn.Linear(hidden_dim, dim, bias=False)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        out = self.w_down(self.drop(F.silu(gate) * up))
        return out


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int, max_period: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.max_period = max_period
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.SiLU(),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: [B] or [B, 1] in [0, 1]
        t_flat = t.view(-1).float()
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(self.max_period)
            * torch.arange(0, half, device=t.device, dtype=torch.float32)
            / max(half, 1)
        )
        args = t_flat[:, None] * freqs[None, :] * 2.0 * math.pi
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        emb = emb.to(self.mlp[0].weight.dtype)
        return self.mlp(emb)


class RotaryEmbedding1D(nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int = 4096, base: float = 10000.0):
        super().__init__()
        self.head_dim = head_dim
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.max_seq_len = max_seq_len

    def get_cos_sin(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        pos = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(pos, self.inv_freq.to(device))
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos().to(dtype)[None, None, :, :], emb.sin().to(dtype)[None, None, :, :]

    @staticmethod
    def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        # x: [B, H, L, Dh]
        half = x.shape[-1] // 2
        x1 = x[..., :half]
        x2 = x[..., half:]
        rotated = torch.cat([-x2, x1], dim=-1)
        return x * cos + rotated * sin


def sparsemax(logits: torch.Tensor, mask: Optional[torch.Tensor] = None, dim: int = -1) -> torch.Tensor:
    """
    Exact Euclidean projection onto the probability simplex (Martins & Astudillo, 2016).
    Produces sparse, interpretable weights (exact 0s on irrelevant tokens/slots).
    Computes in FP32 for numerical stability under BF16/FP16.
    """
    orig_dtype = logits.dtype
    z = logits.float()

    if mask is not None:
        m = mask.bool()
        # Handle rows where everything might be masked defensively
        any_valid = m.any(dim=dim, keepdim=True)
        z = torch.where(m, z, torch.tensor(-1e4, device=z.device, dtype=z.dtype))
    else:
        any_valid = None

    z = z - z.max(dim=dim, keepdim=True).values
    z_sorted, _ = torch.sort(z, dim=dim, descending=True)

    shape = [1] * z.ndim
    shape[dim] = z.shape[dim]
    k = torch.arange(1, z.shape[dim] + 1, device=z.device, dtype=z.dtype).view(shape)

    cumsum = torch.cumsum(z_sorted, dim=dim)
    support = (1.0 + k * z_sorted) > cumsum

    if mask is not None:
        # Never allow masked positions into support calculation
        valid_count = mask.float().sum(dim=dim, keepdim=True).clamp(min=1.0)
        support = support & (k <= valid_count)

    k_z = support.float().sum(dim=dim, keepdim=True).clamp(min=1.0)
    tau = (torch.where(support, z_sorted, torch.zeros_like(z_sorted)).sum(dim=dim, keepdim=True) - 1.0) / k_z
    out = torch.clamp(z - tau, min=0.0)

    if mask is not None:
        out = out * mask.float()
        row_sum = out.sum(dim=dim, keepdim=True)
        safe_uniform = mask.float() / mask.float().sum(dim=dim, keepdim=True).clamp(min=1.0)
        out = torch.where((row_sum > 1e-6) & any_valid, out / row_sum.clamp(min=1e-6), safe_uniform)

    return out.to(orig_dtype)


class FiLMModulator(nn.Module):
    """Residual FiLM conditioning: `x * (1 + gamma) + beta` with zero-init stability."""

    def forward(self, x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
        if gamma.ndim == 2 and x.ndim == 3:
            gamma = gamma.unsqueeze(1)
            beta = beta.unsqueeze(1)
        return x * (1.0 + gamma) + beta


class HyperLoRALinear(nn.Module):
    """
    Linear layer with optional per-sample dynamic low-rank weight modulation:
        y = x @ W^T + scale * (x @ A_ctx) @ B_ctx
    Allows the Equilibrium Brain to adapt its internal operators dynamically
    from the input board text without hardcoding domain branches.
    """

    def __init__(self, in_features: int, out_features: int, rank: int = 16, bias: bool = False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.base = nn.Linear(in_features, out_features, bias=bias)
        self.scale = nn.Parameter(torch.tensor(0.1))

    def forward(
        self,
        x: torch.Tensor,
        lora_a: Optional[torch.Tensor] = None,
        lora_b: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        out = self.base(x)
        if lora_a is not None and lora_b is not None:
            # x: [B, ..., I], lora_a: [B, I, R], lora_b: [B, R, O]
            if x.ndim == 2:
                delta = torch.bmm(x.unsqueeze(1), lora_a)
                delta = torch.bmm(delta, lora_b).squeeze(1)
            elif x.ndim == 3:
                delta = torch.bmm(x, lora_a)
                delta = torch.bmm(delta, lora_b)
            else:
                orig_shape = x.shape[:-1]
                x_flat = x.view(x.shape[0], -1, self.in_features)
                delta = torch.bmm(torch.bmm(x_flat, lora_a), lora_b).view(*orig_shape, self.out_features)
            out = out + self.scale * delta
        return out


class QKNormMultiHeadAttention(nn.Module):
    """Self-attention with QK RMSNorm, optional 1D RoPE, causal mask, and additive bias."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.0,
        use_rope: bool = False,
        hyper_rank: int = 0,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout
        self.use_rope = use_rope

        if hyper_rank > 0:
            self.q_proj = HyperLoRALinear(d_model, d_model, rank=hyper_rank, bias=False)
            self.v_proj = HyperLoRALinear(d_model, d_model, rank=hyper_rank, bias=False)
        else:
            self.q_proj = nn.Linear(d_model, d_model, bias=False)
            self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.rope = RotaryEmbedding1D(self.head_dim) if use_rope else None

    def forward(
        self,
        x: torch.Tensor,
        key_mask: Optional[torch.Tensor] = None,
        attn_bias: Optional[torch.Tensor] = None,
        is_causal: bool = False,
        q_lora: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        v_lora: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        B, L, D = x.shape

        if isinstance(self.q_proj, HyperLoRALinear) and q_lora is not None:
            q = self.q_proj(x, q_lora[0], q_lora[1])
        else:
            q = self.q_proj(x)
        k = self.k_proj(x)
        if isinstance(self.v_proj, HyperLoRALinear) and v_lora is not None:
            v = self.v_proj(x, v_lora[0], v_lora[1])
        else:
            v = self.v_proj(x)

        q = self.q_norm(q.view(B, L, self.n_heads, self.head_dim).transpose(1, 2))
        k = self.k_norm(k.view(B, L, self.n_heads, self.head_dim).transpose(1, 2))
        v = v.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)

        if self.rope is not None:
            cos, sin = self.rope.get_cos_sin(L, x.device, q.dtype)
            q = self.rope.apply_rotary(q, cos, sin)
            k = self.rope.apply_rotary(k, cos, sin)

        p_drop = self.dropout if self.training else 0.0
        # Fast Flash/Memory-Efficient SDPA paths avoid allocating dense [B, H, L, L] zero masks
        if key_mask is None:
            if is_causal and attn_bias is None:
                out = F.scaled_dot_product_attention(
                    q, k, v,
                    attn_mask=None,
                    dropout_p=p_drop,
                    is_causal=True,
                )
            elif not is_causal and attn_bias is not None:
                out = F.scaled_dot_product_attention(
                    q, k, v,
                    attn_mask=attn_bias.to(q.dtype),
                    dropout_p=p_drop,
                    is_causal=False,
                )
            elif not is_causal and attn_bias is None:
                out = F.scaled_dot_product_attention(
                    q, k, v,
                    attn_mask=None,
                    dropout_p=p_drop,
                    is_causal=False,
                )
            else:
                neg_val = torch.finfo(q.dtype).min / 4.0
                causal = torch.triu(torch.ones((L, L), device=x.device, dtype=torch.bool), diagonal=1)
                sdpa_mask = attn_bias.to(q.dtype).masked_fill(causal.view(1, 1, L, L), neg_val)
                out = F.scaled_dot_product_attention(
                    q, k, v,
                    attn_mask=sdpa_mask,
                    dropout_p=p_drop,
                    is_causal=False,
                )
        else:
            neg_val = torch.finfo(q.dtype).min / 4.0
            head_dim = 1 if attn_bias is None else self.n_heads
            sdpa_mask = torch.zeros((B, head_dim, L, L), device=x.device, dtype=q.dtype)
            if is_causal:
                causal = torch.triu(torch.ones((L, L), device=x.device, dtype=torch.bool), diagonal=1)
                sdpa_mask = sdpa_mask.masked_fill(causal.view(1, 1, L, L), neg_val)
            invalid_k = ~key_mask.bool()
            sdpa_mask = sdpa_mask.masked_fill(invalid_k.view(B, 1, 1, L), neg_val)
            if attn_bias is not None:
                sdpa_mask = sdpa_mask + attn_bias.to(q.dtype)
            out = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=sdpa_mask,
                dropout_p=p_drop,
                is_causal=False,
            )

        out = out.transpose(1, 2).contiguous().view(B, L, D)
        return self.o_proj(out)


class QKNormCrossAttention(nn.Module):
    """
    Cross-attention compressing variable-length sequences `[B, Lk, Dk]` into
    `[B, M, Dq]`, returning exact per-token routing weights `[B, M, Lk]` for
    end-to-end UTF-8 byte bottleneck attribution.
    """

    def __init__(self, d_query: int, d_kv: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        assert d_query % n_heads == 0
        self.d_query = d_query
        self.n_heads = n_heads
        self.head_dim = d_query // n_heads

        self.q_proj = nn.Linear(d_query, d_query, bias=False)
        self.k_proj = nn.Linear(d_kv, d_query, bias=False)
        self.v_proj = nn.Linear(d_kv, d_query, bias=False)
        self.o_proj = nn.Linear(d_query, d_query, bias=False)

        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(
        self,
        queries: torch.Tensor,
        kv: torch.Tensor,
        key_mask: Optional[torch.Tensor] = None,
        key_bias: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, M, D = queries.shape
        L = kv.shape[1]

        q = self.q_norm(self.q_proj(queries).view(B, M, self.n_heads, self.head_dim).transpose(1, 2))
        k = self.k_norm(self.k_proj(kv).view(B, L, self.n_heads, self.head_dim).transpose(1, 2))
        v = self.v_proj(kv).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)

        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(q.float(), k.transpose(-2, -1).float()) * scale  # [B, H, M, L]

        if key_bias is not None:
            # key_bias: [B, L] or [B, 1, 1, L]
            if key_bias.ndim == 2:
                key_bias = key_bias[:, None, None, :]
            scores = scores + key_bias.float()

        if key_mask is not None:
            scores = scores.masked_fill(~key_mask.bool()[:, None, None, :], -1e9)

        weights = F.softmax(scores, dim=-1)  # [B, H, M, L] in fp32
        weights_drop = self.drop(weights).to(v.dtype)

        out = torch.matmul(weights_drop, v)  # [B, H, M, Dh]
        out = self.o_proj(out.transpose(1, 2).contiguous().view(B, M, D))

        # Head-averaged routing weights [B, M, L]
        routing_weights = weights.mean(dim=1)
        return out, routing_weights
