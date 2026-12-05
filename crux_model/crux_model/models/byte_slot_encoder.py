"""
Zero-LLM Entropy-Adaptive UTF-8 Byte-to-Slot Encoder (`DynamicByteSlotEncoder`).

Key mechanisms (ZERO BPE/LLM, ZERO domain labels):
1. Shared UTF-8 byte embedding (`0..255 + PAD/BOS/EOS/SEP`) + multi-scale causal
   depthwise-separable convolutions (capturing subwords, numerals, CJK/Hangul syllables, code).
2. Local causal byte transformer blocks + self-supervised next-byte prediction head:
   computes per-byte information surprise `s_i = clamp(CE(b_{i+1}), 0, 8)` so dense
   filler words get low surprise and structural constraints/numbers/mechanics get high surprise.
3. Entropy-Adaptive Slot Compaction (Perceiver Cross-Attention):
   compresses arbitrary-length text into `M` continuous force/constraint slots while adding
   learned `beta_surprise * log(1 + s_i)` attention bias — dynamically focusing slot budget
   on high-surprise急소 regions — and returning `W_byte2slot [B, M, L]` for span attribution.
4. Gated Structural-Channel Fusion with DDP-safe Modality Dropout:
   absorbs the 3x512 Blake2b structural diff channels & 3 scalar cues when present,
   randomly dropping them during training (`p_struct_drop`) while keeping parameters in the
   autograd graph so pure raw-text inference requires zero precomputed tags.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from crux_model.config import ModelConfig
from crux_model.data.byte_codec import PAD_BYTE
from crux_model.models.layers import QKNormCrossAttention, QKNormMultiHeadAttention, RMSNorm, SwiGLU


class CausalDepthwiseConvBlock(nn.Module):
    """Causal multi-scale depthwise-separable convolution over raw byte streams."""

    def __init__(self, dim: int, kernel_size: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.norm = RMSNorm(dim)
        self.dw = nn.Conv1d(dim, dim, kernel_size=kernel_size, groups=dim, bias=True)
        self.pw1 = nn.Linear(dim, dim * 2, bias=False)
        self.pw2 = nn.Linear(dim * 2, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, D]
        h = self.norm(x).transpose(1, 2)  # [B, D, L]
        h = F.pad(h, (self.kernel_size - 1, 0))
        h = self.dw(h).transpose(1, 2)
        h = self.pw2(F.silu(self.pw1(h)))
        return x + h


class ByteCausalBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = QKNormMultiHeadAttention(dim, n_heads=n_heads, dropout=dropout, use_rope=True)
        self.norm2 = RMSNorm(dim)
        self.ffn = SwiGLU(dim, int(dim * 2.5), dropout=dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # Streams are strictly right-padded ([BOS, ..., EOS, PAD...]), so pure causal attention is mathematically
        # identical on all valid positions and activates fast native Flash/MemEfficient SDPA without dense masks.
        x = x + self.attn(self.norm1(x), key_mask=None, is_causal=True)
        x = x + self.ffn(self.norm2(x))
        return x


class SlotRefineBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = QKNormMultiHeadAttention(dim, n_heads=n_heads, dropout=dropout, use_rope=False)
        self.norm2 = RMSNorm(dim)
        self.ffn = SwiGLU(dim, int(dim * 2.5), dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), is_causal=False)
        x = x + self.ffn(self.norm2(x))
        return x


class DynamicByteSlotEncoder(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        d_byte = cfg.d_byte
        d_model = cfg.d_model
        n_slots = cfg.n_slots
        # Pick byte-level head count dividing d_byte cleanly
        byte_heads = max(2, min(cfg.n_heads, d_byte // 32))
        while d_byte % byte_heads != 0 and byte_heads > 1:
            byte_heads -= 1

        self.byte_emb = nn.Embedding(cfg.byte_vocab_size, d_byte, padding_idx=PAD_BYTE)
        # Role embedding: 0 = baseline board, 1 = proposal / intervention
        self.role_emb = nn.Embedding(2, d_byte)

        kernel_sizes = [3, 5, 9, 13][: max(1, cfg.enc_conv_layers)]
        self.conv_blocks = nn.ModuleList([CausalDepthwiseConvBlock(d_byte, k) for k in kernel_sizes])
        self.byte_blocks = nn.ModuleList(
            [ByteCausalBlock(d_byte, n_heads=byte_heads, dropout=cfg.dropout) for _ in range(cfg.enc_byte_layers)]
        )
        self.byte_final_norm = RMSNorm(d_byte)

        # Self-supervised causal next-byte predictor for information surprise
        self.byte_lm_head = nn.Linear(d_byte, cfg.byte_vocab_size, bias=False)
        self.surprise_scale = nn.Parameter(torch.tensor(0.35))

        # Perceiver dynamic slot queries: separate role initialization but shared cross-attention engine
        self.slot_queries = nn.Parameter(torch.randn(2, n_slots, d_model) * 0.02)
        self.kv_proj = nn.Linear(d_byte, d_model, bias=False)
        self.slot_xattn = QKNormCrossAttention(d_model, d_model, n_heads=cfg.n_heads, dropout=cfg.dropout)
        self.slot_ffn_norm = RMSNorm(d_model)
        self.slot_ffn = SwiGLU(d_model, int(d_model * 2.5), dropout=cfg.dropout)

        self.slot_refine = nn.ModuleList(
            [SlotRefineBlock(d_model, n_heads=cfg.n_heads, dropout=cfg.dropout) for _ in range(cfg.enc_slot_refine_layers)]
        )
        self.slot_out_norm = RMSNorm(d_model)

        # Gated Structural Diff + Scalar Fusion (3x512 Blake2b vectors -> 3 tokens, fused smoothly)
        self.struct_proj = nn.Sequential(
            nn.Linear(cfg.struct_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.scalar_proj = nn.Sequential(
            nn.Linear(cfg.num_scalar_features, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, d_model),
        )
        self.struct_gate_attn = QKNormCrossAttention(d_model, d_model, n_heads=cfg.n_heads, dropout=cfg.dropout)
        self.struct_gate_proj = nn.Linear(d_model * 2, d_model)

    def encode_stream(
        self,
        byte_ids: torch.Tensor,
        attn_mask: torch.Tensor,
        role_id: int,
        struct_tokens: Optional[torch.Tensor] = None,
        struct_active_mask: Optional[torch.Tensor] = None,
        compute_lm_loss: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """
        Encode either the baseline board (`role_id=0`) or proposal (`role_id=1`)
        into `M` continuous slots + byte surprise + byte-to-slot routing matrix.
        """
        B, L_orig = byte_ids.shape
        # Dynamic trailing-pad trimming: cuts O(L^2) byte attention compute by 2-3x on A100
        # while keeping Tensor Core alignment (multiple of 16) and exact mathematical equivalence
        # on all valid positions (right-padded streams).
        if L_orig > 16 and not torch.compiler.is_compiling():
            valid_lens = attn_mask.sum(dim=1)
            max_valid = int(valid_lens.max().item())
            L = min(L_orig, max(16, ((max_valid + 15) // 16) * 16))
        else:
            L = L_orig

        b_ids_t = byte_ids[:, :L]
        mask_t = attn_mask[:, :L]

        role_vec = self.role_emb.weight[role_id].view(1, 1, -1)
        h = self.byte_emb(b_ids_t)
        if self.training:
            # Light byte-position dropout (6%) prevents memorizing exact byte strings of repeated
            # twin winners while keeping causal next-byte targets intact and eval() deterministic.
            keep_mask = (torch.rand((B, L, 1), device=h.device) > 0.06).to(h.dtype)
            h = h * keep_mask
        h = h + role_vec

        use_ckpt = self.cfg.grad_checkpointing and self.training and torch.is_grad_enabled()
        for conv in self.conv_blocks:
            h = conv(h)
        for blk in self.byte_blocks:
            if use_ckpt:
                h = grad_checkpoint(blk, h, mask_t, use_reentrant=False)
            else:
                h = blk(h, mask_t)
        h = self.byte_final_norm(h)

        # Compute per-byte information surprise (causal next-byte NLL)
        # Index i receives surprise matching how unexpected byte i was when predicted by step i-1.
        logits = self.byte_lm_head(h[:, :-1, :])  # [B, L-1, V]
        targets = b_ids_t[:, 1:]  # [B, L-1]
        valid_next = mask_t[:, 1:] & (targets != PAD_BYTE)

        step_loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]).float(),
            targets.reshape(-1),
            reduction="none",
        ).view(B, L - 1)
        step_loss = step_loss * valid_next.float()

        byte_surprise_t = torch.zeros((B, L), device=byte_ids.device, dtype=torch.float32)
        byte_surprise_t[:, 1:] = step_loss.detach().clamp(0.0, 8.0)

        if compute_lm_loss:
            denom = valid_next.float().sum().clamp(min=1.0)
            byte_lm_loss = step_loss.sum() / denom
        else:
            byte_lm_loss = step_loss.new_zeros(())

        # Entropy-adaptive slot compaction: higher log(1 + surprise) boosts cross-attention score
        surprise_bias = self.surprise_scale * torch.log1p(byte_surprise_t)  # [B, L]
        kv = self.kv_proj(h)  # [B, L, d_model]
        q_init = self.slot_queries[role_id : role_id + 1].expand(B, -1, -1)  # [B, M, d_model]

        attn_out, w_byte2slot_t = self.slot_xattn(
            queries=q_init,
            kv=kv,
            key_mask=mask_t,
            key_bias=surprise_bias,
        )
        slots = q_init + attn_out
        slots = slots + self.slot_ffn(self.slot_ffn_norm(slots))

        # Gated fusion with auxiliary structural cues (always executes cleanly for DDP safety)
        if struct_tokens is not None and struct_active_mask is not None:
            st_out, _ = self.struct_gate_attn(queries=slots, kv=struct_tokens)
            gate = torch.sigmoid(self.struct_gate_proj(torch.cat([slots, st_out], dim=-1)))
            gate = gate * struct_active_mask.view(B, 1, 1).to(slots.dtype)
            slots = slots + gate * st_out

        for rblk in self.slot_refine:
            if use_ckpt:
                slots = grad_checkpoint(rblk, slots, use_reentrant=False)
            else:
                slots = rblk(slots)
        slots = self.slot_out_norm(slots)

        if L < L_orig:
            pad_right = L_orig - L
            w_byte2slot = F.pad(w_byte2slot_t, (0, pad_right))
            byte_surprise = F.pad(byte_surprise_t, (0, pad_right))
        else:
            w_byte2slot = w_byte2slot_t
            byte_surprise = byte_surprise_t

        return {
            "slots": slots,                  # [B, M, D]
            "w_byte2slot": w_byte2slot,      # [B, M, L_orig] (FP32)
            "byte_surprise": byte_surprise,  # [B, L_orig] (FP32)
            "byte_lm_loss": byte_lm_loss,    # scalar
        }

    def forward(
        self,
        baseline_bytes: torch.Tensor,
        baseline_mask: torch.Tensor,
        proposal_bytes: torch.Tensor,
        proposal_mask: torch.Tensor,
        struct_channels: Optional[torch.Tensor] = None,
        scalars: Optional[torch.Tensor] = None,
        force_drop_struct: bool = False,
        compute_lm_loss: bool = True,
    ) -> Dict[str, torch.Tensor]:
        B = baseline_bytes.shape[0]
        device = baseline_bytes.device
        dtype = self.slot_queries.dtype

        # Prepare DDP-safe structural cue tokens even when struct_channels=None or dropped
        if struct_channels is None:
            sc = torch.zeros((B, 3, self.cfg.struct_dim), device=device, dtype=dtype)
            has_struct = torch.zeros((B,), device=device, dtype=torch.bool)
        else:
            sc = struct_channels.to(device=device, dtype=dtype)
            has_struct = torch.ones((B,), device=device, dtype=torch.bool)

        if scalars is None:
            sv = torch.zeros((B, self.cfg.num_scalar_features), device=device, dtype=dtype)
        else:
            sv = scalars.to(device=device, dtype=dtype)

        if force_drop_struct:
            active = torch.zeros((B,), device=device, dtype=dtype)
        elif self.training and self.cfg.p_struct_drop > 0.0:
            keep = (torch.rand((B,), device=device) >= self.cfg.p_struct_drop) & has_struct
            active = keep.to(dtype)
        else:
            active = has_struct.to(dtype)

        # Always run struct_proj / scalar_proj so no parameters go unused in DDP
        struct_toks = self.struct_proj(sc * active.view(B, 1, 1))  # [B, 3, D]
        scalar_tok = self.scalar_proj(sv * active.view(B, 1)).unsqueeze(1)  # [B, 1, D]
        aux_tokens = torch.cat([struct_toks, scalar_tok], dim=1)  # [B, 4, D]

        # Channel 0 is board context; channels 1,2 + scalars describe intervention diff
        board_out = self.encode_stream(
            baseline_bytes,
            baseline_mask,
            role_id=0,
            struct_tokens=aux_tokens[:, :1, :],
            struct_active_mask=active,
            compute_lm_loss=compute_lm_loss,
        )
        prop_out = self.encode_stream(
            proposal_bytes,
            proposal_mask,
            role_id=1,
            struct_tokens=aux_tokens[:, 1:, :],
            struct_active_mask=active,
            compute_lm_loss=compute_lm_loss,
        )

        return {
            "board_slots": board_out["slots"],
            "prop_slots": prop_out["slots"],
            "w_byte2slot_board": board_out["w_byte2slot"],
            "w_byte2slot_prop": prop_out["w_byte2slot"],
            "byte_surprise_board": board_out["byte_surprise"],
            "byte_surprise_prop": prop_out["byte_surprise"],
            "byte_lm_loss": 0.5 * (board_out["byte_lm_loss"] + prop_out["byte_lm_loss"]),
        }
