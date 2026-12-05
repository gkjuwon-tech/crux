"""
Unified Single-Brain Planning Architecture (`CruxBrain`).

Encapsulates all 4 organs into ONE end-to-end differentiable model:
1. `encoder`   (`DynamicByteSlotEncoder`): UTF-8 byte surprise + entropy-adaptive slot compaction
2. `core`      (`DynamicEquilibriumBrain`): text-conditioned hypernetwork + recurrent settling
3. `world`     (`CruxEnergyWorldHead`): sparsemax attribution + world-transition forecast + energy
4. `flow_gen`  (`CruxFlowGenerator`): conditional rectified flow + energy/diversity surgical search
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from crux_model.config import ModelConfig
from crux_model.data.byte_codec import encode_utf8_bytes
from crux_model.models.byte_slot_encoder import DynamicByteSlotEncoder
from crux_model.models.energy_world_head import CruxEnergyWorldHead
from crux_model.models.equilibrium_core import DynamicEquilibriumBrain
from crux_model.models.flow_generator import CruxFlowGenerator


class CruxBrain(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = DynamicByteSlotEncoder(cfg)
        self.core = DynamicEquilibriumBrain(cfg)
        self.world = CruxEnergyWorldHead(cfg)
        self.flow_gen = CruxFlowGenerator(cfg)

    def forward_pair(
        self,
        baseline_bytes: torch.Tensor,
        baseline_mask: torch.Tensor,
        proposal_bytes: torch.Tensor,
        proposal_mask: torch.Tensor,
        struct_channels: Optional[torch.Tensor] = None,
        scalars: Optional[torch.Tensor] = None,
        force_drop_struct: bool = False,
        eq_steps: Optional[int] = None,
        compute_lm_loss: bool = True,
    ) -> Dict[str, torch.Tensor]:
        enc_out = self.encoder(
            baseline_bytes=baseline_bytes,
            baseline_mask=baseline_mask,
            proposal_bytes=proposal_bytes,
            proposal_mask=proposal_mask,
            struct_channels=struct_channels,
            scalars=scalars,
            force_drop_struct=force_drop_struct,
            compute_lm_loss=compute_lm_loss,
        )
        core_out = self.core(
            board_slots=enc_out["board_slots"],
            prop_slots=enc_out["prop_slots"],
            num_steps=eq_steps,
        )
        world_out = self.world(
            h_eq=core_out["h_eq"],
            board_ctx_vec=core_out["board_ctx_vec"],
            w_byte2slot_board=enc_out["w_byte2slot_board"],
            w_byte2slot_prop=enc_out["w_byte2slot_prop"],
        )
        return {
            **enc_out,
            **core_out,
            **world_out,
        }

    def forward_item(
        self,
        batch: Dict[str, torch.Tensor],
        compute_flow: bool = True,
        compute_hype: bool = False,
        eq_steps: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        # When training with hype vaccination enabled on this step, force raw-text mode on the clean
        # pass as well so clean vs hype comparisons are 100% struct-matched (zero shortcut drift)
        # AND simultaneously force the text encoder to learn without structural crutches.
        force_raw_clean = bool(compute_hype and "hype_proposal_bytes" in batch and self.training)
        out = self.forward_pair(
            baseline_bytes=batch["baseline_bytes"],
            baseline_mask=batch["baseline_mask"],
            proposal_bytes=batch["proposal_bytes"],
            proposal_mask=batch["proposal_mask"],
            struct_channels=batch.get("struct_channels"),
            scalars=batch.get("scalars"),
            force_drop_struct=force_raw_clean,
            eq_steps=eq_steps,
            compute_lm_loss=self.training,
        )

        if compute_flow and "targets" in batch:
            flow_out = self.flow_gen.compute_flow_matching_loss(
                z_board=out["z_board"],
                delta_real=out["delta"],
                targets=batch["targets"],
                sample_weight=batch.get("sample_weight"),
            )
            out.update(flow_out)

        if compute_hype and "hype_proposal_bytes" in batch:
            # Force struct_channels dropped for hype pass so invariance relies purely on raw text immunity
            hype_out = self.forward_pair(
                baseline_bytes=batch["baseline_bytes"],
                baseline_mask=batch["baseline_mask"],
                proposal_bytes=batch["hype_proposal_bytes"],
                proposal_mask=batch["hype_proposal_mask"],
                struct_channels=None,
                scalars=None,
                force_drop_struct=True,
                eq_steps=eq_steps,
                compute_lm_loss=False,
            )
            out["hype_energy"] = hype_out["energy"]
            out["hype_preds"] = hype_out["preds"]
            out["hype_delta"] = hype_out["delta"]

            # In eval mode, clean `out` may have used struct_channels; compute matched raw-text
            # reference so hype drift measures ONLY the injected fluff text, never struct mismatch.
            if not self.training and batch.get("struct_channels") is not None:
                clean_raw = self.forward_pair(
                    baseline_bytes=batch["baseline_bytes"],
                    baseline_mask=batch["baseline_mask"],
                    proposal_bytes=batch["proposal_bytes"],
                    proposal_mask=batch["proposal_mask"],
                    struct_channels=None,
                    scalars=None,
                    force_drop_struct=True,
                    eq_steps=eq_steps,
                    compute_lm_loss=False,
                )
                out["hype_ref_energy"] = clean_raw["energy"]
                out["hype_ref_preds"] = clean_raw["preds"]
                out["hype_ref_delta"] = clean_raw["delta"]
            else:
                out["hype_ref_energy"] = out["energy"]
                out["hype_ref_preds"] = out["preds"]
                out["hype_ref_delta"] = out["delta"]

        return out

    def forward_twin(
        self,
        batch: Dict[str, torch.Tensor],
        eq_steps: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Siamese pass over `(baseline, winner)` vs `(baseline, loser)` sharing a single
        baseline board encoding (saves 33% encoder compute and eliminates board dropout noise).
        """
        B = batch["baseline_bytes"].shape[0]
        device = batch["baseline_bytes"].device
        dtype = self.encoder.slot_queries.dtype
        zero_sc = torch.zeros((B, 3, self.cfg.struct_dim), device=device, dtype=dtype)
        zero_sv = torch.zeros((B, self.cfg.num_scalar_features), device=device, dtype=dtype)
        zero_active = torch.zeros((B,), device=device, dtype=dtype)
        aux_tokens = torch.cat(
            [self.encoder.struct_proj(zero_sc), self.encoder.scalar_proj(zero_sv).unsqueeze(1)],
            dim=1,
        )

        # Encode shared baseline board ONCE
        board_out = self.encoder.encode_stream(
            batch["baseline_bytes"],
            batch["baseline_mask"],
            role_id=0,
            struct_tokens=aux_tokens[:, :1, :],
            struct_active_mask=zero_active,
            compute_lm_loss=False,
        )

        # Encode winner and loser proposals separately (pure raw text, no struct shortcuts)
        win_prop = self.encoder.encode_stream(
            batch["winner_bytes"],
            batch["winner_mask"],
            role_id=1,
            struct_tokens=aux_tokens[:, 1:, :],
            struct_active_mask=zero_active,
            compute_lm_loss=self.training,
        )
        lose_prop = self.encoder.encode_stream(
            batch["loser_bytes"],
            batch["loser_mask"],
            role_id=1,
            struct_tokens=aux_tokens[:, 1:, :],
            struct_active_mask=zero_active,
            compute_lm_loss=self.training,
        )

        # Batch winner & loser together through core + world for maximum A100 Tensor Core throughput!
        board_cat = torch.cat([board_out["slots"], board_out["slots"]], dim=0)
        prop_cat = torch.cat([win_prop["slots"], lose_prop["slots"]], dim=0)
        w_board_cat = torch.cat([board_out["w_byte2slot"], board_out["w_byte2slot"]], dim=0)
        w_prop_cat = torch.cat([win_prop["w_byte2slot"], lose_prop["w_byte2slot"]], dim=0)

        core_cat = self.core(board_slots=board_cat, prop_slots=prop_cat, num_steps=eq_steps)
        world_cat = self.world(
            h_eq=core_cat["h_eq"],
            board_ctx_vec=core_cat["board_ctx_vec"],
            w_byte2slot_board=w_board_cat,
            w_byte2slot_prop=w_prop_cat,
        )

        win_out: Dict[str, torch.Tensor] = {
            "board_slots": board_out["slots"],
            "prop_slots": win_prop["slots"],
            "byte_lm_loss": win_prop["byte_lm_loss"],
        }
        lose_out: Dict[str, torch.Tensor] = {
            "board_slots": board_out["slots"],
            "prop_slots": lose_prop["slots"],
            "byte_lm_loss": lose_prop["byte_lm_loss"],
        }
        for src in (core_cat, world_cat):
            for k, v in src.items():
                if torch.is_tensor(v) and v.ndim >= 1 and v.shape[0] == 2 * B:
                    win_out[k] = v[:B]
                    lose_out[k] = v[B:]
                else:
                    win_out[k] = v
                    lose_out[k] = v

        return {
            "win": win_out,
            "lose": lose_out,
        }

    def forward(
        self,
        batch: Dict[str, torch.Tensor],
        mode: str = "item",
        compute_flow: bool = True,
        compute_hype: bool = False,
        twin_batch: Optional[Dict[str, torch.Tensor]] = None,
        eq_steps: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Unified `nn.Module.forward` dispatcher so DDP and FSDP gradient hooks fire natively.
        Modes: `item`, `twin`, `joint`, or `board_only`.
        """
        if mode == "item":
            return self.forward_item(
                batch,
                compute_flow=compute_flow,
                compute_hype=compute_hype,
                eq_steps=eq_steps,
            )
        if mode == "twin":
            return self.forward_twin(batch, eq_steps=eq_steps)
        if mode == "joint":
            item_out = self.forward_item(
                batch,
                compute_flow=compute_flow,
                compute_hype=compute_hype,
                eq_steps=eq_steps,
            )
            twin_out = self.forward_twin(twin_batch, eq_steps=eq_steps) if twin_batch is not None else None
            return {"item": item_out, "twin": twin_out}
        if mode == "board_only":
            return self.encode_board_only(
                batch["baseline_bytes"],
                batch["baseline_mask"],
                eq_steps=eq_steps,
            )
        raise ValueError(f"Unknown CruxBrain forward mode: {mode}")

    def encode_board_only(
        self,
        baseline_bytes: torch.Tensor,
        baseline_mask: torch.Tensor,
        eq_steps: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Encode a baseline board even when the user has NO proposal yet
        (empty proposal passes `[BOS, EOS]`), returning settled `z_board` and
        board bottleneck attributions for open-ended intervention discovery.
        """
        B = baseline_bytes.shape[0]
        device = baseline_bytes.device
        empty_ids, empty_mask = encode_utf8_bytes("", 8)
        prop_ids = torch.from_numpy(empty_ids).to(device).unsqueeze(0).expand(B, -1)
        prop_mask = torch.from_numpy(empty_mask).to(device).unsqueeze(0).expand(B, -1)
        return self.forward_pair(
            baseline_bytes=baseline_bytes,
            baseline_mask=baseline_mask,
            proposal_bytes=prop_ids,
            proposal_mask=prop_mask,
            struct_channels=None,
            scalars=None,
            force_drop_struct=True,
            eq_steps=eq_steps,
            compute_lm_loss=False,
        )

    @torch.no_grad()
    def discover_pivots(
        self,
        z_board: torch.Tensor,
        num_pivots: int = 4,
        oversample_factor: int = 2,
        flow_steps: int = 14,
        cfg_scale: float = 2.0,
        guidance_steps: int = 6,
        guidance_lr: float = 0.12,
        bloat_weight: float = 0.50,
        unc_weight: float = 0.25,
        diversity_weight: float = 0.35,
        target_profile: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Sample `num_pivots * oversample_factor` candidate interventions using Rectified Flow
        + Energy/Parsimony/Diversity guidance, evaluate every candidate through `world`,
        and return the top `num_pivots` maximally diverse, high-leverage surgical pivots.
        """
        B, D = z_board.shape
        M_cand = max(num_pivots, num_pivots * oversample_factor)
        deltas_cand, _ = self.flow_gen.sample_interventions(
            z_board=z_board,
            target_profile=target_profile,
            num_samples=M_cand,
            steps=flow_steps,
            cfg_scale=cfg_scale,
            energy_fn=self.world.evaluate_intervention,
            guidance_steps=guidance_steps,
            guidance_lr=guidance_lr,
            bloat_weight=bloat_weight,
            unc_weight=unc_weight,
            diversity_weight=diversity_weight,
            with_grad_flow=False,
        )

        z_flat = z_board.unsqueeze(1).expand(B, M_cand, D).reshape(B * M_cand, D)
        ev = self.world.evaluate_intervention(z_flat, deltas_cand.reshape(B * M_cand, D))

        energies = ev["energy"].view(B, M_cand)
        preds = ev["preds"].view(B, M_cand, 4)
        stds = ev["std"].view(B, M_cand, 4)
        comp = ev["pred_complexity"].view(B, M_cand)
        b_probs = ev["bucket_probs"].view(B, M_cand, 3)

        # Greedy diverse selection balancing lowest energy and cosine novelty across chosen pivots
        normed = F.normalize(deltas_cand, dim=-1)
        chosen_indices: List[List[int]] = []
        for b in range(B):
            selected: List[int] = []
            avail = list(range(M_cand))
            for _ in range(min(num_pivots, M_cand)):
                best_idx = avail[0]
                best_score = -1e9
                for idx in avail:
                    util = float(-energies[b, idx])
                    if selected:
                        sims = torch.mv(normed[b, selected], normed[b, idx]).max().item()
                        util -= diversity_weight * max(0.0, sims)
                    if util > best_score:
                        best_score = util
                        best_idx = idx
                selected.append(best_idx)
                avail.remove(best_idx)
            chosen_indices.append(selected)

        sel_t = torch.tensor(chosen_indices, device=z_board.device, dtype=torch.long)  # [B, K]
        b_idx = torch.arange(B, device=z_board.device).unsqueeze(-1)
        return {
            "pivot_deltas": deltas_cand[b_idx, sel_t],     # [B, K, D]
            "pivot_preds": preds[b_idx, sel_t],            # [B, K, 4]
            "pivot_stds": stds[b_idx, sel_t],              # [B, K, 4]
            "pivot_energies": energies[b_idx, sel_t],      # [B, K]
            "pivot_complexity": comp[b_idx, sel_t],        # [B, K]
            "pivot_bucket_probs": b_probs[b_idx, sel_t],   # [B, K, 3]
        }

    def parameter_groups(self, weight_decay: float) -> List[Dict[str, object]]:
        decay, no_decay = [], []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if param.ndim <= 1 or "norm" in name or "bias" in name or "emb" in name:
                no_decay.append(param)
            else:
                decay.append(param)
        return [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]

    def count_parameters(self) -> Dict[str, int]:
        counts = {
            "encoder": sum(p.numel() for p in self.encoder.parameters()),
            "core": sum(p.numel() for p in self.core.parameters()),
            "world": sum(p.numel() for p in self.world.parameters()),
            "flow_gen": sum(p.numel() for p in self.flow_gen.parameters()),
        }
        counts["total"] = sum(counts.values())
        counts["trainable"] = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return counts
