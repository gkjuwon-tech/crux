"""
Build a compact FP16 historical precedent retrieval index (`PrecedentIndex`) from
`/home/antigravity/crux_data/final/crux_items_train.parquet` using a trained `CruxBrain`.

Streams Parquet row-groups with bounded RAM and zero domain/source exposure.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pyarrow.parquet as pq
import torch

from crux_model.config import load_config
from crux_model.data.byte_codec import encode_utf8_bytes
from crux_model.inference.retrieval import PrecedentIndex
from crux_model.models.crux_brain import CruxBrain
from crux_model.train.checkpoint import load_checkpoint


@torch.no_grad()
def build_index(
    config_path: str | Path,
    checkpoint_path: str | Path,
    output_dir: str | Path,
    max_items: int = 50000,
    batch_size: int = 64,
    split: str = "train",
) -> Path:
    cfg = load_config(config_path)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    model = CruxBrain(cfg.model).to(device).eval()
    ckpt = torch.load(Path(checkpoint_path), map_location=device, weights_only=False)
    state = ckpt["ema"] if ckpt.get("ema") is not None else ckpt["model"]
    model.load_state_dict(state, strict=True)

    pq_path = Path(cfg.data.final_dir) / f"crux_items_{split}.parquet"
    pf = pq.ParquetFile(pq_path)

    cols = [
        "item_id",
        "baseline_context",
        "proposal_text",
        "score_survival_tier",
        "score_disruption",
        "score_crux_efficiency",
        "score_crux_composite",
        "outcome_bucket",
    ]
    for c in cols:
        assert not c.startswith("_audit_") and c not in ("domain", "source")

    deltas_all: List[np.ndarray] = []
    boards_all: List[np.ndarray] = []
    meta_all: List[Dict[str, Any]] = []

    seen = 0
    # Sample evenly across row groups to capture graveyard (0), mid (1), and breakthroughs (2) across domains
    for rg in range(pf.num_row_groups):
        if seen >= max_items:
            break
        tbl = pf.read_row_group(rg, columns=cols)
        d = {c: tbl[c].to_pylist() for c in cols}
        n = len(d["item_id"])
        del tbl

        # Stride across rows in each row group so truncated smoke builds hit diverse items
        take_per_rg = max(1, (max_items // max(1, pf.num_row_groups)) + 1)
        step = max(1, n // take_per_rg)
        indices = list(range(0, n, step))

        for start in range(0, len(indices), batch_size):
            if seen >= max_items:
                break
            chunk = indices[start : start + batch_size]
            if seen + len(chunk) > max_items:
                chunk = chunk[: max_items - seen]

            b_ids, b_masks, p_ids, p_masks = [], [], [], []
            for idx in chunk:
                bi, bm = encode_utf8_bytes(d["baseline_context"][idx], cfg.data.max_baseline_bytes)
                pi, pm = encode_utf8_bytes(d["proposal_text"][idx], cfg.data.max_proposal_bytes)
                b_ids.append(bi)
                b_masks.append(bm)
                p_ids.append(pi)
                p_masks.append(pm)

            bt = torch.from_numpy(np.stack(b_ids)).to(device)
            bmt = torch.from_numpy(np.stack(b_masks)).to(device)
            pt = torch.from_numpy(np.stack(p_ids)).to(device)
            pmt = torch.from_numpy(np.stack(p_masks)).to(device)

            out = model.forward_pair(
                baseline_bytes=bt,
                baseline_mask=bmt,
                proposal_bytes=pt,
                proposal_mask=pmt,
                force_drop_struct=True,
                eq_steps=cfg.model.eq_steps_eval,
                compute_lm_loss=False,
            )
            deltas_all.append(out["delta"].float().cpu().numpy())
            boards_all.append(out["z_board"].float().cpu().numpy())

            for idx in chunk:
                p_txt = (d["proposal_text"][idx] or "").replace("\n", " ").strip()
                b_txt = (d["baseline_context"][idx] or "").replace("\n", " ").strip()
                meta_all.append({
                    "item_id": str(d["item_id"][idx]),
                    "outcome_bucket": int(d["outcome_bucket"][idx]),
                    "survival_pct": float(d["score_survival_tier"][idx]),
                    "disruption_cd100": float(d["score_disruption"][idx]),
                    "efficiency_pct": float(d["score_crux_efficiency"][idx]),
                    "composite_pct": float(d["score_crux_composite"][idx]),
                    "proposal_excerpt": p_txt[:180],
                    "baseline_excerpt": b_txt[:140],
                })
            seen += len(chunk)

    delta_mat = np.concatenate(deltas_all, axis=0) if deltas_all else np.zeros((0, cfg.model.d_model), dtype=np.float16)
    board_mat = np.concatenate(boards_all, axis=0) if boards_all else np.zeros((0, cfg.model.d_model), dtype=np.float16)
    out_path = PrecedentIndex.save(output_dir, delta_mat, board_mat, meta_all)
    print(f"[PrecedentIndex] Saved {len(meta_all):,} indexed cases -> {out_path}", flush=True)
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Build CRUX historical precedent index")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--max-items", type=int, default=50000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--split", type=str, default="train")
    args = parser.parse_args()
    build_index(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        output_dir=args.output_dir,
        max_items=args.max_items,
        batch_size=args.batch_size,
        split=args.split,
    )


if __name__ == "__main__":
    main()
