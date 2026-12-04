"""
Fast Historical Precedent Latent Retrieval Store (`PrecedentIndex`).

Maps latent `delta` (intervention) and `z_board` vectors discovered by `CruxBrain`
to REAL historical breakthrough wins & graveyard failures from `/home/antigravity/crux_data/final/`
using unit-normalized cosine similarity without calling any LLM.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from crux_model.inference.prescription import HistoricalPrecedent

_BUCKET_LABELS = {0: "GRAVEYARD", 1: "MID", 2: "BREAKTHROUGH"}


class PrecedentIndex:
    def __init__(
        self,
        delta_vecs: np.ndarray,
        board_vecs: np.ndarray,
        meta: List[Dict[str, Any]],
    ):
        assert delta_vecs.shape[0] == len(meta) and board_vecs.shape[0] == len(meta)
        self.meta = meta
        self.delta_t = F.normalize(torch.from_numpy(delta_vecs).float(), dim=-1)
        self.board_t = F.normalize(torch.from_numpy(board_vecs).float(), dim=-1)
        self.outcomes = np.array([int(m["outcome_bucket"]) for m in meta], dtype=np.int64)

    def __len__(self) -> int:
        return len(self.meta)

    @classmethod
    def save(
        cls,
        output_dir: str | Path,
        delta_vecs: np.ndarray,
        board_vecs: np.ndarray,
        meta: List[Dict[str, Any]],
    ) -> Path:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out / "vectors.npz",
            delta=delta_vecs.astype(np.float16),
            board=board_vecs.astype(np.float16),
        )
        with (out / "metadata.jsonl").open("w", encoding="utf-8") as f:
            for row in meta:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return out

    @classmethod
    def load(cls, index_dir: str | Path) -> "PrecedentIndex":
        d = Path(index_dir)
        npz = np.load(d / "vectors.npz")
        delta = npz["delta"].astype(np.float32)
        board = npz["board"].astype(np.float32)
        meta: List[Dict[str, Any]] = []
        with (d / "metadata.jsonl").open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    meta.append(json.loads(line))
        return cls(delta_vecs=delta, board_vecs=board, meta=meta)

    @torch.no_grad()
    def search(
        self,
        query_delta: torch.Tensor,
        query_board: Optional[torch.Tensor] = None,
        top_k: int = 3,
        outcome_filter: Optional[int] = None,
        board_weight: float = 0.30,
    ) -> List[HistoricalPrecedent]:
        if len(self.meta) == 0:
            return []

        qd = F.normalize(query_delta.detach().cpu().float().view(1, -1), dim=-1)
        sims = torch.matmul(qd, self.delta_t.T).squeeze(0)  # [N]
        if query_board is not None:
            qb = F.normalize(query_board.detach().cpu().float().view(1, -1), dim=-1)
            bsim = torch.matmul(qb, self.board_t.T).squeeze(0)
            sims = (1.0 - board_weight) * sims + board_weight * bsim

        if outcome_filter is not None:
            mask = torch.from_numpy(self.outcomes == int(outcome_filter))
            if mask.any():
                sims = sims.masked_fill(~mask, -1e9)

        k = min(max(1, top_k), len(self.meta))
        vals, idxs = torch.topk(sims, k=k, largest=True)

        results: List[HistoricalPrecedent] = []
        for sc, idx in zip(vals.tolist(), idxs.tolist()):
            if sc < -1e8:
                continue
            m = self.meta[idx]
            results.append(
                HistoricalPrecedent(
                    item_id=str(m["item_id"]),
                    similarity=round(float(sc), 4),
                    outcome_label=_BUCKET_LABELS.get(int(m["outcome_bucket"]), "MID"),
                    survival_pct=round(float(m["survival_pct"]), 1),
                    disruption_cd100=round(float(m["disruption_cd100"]), 1),
                    efficiency_pct=round(float(m["efficiency_pct"]), 1),
                    composite_pct=round(float(m["composite_pct"]), 1),
                    proposal_excerpt=str(m["proposal_excerpt"]),
                    baseline_excerpt=str(m["baseline_excerpt"]),
                )
            )
        return results
