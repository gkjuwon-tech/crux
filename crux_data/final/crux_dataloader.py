"""
`급소 (CRUX)` Standalone Non-LLM PyTorch Dataset & DataLoader.

ZERO LLM dependencies:
- Encodes proposal + baseline context into raw UTF-8 byte IDs (`uint8`/`long`, 0..255, PAD=256, SEP=257)
  suitable for byte-level / non-LLM dynamic hypernetwork encoders.
- Encodes non-LLM structural diffs (`baseline_common_elements`, `removed_from_baseline`,
  `added_novel_elements`) into fixed-width signed feature-hash tensors (zero domain hardcoding).
- Exposes domain-agnostic targets (`score_survival_tier`, `score_disruption`,
  `score_crux_efficiency`, `score_crux_composite`, `outcome_bucket`).
- STRICT AUDIT GUARD: Explicitly refuses to expose any `_audit_*`, `domain`, or `source` field.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader, IterableDataset

PAD_BYTE = 256
SEP_BYTE = 257
BYTE_VOCAB_SIZE = 258
DEFAULT_STRUCT_DIM = 512


def text_to_byte_ids(text: str, max_len: int) -> np.ndarray:
    raw = (text or "").encode("utf-8", errors="ignore")[:max_len]
    arr = np.full(max_len, PAD_BYTE, dtype=np.int64)
    if raw:
        b = np.frombuffer(raw, dtype=np.uint8).astype(np.int64)
        arr[: len(b)] = b
    return arr


def pack_pair_bytes(part_a: str, part_b: str, max_len: int = 768) -> Tuple[np.ndarray, np.ndarray]:
    ba = (part_a or "").encode("utf-8", errors="ignore")
    bb = (part_b or "").encode("utf-8", errors="ignore")
    # Budget 45% baseline, 55% intervention proposal so neither truncates the other
    lim_a = max_len // 2 - 2
    lim_b = max_len - lim_a - 1
    ba = ba[:lim_a]
    bb = bb[:lim_b]
    ids = np.full(max_len, PAD_BYTE, dtype=np.int64)
    mask = np.zeros(max_len, dtype=np.bool_)
    pos = 0
    if ba:
        arr_a = np.frombuffer(ba, dtype=np.uint8).astype(np.int64)
        ids[pos : pos + len(arr_a)] = arr_a
        pos += len(arr_a)
    ids[pos] = SEP_BYTE
    pos += 1
    if bb:
        arr_b = np.frombuffer(bb, dtype=np.uint8).astype(np.int64)
        ids[pos : pos + len(arr_b)] = arr_b
        pos += len(arr_b)
    mask[:pos] = True
    return ids, mask


def parse_json_str_list(s: Optional[str]) -> List[str]:
    if not s:
        return []
    try:
        v = json.loads(s)
        return [str(x) for x in v if x] if isinstance(v, list) else []
    except Exception:
        return []


def signed_hash_bag(tokens: List[str], dim: int = DEFAULT_STRUCT_DIM) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    for tok in tokens:
        h = hashlib.blake2b(tok.encode("utf-8", errors="ignore"), digest_size=8).digest()
        val = int.from_bytes(h, "little", signed=False)
        idx = val % dim
        sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
        vec[idx] += sign
    norm = float(np.linalg.norm(vec))
    if norm > 1e-6:
        vec /= norm
    return vec


def encode_structural_channels(
    baseline_common_json: Optional[str],
    removed_json: Optional[str],
    added_json: Optional[str],
    dim: int = DEFAULT_STRUCT_DIM,
) -> np.ndarray:
    """Returns [3, dim] float32 tensor: channel 0=baseline common, 1=removed, 2=added."""
    c0 = signed_hash_bag(parse_json_str_list(baseline_common_json), dim=dim)
    c1 = signed_hash_bag(parse_json_str_list(removed_json), dim=dim)
    c2 = signed_hash_bag(parse_json_str_list(added_json), dim=dim)
    return np.stack([c0, c1, c2], axis=0)


class CruxItemDataset(IterableDataset):
    """Streaming Parquet row-group IterableDataset for `crux_items_{train,val,test}.parquet`."""

    MODEL_COLUMNS = [
        "item_id",
        "baseline_context",
        "proposal_text",
        "baseline_common_elements",
        "removed_from_baseline",
        "added_novel_elements",
        "structural_novelty_ratio",
        "complexity_norm",
        "hype_density",
        "score_survival_tier",
        "score_disruption",
        "score_crux_efficiency",
        "score_crux_composite",
        "outcome_bucket",
        "sample_weight",
    ]

    def __init__(
        self,
        parquet_path: str | Path,
        max_byte_len: int = 768,
        struct_dim: int = DEFAULT_STRUCT_DIM,
        shuffle_row_groups: bool = False,
        seed: int = 42,
    ):
        super().__init__()
        self.parquet_path = Path(parquet_path)
        self.max_byte_len = max_byte_len
        self.struct_dim = struct_dim
        self.shuffle_row_groups = shuffle_row_groups
        self.seed = seed

        pf = pq.ParquetFile(self.parquet_path)
        self.num_row_groups = pf.num_row_groups
        self.num_rows = pf.metadata.num_rows

        # Strict check: never include any _audit_* or domain/source column in MODEL_COLUMNS
        for c in self.MODEL_COLUMNS:
            assert not c.startswith("_audit_") and c not in ("domain", "source"), f"Forbidden leak column: {c}"

    def __len__(self) -> int:
        return self.num_rows

    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        pf = pq.ParquetFile(self.parquet_path)
        worker = torch.utils.data.get_worker_info()
        rg_indices = list(range(pf.num_row_groups))
        if self.shuffle_row_groups:
            rng = np.random.default_rng(self.seed)
            rng.shuffle(rg_indices)
        if worker is not None:
            rg_indices = rg_indices[worker.id :: worker.num_workers]

        for rg in rg_indices:
            tbl = pf.read_row_group(rg, columns=self.MODEL_COLUMNS)
            cols = {name: tbl[name].to_pylist() for name in self.MODEL_COLUMNS}
            n = len(cols["item_id"])
            order = np.arange(n)
            if self.shuffle_row_groups:
                rng = np.random.default_rng(self.seed + rg + 1)
                rng.shuffle(order)

            for idx in order:
                b_txt = cols["baseline_context"][idx] or ""
                p_txt = cols["proposal_text"][idx] or ""
                byte_ids, attn_mask = pack_pair_bytes(b_txt, p_txt, self.max_byte_len)
                struct_vec = encode_structural_channels(
                    cols["baseline_common_elements"][idx],
                    cols["removed_from_baseline"][idx],
                    cols["added_novel_elements"][idx],
                    dim=self.struct_dim,
                )
                scalars = np.array(
                    [
                        float(cols["structural_novelty_ratio"][idx] or 0.0),
                        float(cols["complexity_norm"][idx] or 0.0),
                        float(cols["hype_density"][idx] or 0.0),
                    ],
                    dtype=np.float32,
                )
                targets = np.array(
                    [
                        float(cols["score_survival_tier"][idx] or 0.0) / 100.0,
                        float(cols["score_disruption"][idx] or 0.0) / 100.0,
                        float(cols["score_crux_efficiency"][idx] or 0.0) / 100.0,
                        float(cols["score_crux_composite"][idx] or 0.0) / 100.0,
                    ],
                    dtype=np.float32,
                )
                yield {
                    "byte_ids": torch.from_numpy(byte_ids),
                    "attn_mask": torch.from_numpy(attn_mask),
                    "struct_channels": torch.from_numpy(struct_vec),
                    "scalars": torch.from_numpy(scalars),
                    "targets": torch.from_numpy(targets),
                    "outcome_bucket": torch.tensor(int(cols["outcome_bucket"][idx]), dtype=torch.long),
                    "sample_weight": torch.tensor(float(cols["sample_weight"][idx] or 1.0), dtype=torch.float32),
                }


class CruxTwinDataset(IterableDataset):
    """Streaming Parquet IterableDataset for `crux_twins_{train,val,test}.parquet` contrastive pairs."""

    MODEL_COLUMNS = [
        "twin_id",
        "shared_baseline_context",
        "winner_text",
        "loser_text",
        "winner_only_elements",
        "loser_only_elements",
        "surface_similarity",
        "winner_score_survival",
        "winner_score_disruption",
        "winner_score_efficiency",
        "winner_score_composite",
        "loser_score_survival",
        "loser_score_disruption",
        "loser_score_efficiency",
        "loser_score_composite",
        "score_gap",
        "pair_weight",
    ]

    def __init__(
        self,
        parquet_path: str | Path,
        max_byte_len: int = 768,
        struct_dim: int = DEFAULT_STRUCT_DIM,
        shuffle_row_groups: bool = False,
        seed: int = 42,
    ):
        super().__init__()
        self.parquet_path = Path(parquet_path)
        self.max_byte_len = max_byte_len
        self.struct_dim = struct_dim
        self.shuffle_row_groups = shuffle_row_groups
        self.seed = seed

        pf = pq.ParquetFile(self.parquet_path)
        self.num_row_groups = pf.num_row_groups
        self.num_rows = pf.metadata.num_rows

        for c in self.MODEL_COLUMNS:
            assert not c.startswith("_audit_") and c not in ("domain", "source"), f"Forbidden leak column: {c}"

    def __len__(self) -> int:
        return self.num_rows

    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        pf = pq.ParquetFile(self.parquet_path)
        worker = torch.utils.data.get_worker_info()
        rg_indices = list(range(pf.num_row_groups))
        if self.shuffle_row_groups:
            rng = np.random.default_rng(self.seed)
            rng.shuffle(rg_indices)
        if worker is not None:
            rg_indices = rg_indices[worker.id :: worker.num_workers]

        for rg in rg_indices:
            tbl = pf.read_row_group(rg, columns=self.MODEL_COLUMNS)
            cols = {name: tbl[name].to_pylist() for name in self.MODEL_COLUMNS}
            n = len(cols["twin_id"])
            order = np.arange(n)
            if self.shuffle_row_groups:
                rng = np.random.default_rng(self.seed + rg + 100)
                rng.shuffle(order)

            for idx in order:
                base = cols["shared_baseline_context"][idx] or ""
                w_ids, w_mask = pack_pair_bytes(base, cols["winner_text"][idx] or "", self.max_byte_len)
                l_ids, l_mask = pack_pair_bytes(base, cols["loser_text"][idx] or "", self.max_byte_len)

                w_diff = signed_hash_bag(parse_json_str_list(cols["winner_only_elements"][idx]), dim=self.struct_dim)
                l_diff = signed_hash_bag(parse_json_str_list(cols["loser_only_elements"][idx]), dim=self.struct_dim)

                w_targets = np.array(
                    [
                        float(cols["winner_score_survival"][idx]) / 100.0,
                        float(cols["winner_score_disruption"][idx]) / 100.0,
                        float(cols["winner_score_efficiency"][idx]) / 100.0,
                        float(cols["winner_score_composite"][idx]) / 100.0,
                    ],
                    dtype=np.float32,
                )
                l_targets = np.array(
                    [
                        float(cols["loser_score_survival"][idx]) / 100.0,
                        float(cols["loser_score_disruption"][idx]) / 100.0,
                        float(cols["loser_score_efficiency"][idx]) / 100.0,
                        float(cols["loser_score_composite"][idx]) / 100.0,
                    ],
                    dtype=np.float32,
                )
                yield {
                    "winner_byte_ids": torch.from_numpy(w_ids),
                    "winner_attn_mask": torch.from_numpy(w_mask),
                    "loser_byte_ids": torch.from_numpy(l_ids),
                    "loser_attn_mask": torch.from_numpy(l_mask),
                    "winner_diff_vec": torch.from_numpy(w_diff),
                    "loser_diff_vec": torch.from_numpy(l_diff),
                    "winner_targets": torch.from_numpy(w_targets),
                    "loser_targets": torch.from_numpy(l_targets),
                    "surface_similarity": torch.tensor(float(cols["surface_similarity"][idx] or 0.0), dtype=torch.float32),
                    "score_gap": torch.tensor(float(cols["score_gap"][idx] or 0.0) / 100.0, dtype=torch.float32),
                    "pair_weight": torch.tensor(float(cols["pair_weight"][idx] or 1.0), dtype=torch.float32),
                }


def build_item_dataloader(
    split: str = "train",
    final_dir: str | Path = Path("/home/antigravity/crux_data/final"),
    batch_size: int = 64,
    num_workers: int = 0,
    max_byte_len: int = 768,
    struct_dim: int = DEFAULT_STRUCT_DIM,
) -> DataLoader:
    ds = CruxItemDataset(
        Path(final_dir) / f"crux_items_{split}.parquet",
        max_byte_len=max_byte_len,
        struct_dim=struct_dim,
        shuffle_row_groups=(split == "train"),
    )
    return DataLoader(ds, batch_size=batch_size, num_workers=num_workers)


def build_twin_dataloader(
    split: str = "train",
    final_dir: str | Path = Path("/home/antigravity/crux_data/final"),
    batch_size: int = 64,
    num_workers: int = 0,
    max_byte_len: int = 768,
    struct_dim: int = DEFAULT_STRUCT_DIM,
) -> DataLoader:
    ds = CruxTwinDataset(
        Path(final_dir) / f"crux_twins_{split}.parquet",
        max_byte_len=max_byte_len,
        struct_dim=struct_dim,
        shuffle_row_groups=(split == "train"),
    )
    return DataLoader(ds, batch_size=batch_size, num_workers=num_workers)
