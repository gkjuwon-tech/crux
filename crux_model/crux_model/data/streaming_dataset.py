"""
DDP-Safe Streaming Parquet Datasets and Synchronized Item+Twin DataModule for `급소 (CRUX)`.

Memory & Leak Safety Guarantees:
- Streams one Parquet row group at a time via `pyarrow.parquet.ParquetFile.read_row_group`.
- STRICT ZERO-LEAK ASSERTION: Never reads `_audit_*`, `domain`, or `source` during training.
  (`include_audit_domain=True` is restricted strictly to post-hoc `evaluator.py` reporting.)
- Handles DDP + multi-worker sharding even when `num_row_groups < world_size * num_workers`
  via automatic intra-row-group row striding (prevents multi-GPU deadlocks on val/test).
"""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader, IterableDataset

from crux_model.data.byte_codec import (
    DEFAULT_STRUCT_DIM,
    encode_structural_channels,
    encode_utf8_bytes,
    inject_adversarial_hype,
    parse_json_str_list,
    signed_hash_bag,
)


def _get_shard_spec() -> Tuple[int, int]:
    """Return `(global_shard_id, total_shards)` across DDP ranks and DataLoader workers."""
    rank = 0
    world_size = 1
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        rank = torch.distributed.get_rank()
        world_size = torch.distributed.get_world_size()

    worker = torch.utils.data.get_worker_info()
    worker_id = worker.id if worker is not None else 0
    num_workers = worker.num_workers if worker is not None else 1

    global_shard = rank * num_workers + worker_id
    total_shards = world_size * num_workers
    return global_shard, total_shards


class CruxStreamingItemDataset(IterableDataset):
    """Streaming Parquet `IterableDataset` for `crux_items_{train,val,test}.parquet`."""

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
        max_baseline_bytes: int = 640,
        max_proposal_bytes: int = 1280,
        struct_dim: int = DEFAULT_STRUCT_DIM,
        shuffle: bool = False,
        seed: int = 42,
        enable_hype_aug: bool = False,
        hype_num_phrases: int = 4,
        include_audit_domain: bool = False,
        repeat: bool = False,
        mix_row_groups: int = 8,
        balanced_eval: bool = False,
    ):
        super().__init__()
        self.parquet_path = Path(parquet_path)
        self.max_baseline_bytes = max_baseline_bytes
        self.max_proposal_bytes = max_proposal_bytes
        self.struct_dim = struct_dim
        self.shuffle = shuffle
        self.seed = seed
        self.enable_hype_aug = enable_hype_aug
        self.hype_num_phrases = hype_num_phrases
        self.include_audit_domain = include_audit_domain
        self.repeat = repeat
        self.mix_row_groups = max(1, int(mix_row_groups))
        self.balanced_eval = bool(balanced_eval)
        self.epoch = 0

        for col in self.MODEL_COLUMNS:
            assert not col.startswith("_audit_") and col not in ("domain", "source"), (
                f"Forbidden leak column in MODEL_COLUMNS: {col}"
            )

        self.read_columns = list(self.MODEL_COLUMNS)
        if self.include_audit_domain:
            self.read_columns.append("_audit_domain")

        pf = pq.ParquetFile(self.parquet_path)
        self.num_row_groups = pf.num_row_groups
        self.num_rows = pf.metadata.num_rows

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.num_rows

    def _build_sample(self, cols: Dict[str, list], idx: int, hype_rng: np.random.Generator) -> Dict[str, object]:
        b_txt = cols["baseline_context"][idx] or ""
        p_txt = cols["proposal_text"][idx] or ""

        b_ids, b_mask = encode_utf8_bytes(b_txt, self.max_baseline_bytes)
        p_ids, p_mask = encode_utf8_bytes(p_txt, self.max_proposal_bytes)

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

        sample: Dict[str, object] = {
            "baseline_bytes": torch.from_numpy(b_ids),
            "baseline_mask": torch.from_numpy(b_mask),
            "proposal_bytes": torch.from_numpy(p_ids),
            "proposal_mask": torch.from_numpy(p_mask),
            "struct_channels": torch.from_numpy(struct_vec),
            "scalars": torch.from_numpy(scalars),
            "targets": torch.from_numpy(targets),
            "outcome_bucket": torch.tensor(int(cols["outcome_bucket"][idx]), dtype=torch.long),
            "sample_weight": torch.tensor(float(cols["sample_weight"][idx] or 1.0), dtype=torch.float32),
        }

        if self.enable_hype_aug:
            hype_txt = inject_adversarial_hype(
                p_txt,
                rng=hype_rng,
                num_phrases=self.hype_num_phrases,
            )
            hp_ids, hp_mask = encode_utf8_bytes(hype_txt, self.max_proposal_bytes)
            sample["hype_proposal_bytes"] = torch.from_numpy(hp_ids)
            sample["hype_proposal_mask"] = torch.from_numpy(hp_mask)

        if self.include_audit_domain:
            sample["_audit_domain"] = str(cols["_audit_domain"][idx] or "unknown")

        return sample

    def _iter_once(self, epoch_idx: int) -> Iterator[Dict[str, object]]:
        pf = pq.ParquetFile(self.parquet_path)
        global_shard, total_shards = _get_shard_spec()

        all_rgs = list(range(pf.num_row_groups))
        do_mix = self.shuffle or self.balanced_eval
        if do_mix:
            mix_seed = (self.seed + epoch_idx * 997) if self.shuffle else (self.seed + 12345)
            rng_rg = np.random.default_rng(mix_seed)
            rng_rg.shuffle(all_rgs)

        if pf.num_row_groups >= total_shards:
            rg_indices = all_rgs[global_shard::total_shards]
            row_stride_shard = False
        else:
            rg_indices = all_rgs
            row_stride_shard = True

        hype_rng = np.random.default_rng(self.seed + 1337 * (global_shard + 1) + epoch_idx * 31)
        pick_rng = np.random.default_rng(
            (self.seed + 4099 * (global_shard + 1) + epoch_idx * 101) if self.shuffle else (self.seed + 24680)
        )

        # Interleave across `mix_row_groups` Parquet row groups simultaneously so source-ordered
        # Parquet chunks never starve other domains for hundreds of steps.
        # In balanced_eval mode, interleave ALL row groups so every domain is equally covered.
        chunk_size = len(rg_indices) if self.balanced_eval else (self.mix_row_groups if do_mix else 1)
        for start in range(0, len(rg_indices), chunk_size):
            rg_chunk = rg_indices[start : start + chunk_size]
            buffers: List[Tuple[Dict[str, list], np.ndarray, int]] = []
            for rg in rg_chunk:
                tbl = pf.read_row_group(rg, columns=self.read_columns)
                cols = {name: tbl[name].to_pylist() for name in self.read_columns}
                n = len(cols["item_id"])
                del tbl
                order = np.arange(n)
                if do_mix:
                    row_seed = (self.seed + epoch_idx * 1009 + rg * 17) if self.shuffle else (self.seed + 54321 + rg * 17)
                    np.random.default_rng(row_seed).shuffle(order)
                if row_stride_shard:
                    order = order[global_shard::total_shards]
                if len(order) > 0:
                    buffers.append([cols, order, 0])  # type: ignore[arg-type]

            rr_cursor = 0
            while buffers:
                if self.shuffle and len(buffers) > 1:
                    b_idx = int(pick_rng.integers(0, len(buffers)))
                else:
                    b_idx = rr_cursor % len(buffers)
                    rr_cursor += 1
                buf = buffers[b_idx]
                cols_b, order_b, pos_b = buf[0], buf[1], buf[2]
                yield self._build_sample(cols_b, int(order_b[pos_b]), hype_rng)
                pos_b += 1
                if pos_b >= len(order_b):
                    buffers.pop(b_idx)
                else:
                    buf[2] = pos_b  # type: ignore[index]

            del buffers
            gc.collect()

    def __iter__(self) -> Iterator[Dict[str, object]]:
        if not self.repeat:
            yield from self._iter_once(self.epoch)
            return

        ep = self.epoch
        while True:
            yield from self._iter_once(ep)
            ep += 1


class CruxStreamingTwinDataset(IterableDataset):
    """Streaming Parquet `IterableDataset` for `crux_twins_{train,val,test}.parquet`."""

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
        max_baseline_bytes: int = 640,
        max_proposal_bytes: int = 1280,
        struct_dim: int = DEFAULT_STRUCT_DIM,
        shuffle: bool = False,
        seed: int = 42,
        min_surface_similarity: float = 0.0,
        hard_twin_boost: float = 1.0,
        include_audit_domain: bool = False,
        repeat: bool = False,
        mix_row_groups: int = 8,
        balanced_eval: bool = False,
    ):
        super().__init__()
        self.parquet_path = Path(parquet_path)
        self.max_baseline_bytes = max_baseline_bytes
        self.max_proposal_bytes = max_proposal_bytes
        self.struct_dim = struct_dim
        self.shuffle = shuffle
        self.seed = seed
        self.min_surface_similarity = min_surface_similarity
        self.hard_twin_boost = hard_twin_boost
        self.include_audit_domain = include_audit_domain
        self.repeat = repeat
        self.mix_row_groups = max(1, int(mix_row_groups))
        self.balanced_eval = bool(balanced_eval)
        self.epoch = 0

        for col in self.MODEL_COLUMNS:
            assert not col.startswith("_audit_") and col not in ("domain", "source"), (
                f"Forbidden leak column in MODEL_COLUMNS: {col}"
            )

        self.read_columns = list(self.MODEL_COLUMNS)
        if self.include_audit_domain:
            self.read_columns.append("_audit_domain")

        pf = pq.ParquetFile(self.parquet_path)
        self.num_row_groups = pf.num_row_groups
        self.num_rows = pf.metadata.num_rows

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.num_rows

    def _build_twin_sample(self, cols: Dict[str, list], idx: int) -> Optional[Dict[str, object]]:
        surf_sim = float(cols["surface_similarity"][idx] or 0.0)
        if surf_sim < self.min_surface_similarity:
            return None

        base_txt = cols["shared_baseline_context"][idx] or ""
        w_txt = cols["winner_text"][idx] or ""
        l_txt = cols["loser_text"][idx] or ""

        b_ids, b_mask = encode_utf8_bytes(base_txt, self.max_baseline_bytes)
        w_ids, w_mask = encode_utf8_bytes(w_txt, self.max_proposal_bytes)
        l_ids, l_mask = encode_utf8_bytes(l_txt, self.max_proposal_bytes)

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

        pw = float(cols["pair_weight"][idx] or 1.0)
        if surf_sim >= 0.45 and self.hard_twin_boost > 1.0:
            pw *= self.hard_twin_boost

        sample: Dict[str, object] = {
            "baseline_bytes": torch.from_numpy(b_ids),
            "baseline_mask": torch.from_numpy(b_mask),
            "winner_bytes": torch.from_numpy(w_ids),
            "winner_mask": torch.from_numpy(w_mask),
            "loser_bytes": torch.from_numpy(l_ids),
            "loser_mask": torch.from_numpy(l_mask),
            "winner_diff_vec": torch.from_numpy(w_diff),
            "loser_diff_vec": torch.from_numpy(l_diff),
            "winner_targets": torch.from_numpy(w_targets),
            "loser_targets": torch.from_numpy(l_targets),
            "surface_similarity": torch.tensor(surf_sim, dtype=torch.float32),
            "score_gap": torch.tensor(float(cols["score_gap"][idx] or 0.0) / 100.0, dtype=torch.float32),
            "pair_weight": torch.tensor(pw, dtype=torch.float32),
        }
        if self.include_audit_domain:
            sample["_audit_domain"] = str(cols["_audit_domain"][idx] or "unknown")
        return sample

    def _iter_once(self, epoch_idx: int) -> Iterator[Dict[str, object]]:
        pf = pq.ParquetFile(self.parquet_path)
        global_shard, total_shards = _get_shard_spec()

        all_rgs = list(range(pf.num_row_groups))
        do_mix = self.shuffle or self.balanced_eval
        if do_mix:
            mix_seed = (self.seed + 503 + epoch_idx * 991) if self.shuffle else (self.seed + 23456)
            np.random.default_rng(mix_seed).shuffle(all_rgs)

        if pf.num_row_groups >= total_shards:
            rg_indices = all_rgs[global_shard::total_shards]
            row_stride_shard = False
        else:
            rg_indices = all_rgs
            row_stride_shard = True

        pick_rng = np.random.default_rng(
            (self.seed + 7919 * (global_shard + 1) + epoch_idx * 131) if self.shuffle else (self.seed + 35791)
        )
        chunk_size = len(rg_indices) if self.balanced_eval else (self.mix_row_groups if do_mix else 1)

        for start in range(0, len(rg_indices), chunk_size):
            rg_chunk = rg_indices[start : start + chunk_size]
            buffers: List[Tuple[Dict[str, list], np.ndarray, int]] = []
            for rg in rg_chunk:
                tbl = pf.read_row_group(rg, columns=self.read_columns)
                cols = {name: tbl[name].to_pylist() for name in self.read_columns}
                n = len(cols["twin_id"])
                del tbl
                order = np.arange(n)
                if do_mix:
                    row_seed = (self.seed + epoch_idx * 1201 + rg * 29) if self.shuffle else (self.seed + 65432 + rg * 29)
                    np.random.default_rng(row_seed).shuffle(order)
                if row_stride_shard:
                    order = order[global_shard::total_shards]
                if len(order) > 0:
                    buffers.append([cols, order, 0])  # type: ignore[arg-type]

            rr_cursor = 0
            while buffers:
                if self.shuffle and len(buffers) > 1:
                    b_idx = int(pick_rng.integers(0, len(buffers)))
                else:
                    b_idx = rr_cursor % len(buffers)
                    rr_cursor += 1
                buf = buffers[b_idx]
                cols_b, order_b, pos_b = buf[0], buf[1], buf[2]
                sample = self._build_twin_sample(cols_b, int(order_b[pos_b]))
                pos_b += 1
                if pos_b >= len(order_b):
                    buffers.pop(b_idx)
                else:
                    buf[2] = pos_b  # type: ignore[index]
                if sample is not None:
                    yield sample

            del buffers
            gc.collect()

    def __iter__(self) -> Iterator[Dict[str, object]]:
        if not self.repeat:
            yield from self._iter_once(self.epoch)
            return

        ep = self.epoch
        while True:
            yield from self._iter_once(ep)
            ep += 1


class JointBatchIterator:
    """Synchronously yields `(item_batch, twin_batch)` pairs for joint training."""

    def __init__(self, item_loader: DataLoader, twin_loader: DataLoader):
        self.item_loader = item_loader
        self.twin_loader = twin_loader
        self._item_iter = iter(item_loader)
        self._twin_iter = iter(twin_loader)

    def __iter__(self) -> "JointBatchIterator":
        return self

    def __next__(self) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        try:
            item_batch = next(self._item_iter)
        except StopIteration:
            self._item_iter = iter(self.item_loader)
            item_batch = next(self._item_iter)

        try:
            twin_batch = next(self._twin_iter)
        except StopIteration:
            self._twin_iter = iter(self.twin_loader)
            twin_batch = next(self._twin_iter)

        return item_batch, twin_batch


class JointCruxDataModule:
    """Builds item + twin DataLoaders with CUDA pin_memory and prefetching when available."""

    def __init__(self, data_cfg):
        self.cfg = data_cfg
        self.final_dir = Path(data_cfg.final_dir)
        self.use_cuda = torch.cuda.is_available()

    def build_item_loader(
        self,
        split: str = "train",
        batch_size: Optional[int] = None,
        enable_hype_aug: Optional[bool] = None,
        include_audit_domain: bool = False,
        repeat: Optional[bool] = None,
    ) -> DataLoader:
        is_train = split == "train"
        nw = self.cfg.num_workers if is_train else min(self.cfg.num_workers, 2)
        mix_rg = int(getattr(self.cfg, "mix_row_groups", 8))
        bal_eval = bool(getattr(self.cfg, "balanced_eval", True)) and (not is_train)
        ds = CruxStreamingItemDataset(
            parquet_path=self.final_dir / f"crux_items_{split}.parquet",
            max_baseline_bytes=self.cfg.max_baseline_bytes,
            max_proposal_bytes=self.cfg.max_proposal_bytes,
            struct_dim=self.cfg.struct_dim,
            shuffle=is_train,
            seed=self.cfg.seed,
            enable_hype_aug=self.cfg.enable_hype_aug if enable_hype_aug is None else enable_hype_aug,
            hype_num_phrases=self.cfg.hype_num_phrases,
            include_audit_domain=include_audit_domain,
            repeat=is_train if repeat is None else repeat,
            mix_row_groups=mix_rg,
            balanced_eval=bal_eval,
        )
        kwargs = {
            "batch_size": batch_size or self.cfg.item_batch_size,
            "num_workers": nw,
            "pin_memory": self.use_cuda,
            "drop_last": is_train,
        }
        if nw > 0:
            kwargs["prefetch_factor"] = self.cfg.prefetch_factor
            kwargs["persistent_workers"] = is_train
        return DataLoader(ds, **kwargs)

    def build_twin_loader(
        self,
        split: str = "train",
        batch_size: Optional[int] = None,
        min_surface_similarity: Optional[float] = None,
        hard_twin_boost: Optional[float] = None,
        include_audit_domain: bool = False,
        repeat: Optional[bool] = None,
    ) -> DataLoader:
        is_train = split == "train"
        nw = self.cfg.num_workers if is_train else min(self.cfg.num_workers, 2)
        mix_rg = int(getattr(self.cfg, "mix_row_groups", 8))
        bal_eval = bool(getattr(self.cfg, "balanced_eval", True)) and (not is_train)
        ds = CruxStreamingTwinDataset(
            parquet_path=self.final_dir / f"crux_twins_{split}.parquet",
            max_baseline_bytes=self.cfg.max_baseline_bytes,
            max_proposal_bytes=self.cfg.max_proposal_bytes,
            struct_dim=self.cfg.struct_dim,
            shuffle=is_train,
            seed=self.cfg.seed + 77,
            min_surface_similarity=(
                self.cfg.twin_min_surface_sim if min_surface_similarity is None else min_surface_similarity
            ),
            hard_twin_boost=self.cfg.hard_twin_boost if hard_twin_boost is None else hard_twin_boost,
            include_audit_domain=include_audit_domain,
            repeat=is_train if repeat is None else repeat,
            mix_row_groups=mix_rg,
            balanced_eval=bal_eval,
        )
        kwargs = {
            "batch_size": batch_size or self.cfg.twin_batch_size,
            "num_workers": nw,
            "pin_memory": self.use_cuda,
            "drop_last": is_train,
        }
        if nw > 0:
            kwargs["prefetch_factor"] = self.cfg.prefetch_factor
            kwargs["persistent_workers"] = is_train
        return DataLoader(ds, **kwargs)

    def build_joint_train_iterator(
        self,
        min_surface_similarity: float = 0.0,
        enable_hype_aug: bool = True,
    ) -> JointBatchIterator:
        item_loader = self.build_item_loader(
            split="train",
            enable_hype_aug=enable_hype_aug,
            include_audit_domain=False,
            repeat=True,
        )
        twin_loader = self.build_twin_loader(
            split="train",
            min_surface_similarity=min_surface_similarity,
            include_audit_domain=False,
            repeat=True,
        )
        return JointBatchIterator(item_loader, twin_loader)
