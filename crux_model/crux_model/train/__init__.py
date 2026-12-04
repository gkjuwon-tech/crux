"""Multi-GPU distributed training, atomic checkpointing, and CLI for `급소 (CRUX)`."""

from crux_model.train.checkpoint import find_latest_checkpoint, load_checkpoint, save_checkpoint
from crux_model.train.distributed import (
    DistState,
    ModelEMA,
    cleanup_distributed,
    init_distributed,
    is_main_process,
    set_deterministic_seed,
)
from crux_model.train.engine import CruxTrainer

__all__ = [
    "CruxTrainer",
    "DistState",
    "ModelEMA",
    "cleanup_distributed",
    "find_latest_checkpoint",
    "init_distributed",
    "is_main_process",
    "load_checkpoint",
    "save_checkpoint",
    "set_deterministic_seed",
]
