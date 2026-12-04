"""CLI entrypoint for single-GPU / multi-GPU DDP / FSDP `급소 (CRUX)` training."""

from __future__ import annotations

import argparse
from pathlib import Path

from crux_model.config import load_config
from crux_model.train.distributed import cleanup_distributed, init_distributed, set_deterministic_seed
from crux_model.train.engine import CruxTrainer


def main():
    parser = argparse.ArgumentParser(description="Train CRUX (급소) Single-Brain Planning Model")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML preset config")
    parser.add_argument("--stage", type=str, default="all", choices=["all", "1", "2", "3"])
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint path or 'auto'")
    parser.add_argument("--max-steps", type=int, default=None, help="Override steps per stage for quick runs")
    args = parser.parse_args()

    dist_state = init_distributed()
    try:
        cfg = load_config(args.config)
        set_deterministic_seed(cfg.train.seed, rank=dist_state.rank)
        trainer = CruxTrainer(cfg, dist_state=dist_state, output_dir=args.output_dir)
        trainer.fit(stage=args.stage, resume=args.resume, max_steps=args.max_steps)
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
