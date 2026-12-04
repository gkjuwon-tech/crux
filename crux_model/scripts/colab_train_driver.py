#!/usr/bin/env python3
"""
Google Colab Free Tesla T4 (16GB VRAM / FP16) Training Driver for `급소 (CRUX)`.

Features:
- Automatic GPU/VRAM/CPU/disk preflight & FP16 Turing safety checks
- Auto-detection of dataset directory across Colab local SSD, Google Drive, or VM workspace
- Spot-GPU disconnect resilience with automatic `--resume auto` from `ckpt_latest.pt`
- `--verify-only` dry-run to measure forward+backward+GradScaler peak VRAM before full launch
- Optional post-training precedent retrieval index build
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Optional

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from crux_model.config import CruxConfig, load_config  # noqa: E402
from crux_model.data.streaming_dataset import JointCruxDataModule  # noqa: E402
from crux_model.losses.crux_losses import CruxLossEngine  # noqa: E402
from crux_model.models.crux_brain import CruxBrain  # noqa: E402
from crux_model.train.distributed import DistState, get_autocast_ctx, set_deterministic_seed  # noqa: E402
from crux_model.train.engine import CruxTrainer, _move_batch  # noqa: E402


CANDIDATE_DATA_DIRS = (
    "/content/crux_data/final",
    "/content/drive/MyDrive/crux_data/final",
    "/home/antigravity/crux_data/final",
)


def resolve_data_dir(explicit: Optional[str], configured: str) -> Path:
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    if configured:
        candidates.append(Path(configured))
    for p in CANDIDATE_DATA_DIRS:
        candidates.append(Path(p))

    for cand in candidates:
        if (cand / "crux_items_train.parquet").exists():
            return cand
    searched = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"Could not locate CRUX dataset (`crux_items_train.parquet`). Searched: {searched}"
    )


def print_environment_summary(cfg: CruxConfig, device: torch.device, output_dir: Path) -> None:
    print("=" * 72, flush=True)
    print(f"CRUX Core Training Driver | preset={cfg.name} | device={device}", flush=True)
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        vram_gib = props.total_memory / (1024 ** 3)
        print(
            f"GPU: {props.name} | SM={props.major}.{props.minor} | VRAM={vram_gib:.2f} GiB | "
            f"torch={torch.__version__}",
            flush=True,
        )
    else:
        print(f"CPU mode | cores={os.cpu_count()} | torch={torch.__version__}", flush=True)

    disk_target = output_dir if output_dir.exists() else output_dir.parent
    if not disk_target.exists():
        disk_target = Path("/")
    usage = shutil.disk_usage(disk_target)
    print(
        f"Config: precision={cfg.train.precision} | grad_ckpt={cfg.model.grad_checkpointing} | "
        f"ema_on_cpu={cfg.train.ema_on_cpu} | micro=({cfg.data.item_batch_size}, {cfg.data.twin_batch_size}) "
        f"x accum={cfg.train.grad_accum_steps}",
        flush=True,
    )
    print(f"Data dir:   {cfg.data.final_dir}", flush=True)
    print(f"Output dir: {output_dir} (disk free: {usage.free / (1024 ** 3):.1f} GiB)", flush=True)
    print("=" * 72, flush=True)


def run_verify_only(cfg: CruxConfig, device: torch.device) -> dict:
    """Run one real forward + backward + GradScaler step to verify memory & numeric health."""
    model = CruxBrain(cfg.model).to(device).train()
    params = model.count_parameters()
    print(
        f"[Verify-Only] Model params total={params['total']:,} ({params['total']/1e6:.2f}M) | "
        f"trainable={params['trainable']:,}",
        flush=True,
    )
    loss_eng = CruxLossEngine(cfg.loss).to(device)
    dm = JointCruxDataModule(cfg.data)
    joint_iter = dm.build_joint_train_iterator(
        min_surface_similarity=cfg.train.stage1.twin_min_surface_sim,
        enable_hype_aug=True,
    )
    item_b, twin_b = next(joint_iter)
    item_b = _move_batch(item_b, device)
    twin_b = _move_batch(twin_b, device)

    use_fp16 = device.type == "cuda" and cfg.train.precision == "fp16"
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16) if use_fp16 else None
    optimizer = torch.optim.AdamW(model.parameter_groups(cfg.train.stage1.weight_decay), lr=cfg.train.stage1.lr)
    autocast_ctx = get_autocast_ctx(device, cfg.train.precision)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.time()
    optimizer.zero_grad(set_to_none=True)
    with autocast_ctx:
        out = model(item_b, mode="joint", compute_flow=True, compute_hype=True, twin_batch=twin_b)
        li = loss_eng.compute_item_loss(out["item"], item_b)
        lt = loss_eng.compute_twin_loss(out["twin"], twin_b)
        loss = li["total"] + lt["total"]

    if not torch.isfinite(loss):
        raise RuntimeError(f"Verify-only produced non-finite loss: {loss.item()}")

    if scaler is not None:
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.max_grad_norm).item())
        scaler.step(optimizer)
        scaler.update()
    else:
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.max_grad_norm).item())
        optimizer.step()

    dt = time.time() - t0
    peak_mb = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        if device.type == "cuda"
        else 0.0
    )
    stats = {
        "params_total": int(params["total"]),
        "loss": float(loss.item()),
        "grad_norm": float(grad_norm),
        "step_time_sec": float(dt),
        "peak_vram_mb": float(peak_mb),
    }
    print(
        f"[Verify-Only PASS] loss={stats['loss']:.4f} | gnorm={stats['grad_norm']:.2f} | "
        f"step_time={stats['step_time_sec']:.2f}s | peak_vram={stats['peak_vram_mb']:.1f} MB",
        flush=True,
    )
    del optimizer, scaler, model, loss_eng
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return stats


def run_colab_training(args: argparse.Namespace) -> dict:
    cfg = load_config(args.config)

    if args.precision:
        cfg.train.precision = args.precision

    if args.output_dir:
        cfg.train.output_dir = str(args.output_dir)

    data_dir = resolve_data_dir(args.data_dir, cfg.data.final_dir)
    cfg.data.final_dir = str(data_dir)

    device = torch.device("cuda:0" if torch.cuda.is_available() and not args.cpu else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    elif cfg.train.precision in ("fp16", "bf16"):
        # CPU smoke safety: fallback cleanly to fp32 unless explicitly left
        cfg.train.precision = "fp32"

    set_deterministic_seed(cfg.train.seed, rank=0)
    output_dir = Path(cfg.train.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print_environment_summary(cfg, device, output_dir)

    if args.verify_only:
        return run_verify_only(cfg, device)

    dist_state = DistState(rank=0, local_rank=0, world_size=1, is_distributed=False, device=device)
    trainer = CruxTrainer(cfg, dist_state=dist_state, output_dir=output_dir)
    resume_arg: Optional[str] = None if args.resume == "none" else args.resume
    report = trainer.fit(
        stage=args.stage,
        resume=resume_arg,
        max_steps=args.max_steps,
    )

    ckpt_final = output_dir / "ckpt_final.pt"
    if args.build_index and ckpt_final.exists():
        from scripts.build_retrieval_index import build_index

        idx_dir = output_dir / "retrieval_index"
        print(f"[Driver] Building retrieval index at {idx_dir} ...", flush=True)
        build_index(
            config_path=output_dir / "resolved_config.yaml",
            checkpoint_path=ckpt_final,
            output_dir=idx_dir,
            max_items=args.index_max_items,
            batch_size=max(16, cfg.data.item_batch_size),
            split="train",
        )
    return report


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CRUX Google Colab T4 Training Driver")
    p.add_argument(
        "--config",
        type=str,
        default=str(REPO_ROOT / "configs" / "crux_t4_55m.yaml"),
        help="Path to training YAML config (e.g., configs/crux_t4_55m.yaml or configs/crux_t4_130m.yaml)",
    )
    p.add_argument("--data-dir", type=str, default=None, help="Override path to CRUX Parquet final directory")
    p.add_argument("--output-dir", type=str, default=None, help="Override path to checkpoint/report output directory")
    p.add_argument("--stage", type=str, default="all", choices=["all", "1", "2", "3"], help="Curriculum stage to run")
    p.add_argument(
        "--resume",
        type=str,
        default="auto",
        help="Checkpoint resume mode: `auto` (ckpt_latest.pt if exists), `none`, or explicit .pt path",
    )
    p.add_argument("--max-steps", type=int, default=None, help="Optional per-stage step cap for quick runs")
    p.add_argument("--precision", type=str, default=None, choices=["fp16", "bf16", "fp32"], help="Override precision")
    p.add_argument("--cpu", action="store_true", help="Force CPU execution even if CUDA is visible")
    p.add_argument("--verify-only", action="store_true", help="Run 1 real batch step + peak VRAM check and exit")
    p.add_argument("--build-index", action="store_true", help="Build precedent retrieval index after training")
    p.add_argument("--index-max-items", type=int, default=20000, help="Max train items when building retrieval index")
    return p.parse_args(argv)


if __name__ == "__main__":
    run_colab_training(parse_args())
