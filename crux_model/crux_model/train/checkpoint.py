"""
Atomic checkpoint save/load utilities for `급소 (CRUX)`.
Guarantees spot-instance crash safety via `.tmp` write followed by `os.replace`.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from crux_model.config import CruxConfig
from crux_model.train.distributed import ModelEMA, extract_model_state_dict, unwrap_model


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    cfg: CruxConfig,
    stage: int,
    stage_step: int,
    global_step: int,
    best_val_score: float,
    ema: Optional[ModelEMA] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    scaler: Optional[Any] = None,
    write_disk: bool = True,
) -> Path:
    target = Path(path)
    model_sd = extract_model_state_dict(model)
    if not write_disk:
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(target.suffix + ".tmp")

    payload: Dict[str, Any] = {
        "model": model_sd,
        "ema": ema.state_dict() if ema is not None else None,
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "stage": int(stage),
        "stage_step": int(stage_step),
        "global_step": int(global_step),
        "best_val_score": float(best_val_score),
        "config": cfg.to_dict(),
    }
    torch.save(payload, tmp_path)
    os.replace(tmp_path, target)
    return target


def find_latest_checkpoint(output_dir: str | Path) -> Optional[Path]:
    out = Path(output_dir)
    if not out.exists():
        return None
    latest = out / "ckpt_latest.pt"
    if latest.exists():
        return latest
    cands = sorted(out.glob("ckpt_step_*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    if cands:
        return cands[0]
    best = out / "ckpt_best.pt"
    return best if best.exists() else None


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    ema: Optional[ModelEMA] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    scaler: Optional[Any] = None,
    map_location: str | torch.device = "cpu",
    strict: bool = True,
) -> Dict[str, Any]:
    p = Path(path)
    ckpt = torch.load(p, map_location=map_location, weights_only=False)
    raw = unwrap_model(model)
    raw.load_state_dict(ckpt["model"], strict=strict)

    if ema is not None and ckpt.get("ema") is not None:
        ema.load_state_dict(ckpt["ema"])
    if optimizer is not None and ckpt.get("optimizer") is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler is not None and ckpt.get("scheduler") is not None:
        scheduler.load_state_dict(ckpt["scheduler"])
    if scaler is not None and ckpt.get("scaler") is not None:
        scaler.load_state_dict(ckpt["scaler"])

    return {
        "stage": int(ckpt.get("stage", 1)),
        "stage_step": int(ckpt.get("stage_step", 0)),
        "global_step": int(ckpt.get("global_step", 0)),
        "best_val_score": float(ckpt.get("best_val_score", -1e9)),
        "config": ckpt.get("config"),
    }
