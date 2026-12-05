"""
Distributed runtime utilities (Single-CPU, Single-GPU, Multi-GPU DDP, optional FSDP),
precision autocast helpers, deterministic seeding, and Exponential Moving Average (EMA).
"""

from __future__ import annotations

import copy
import os
import random
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Dict

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn


@dataclass
class DistState:
    rank: int = 0
    local_rank: int = 0
    world_size: int = 1
    is_distributed: bool = False
    device: torch.device = torch.device("cpu")


def set_deterministic_seed(seed: int, rank: int = 0) -> None:
    s = int(seed) + int(rank)
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def init_distributed() -> DistState:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if world_size > 1 and dist.is_available():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        if not dist.is_initialized():
            dist.init_process_group(backend=backend, init_method="env://")
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cpu")
        return DistState(
            rank=rank,
            local_rank=local_rank,
            world_size=world_size,
            is_distributed=True,
            device=device,
        )

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return DistState(rank=0, local_rank=0, world_size=1, is_distributed=False, device=device)


def cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def is_main_process(dist_state: Optional_DistState = None) -> bool:
    if dist_state is not None:
        return dist_state.rank == 0
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank() == 0
    return True


def barrier() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def all_reduce_mean(val: float, device: torch.device) -> float:
    if not (dist.is_available() and dist.is_initialized()):
        return float(val)
    t = torch.tensor([val], device=device, dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.AVG)
    return float(t.item())


def all_reduce_dict(metrics: Dict[str, float], device: torch.device) -> Dict[str, float]:
    if not (dist.is_available() and dist.is_initialized()):
        return dict(metrics)
    keys = sorted(metrics.keys())
    if not keys:
        return {}
    t = torch.tensor([float(metrics[k]) for k in keys], device=device, dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.AVG)
    return {k: float(v) for k, v in zip(keys, t.tolist())}


def get_autocast_ctx(device: torch.device, precision: str):
    if device.type != "cuda" or precision == "fp32":
        return nullcontext()
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    return torch.amp.autocast(device_type="cuda", dtype=dtype)


def unwrap_model(model: nn.Module) -> nn.Module:
    while hasattr(model, "module"):
        model = model.module
    return model


def extract_model_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Extract a clean unsharded state_dict for DDP, single-GPU, CPU, or FSDP models."""
    try:
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, FullStateDictConfig, StateDictType

        if isinstance(model, FSDP):
            cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
            with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, cfg):
                return model.state_dict()
    except ImportError:
        pass
    return unwrap_model(model).state_dict()


def wrap_distributed_model(
    model: nn.Module,
    dist_state: DistState,
    use_fsdp: bool = False,
) -> nn.Module:
    if not dist_state.is_distributed:
        return model

    if use_fsdp and dist_state.device.type == "cuda":
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

        return FSDP(model, device_id=dist_state.local_rank, use_orig_params=True)

    kwargs = {"find_unused_parameters": False}
    if dist_state.device.type == "cuda":
        kwargs["device_ids"] = [dist_state.local_rank]
        kwargs["output_device"] = dist_state.local_rank
    return nn.parallel.DistributedDataParallel(model, **kwargs)


class ModelEMA:
    """Exponential Moving Average tracking a clean shadow copy of `CruxBrain` (optionally offloaded to CPU)."""

    def __init__(self, model: nn.Module, decay: float = 0.999, device: str | torch.device | None = None):
        self.decay = decay
        raw = unwrap_model(model)
        self.module = copy.deepcopy(raw)
        if device is not None:
            self.module = self.module.to(device)
        self.module.eval()
        for p in self.module.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        raw = unwrap_model(model)
        d = self.decay
        ema_params = list(self.module.parameters())
        cur_params = list(raw.parameters())
        if (
            ema_params
            and ema_params[0].device == cur_params[0].device
            and ema_params[0].dtype == cur_params[0].dtype
            and hasattr(torch, "_foreach_mul_")
        ):
            torch._foreach_mul_(ema_params, d)
            torch._foreach_add_(ema_params, cur_params, alpha=1.0 - d)
        else:
            for ema_p, cur_p in zip(ema_params, cur_params):
                ema_p.data.mul_(d).add_(cur_p.data.to(ema_p.device, dtype=ema_p.dtype), alpha=1.0 - d)
        for ema_b, cur_b in zip(self.module.buffers(), raw.buffers()):
            ema_b.copy_(cur_b.to(ema_b.device, dtype=ema_b.dtype))

    def state_dict(self) -> Dict[str, torch.Tensor]:
        return self.module.state_dict()

    def load_state_dict(self, state: Dict[str, torch.Tensor]) -> None:
        self.module.load_state_dict(state, strict=True)


Optional_DistState = DistState | None
