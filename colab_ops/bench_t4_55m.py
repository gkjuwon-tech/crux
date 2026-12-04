#!/usr/bin/env python3
"""
Live Tesla T4 Turbo Benchmark (`C1`..`C4`) keeping identical effective batch size (64 items + 32 twins)
with real JointCruxDataModule batches, compute_hype=True, AdamW, GradScaler(init_scale=2048.0), and ModelEMA.
"""

from __future__ import annotations

import copy
import gc
import json
import math
import subprocess
import sys
import time

sys.path.insert(0, "/content/crux_model")

import torch

from crux_model.config import load_config
from crux_model.data.streaming_dataset import JointCruxDataModule
from crux_model.losses.crux_losses import CruxLossEngine
from crux_model.models.crux_brain import CruxBrain
from crux_model.train.distributed import ModelEMA, get_autocast_ctx, set_deterministic_seed
from crux_model.train.engine import _move_batch

CANDIDATES = [
    {"name": "C1", "grad_ckpt": False, "ema_on_cpu": False, "item_bs": 32, "twin_bs": 16, "accum": 2},
    {"name": "C2", "grad_ckpt": False, "ema_on_cpu": False, "item_bs": 16, "twin_bs": 8,  "accum": 4},
    {"name": "C3", "grad_ckpt": True,  "ema_on_cpu": False, "item_bs": 32, "twin_bs": 16, "accum": 2},
    {"name": "C4", "grad_ckpt": True,  "ema_on_cpu": False, "item_bs": 16, "twin_bs": 8,  "accum": 4},
]

WARMUP_STEPS = 2
TIMED_STEPS = 4


def bench_candidate(spec: dict) -> dict:
    set_deterministic_seed(42)
    cfg = load_config("/content/crux_model/configs/crux_t4_55m.yaml")
    cfg.data.final_dir = "/content/crux_data/final"
    cfg.model.grad_checkpointing = spec["grad_ckpt"]
    cfg.train.ema_on_cpu = spec["ema_on_cpu"]
    cfg.data.item_batch_size = spec["item_bs"]
    cfg.data.twin_batch_size = spec["twin_bs"]
    cfg.train.grad_accum_steps = spec["accum"]
    cfg.train.precision = "fp16"

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    _init_t = torch.empty(1, device=device)
    del _init_t
    torch.backends.cudnn.benchmark = True
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    res = {**spec, "oom": False, "finite_ok": False, "overflows": 0, "sec_per_step": 1e9, "peak_vram_mb": 1e9, "samples_per_sec": 0.0}
    model = ema = loss_eng = optimizer = scaler = dm = joint_iter = None
    try:
        model = CruxBrain(cfg.model).to(device).train()
        ema_dev = "cpu" if spec["ema_on_cpu"] else None
        ema = ModelEMA(model, decay=cfg.train.ema_decay, device=ema_dev)
        loss_eng = CruxLossEngine(cfg.loss).to(device)
        optimizer = torch.optim.AdamW(
            model.parameter_groups(cfg.train.stage1.weight_decay),
            lr=cfg.train.stage1.lr,
            betas=(0.9, 0.95),
            eps=1e-8,
        )
        scaler = torch.amp.GradScaler("cuda", init_scale=2048.0, enabled=True)
        autocast_ctx = get_autocast_ctx(device, "fp16")

        dm = JointCruxDataModule(cfg.data)
        joint_iter = dm.build_joint_train_iterator(min_surface_similarity=0.0, enable_hype_aug=True)

        overflows = 0
        total_steps = WARMUP_STEPS + TIMED_STEPS
        t_timed_start = None
        for step in range(total_steps):
            if step == WARMUP_STEPS:
                torch.cuda.synchronize()
                t_timed_start = time.time()

            optimizer.zero_grad(set_to_none=True)
            fwd_bad = False
            for _ in range(spec["accum"]):
                item_b, twin_b = next(joint_iter)
                item_b = _move_batch(item_b, device)
                twin_b = _move_batch(twin_b, device)
                with autocast_ctx:
                    j_out = model(item_b, mode="joint", compute_flow=True, compute_hype=True, twin_batch=twin_b)
                    l_item = loss_eng.compute_item_loss(j_out["item"], item_b)
                    l_twin = loss_eng.compute_twin_loss(j_out["twin"], twin_b)
                    loss = (l_item["total"] + l_twin["total"]) / float(spec["accum"])
                if not torch.isfinite(loss):
                    fwd_bad = True
                    break
                scaler.scale(loss).backward()

            if fwd_bad:
                overflows += 1
                optimizer.zero_grad(set_to_none=True)
                continue

            prev_scale = scaler.get_scale()
            scaler.unscale_(optimizer)
            gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.max_grad_norm).item())
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() < prev_scale or not math.isfinite(gnorm):
                overflows += 1
            else:
                ema.update(model)

        torch.cuda.synchronize()
        elapsed = max(1e-3, time.time() - t_timed_start)
        sec_per_step = elapsed / float(TIMED_STEPS)
        eff_samples = spec["item_bs"] * spec["accum"] + spec["twin_bs"] * spec["accum"]
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
        res.update({
            "finite_ok": True,
            "overflows": int(overflows),
            "sec_per_step": round(sec_per_step, 3),
            "peak_vram_mb": round(peak_mb, 1),
            "samples_per_sec": round(eff_samples / sec_per_step, 2),
        })
    except torch.cuda.OutOfMemoryError:
        res["oom"] = True
        res["peak_vram_mb"] = round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2), 1)
    except Exception as e:
        res["error"] = repr(e)
    finally:
        del joint_iter, dm, scaler, optimizer, loss_eng, ema, model
        gc.collect()
        torch.cuda.empty_cache()
    return res


def main():
    print("GPU:", subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]).decode().strip(), flush=True)
    results = []
    for spec in CANDIDATES:
        print(f"Running benchmark {spec['name']} ...", flush=True)
        r = bench_candidate(spec)
        results.append(r)
        print(
            f"  [{r['name']}] oom={r['oom']} finite_ok={r['finite_ok']} overflows={r['overflows']} "
            f"sec_per_step={r['sec_per_step']} peak_vram_mb={r['peak_vram_mb']} samples_per_sec={r['samples_per_sec']} err={r.get('error')}",
            flush=True,
        )
    print("BENCH_RESULTS_JSON:" + json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
