"""
Multi-Stage Distributed Training Engine (`CruxTrainer`) for `급소 (CRUX)`.

3-Stage Curriculum:
- Stage 1 (`pretrain`): Joint Item + Twin + JEPA/VICReg + Hype-Invariance + Rectified Flow Matching
- Stage 2 (`hard_twin_hype`): Hard surface-similarity twins + aggressive online hype vaccination + tight graveyard penalty
- Stage 3 (`latent_grpo`): Freeze Stage-2 calibrated encoder/equilibrium/world oracle & reference flow;
  optimize Flow Generator via Advantage-Weighted Latent GRPO for high-leverage, low-bloat, diverse pivots.
"""

from __future__ import annotations

import copy
import json
import math
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, Optional

import torch

from crux_model.config import CruxConfig, StageConfig, save_config
from crux_model.data.streaming_dataset import JointCruxDataModule
from crux_model.eval.evaluator import CruxEvaluator, format_eval_markdown
from crux_model.losses.crux_losses import CruxLossEngine, compute_crux_grpo_loss
from crux_model.models.crux_brain import CruxBrain
from crux_model.train.checkpoint import find_latest_checkpoint, load_checkpoint, save_checkpoint
from crux_model.train.distributed import (
    DistState,
    ModelEMA,
    all_reduce_dict,
    barrier,
    get_autocast_ctx,
    is_main_process,
    unwrap_model,
    wrap_distributed_model,
)


def _cosine_warmup_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float, min_ratio: float) -> float:
    if total_steps <= 0:
        return base_lr
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    denom = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_ratio + (1.0 - min_ratio) * cosine)


def _move_batch(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    return {
        k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
        for k, v in batch.items()
    }


class CruxTrainer:
    def __init__(self, cfg: CruxConfig, dist_state: DistState, output_dir: Optional[str | Path] = None):
        self.cfg = cfg
        self.dist = dist_state
        self.device = dist_state.device
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True
            if hasattr(torch, "set_float32_matmul_precision"):
                torch.set_float32_matmul_precision("high")
        self.output_dir = Path(output_dir or cfg.train.output_dir)
        if is_main_process(self.dist):
            self.output_dir.mkdir(parents=True, exist_ok=True)
            save_config(cfg, self.output_dir / "resolved_config.yaml")

        self.raw_model = CruxBrain(cfg.model).to(self.device)
        if cfg.train.compile_model and hasattr(torch, "compile") and self.device.type == "cuda":
            self.raw_model = torch.compile(self.raw_model)

        self.model = wrap_distributed_model(
            self.raw_model,
            dist_state=self.dist,
            use_fsdp=cfg.train.use_fsdp,
        )
        self.fsdp_active = bool(cfg.train.use_fsdp and dist_state.is_distributed and self.device.type == "cuda")
        use_ema_effective = cfg.train.use_ema and not self.fsdp_active
        if cfg.train.use_ema and self.fsdp_active and is_main_process(self.dist):
            print("[CruxTrainer] Note: ModelEMA disabled under FSDP sharded weights.", flush=True)
        ema_device = "cpu" if cfg.train.ema_on_cpu else None
        self.ema = ModelEMA(self.raw_model, decay=cfg.train.ema_decay, device=ema_device) if use_ema_effective else None
        self.loss_engine = CruxLossEngine(cfg.loss).to(self.device)
        self.dm = JointCruxDataModule(cfg.data)
        self.evaluator = CruxEvaluator(cfg, self.device)

        self.global_step = 0
        self.best_val_score = -1e9
        self.metrics_path = self.output_dir / "metrics.jsonl"
        self.tb_writer = self._init_tb()

        if is_main_process(self.dist):
            counts = unwrap_model(self.raw_model).count_parameters()
            print(
                f"[CruxTrainer] Model `{cfg.name}` ready on {self.device} "
                f"(world_size={self.dist.world_size}, params={counts['total']:,}, "
                f"precision={cfg.train.precision}, compile={cfg.train.compile_model})",
                flush=True,
            )

    def _init_tb(self):
        if not (self.cfg.train.tensorboard and is_main_process(self.dist)):
            return None
        try:
            from torch.utils.tensorboard import SummaryWriter

            return SummaryWriter(log_dir=str(self.output_dir / "tb"))
        except Exception:
            return None

    def _log_metrics(self, payload: Dict[str, Any]) -> None:
        if not is_main_process(self.dist):
            return
        with self.metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
        if self.tb_writer is not None:
            step = int(payload.get("global_step", self.global_step))
            stage = payload.get("stage", 1)
            for k, v in payload.items():
                if isinstance(v, (int, float)) and k not in ("stage", "global_step", "stage_step"):
                    self.tb_writer.add_scalar(f"stage{stage}/{k}", float(v), step)

    def _run_validation(self, stage_idx: int, stage_step: int) -> float:
        barrier()
        val_score = self.best_val_score
        if is_main_process(self.dist):
            ema_orig_device = None
            if self.ema is not None:
                ema_orig_device = next(self.ema.module.parameters()).device
                if ema_orig_device != self.device:
                    self.ema.module.to(self.device)
                eval_model = self.ema.module
            else:
                eval_model = unwrap_model(self.raw_model)
            try:
                report = self.evaluator.evaluate(
                    eval_model,
                    split="val",
                    max_batches=self.cfg.train.val_max_batches,
                    run_planner_lift=True,
                )
            finally:
                if self.ema is not None and ema_orig_device is not None and ema_orig_device != self.device:
                    self.ema.module.to(ema_orig_device)
                    if self.device.type == "cuda":
                        torch.cuda.empty_cache()
            val_score = float(report["selection_score"])
            print(
                f"[Eval Stage {stage_idx} step {stage_step}] score={val_score:.4f} | "
                f"comp_MAE={report['axes']['composite']['mae_100']:.2f} | "
                f"twin_acc={report['twins']['energy_rank_acc']:.2%} "
                f"(hard={report['twins']['hard_twin_rank_acc_ge045']:.2%}, "
                f"e_gap={report['twins'].get('median_abs_energy_gap', 0.0):.4f}, "
                f"ties={report['twins'].get('exact_ties', 0)}) | "
                f"grave_AUC={report['graveyard']['roc_auc']:.4f} | "
                f"hype_abs={report['hype_immunity']['mean_abs_composite_drift_100']:.2f}",
                flush=True,
            )
            self._log_metrics({
                "type": "val",
                "stage": stage_idx,
                "stage_step": stage_step,
                "global_step": self.global_step,
                "selection_score": val_score,
                "report": report,
            })
            (self.output_dir / f"val_stage{stage_idx}_latest.md").write_text(
                format_eval_markdown(report), encoding="utf-8"
            )
            if val_score > self.best_val_score:
                self.best_val_score = val_score
                save_checkpoint(
                    self.output_dir / "ckpt_best.pt",
                    model=self.raw_model,
                    cfg=self.cfg,
                    stage=stage_idx,
                    stage_step=stage_step,
                    global_step=self.global_step,
                    best_val_score=self.best_val_score,
                    ema=self.ema,
                )
        barrier()
        return val_score

    def _run_supervised_stage(
        self,
        stage_idx: int,
        stage_cfg: StageConfig,
        start_step: int = 0,
        max_steps_override: Optional[int] = None,
        resume_ckpt_path: Optional[str] = None,
    ) -> None:
        total_steps = max_steps_override if max_steps_override is not None else stage_cfg.steps
        if not stage_cfg.enabled or total_steps <= 0 or start_step >= total_steps:
            return

        raw = unwrap_model(self.raw_model)
        for p in raw.parameters():
            p.requires_grad_(True)
        self.model.train()

        use_fused = self.device.type == "cuda"
        try:
            optimizer = torch.optim.AdamW(
                raw.parameter_groups(stage_cfg.weight_decay),
                lr=stage_cfg.lr,
                betas=(0.9, 0.95),
                eps=1e-8,
                fused=use_fused,
            )
        except Exception:
            optimizer = torch.optim.AdamW(
                raw.parameter_groups(stage_cfg.weight_decay),
                lr=stage_cfg.lr,
                betas=(0.9, 0.95),
                eps=1e-8,
            )
        use_fp16 = self.device.type == "cuda" and self.cfg.train.precision == "fp16"
        scaler = torch.amp.GradScaler("cuda", init_scale=2048.0, enabled=use_fp16) if use_fp16 else None

        if resume_ckpt_path is not None and start_step > 0:
            r_ckpt = torch.load(Path(resume_ckpt_path), map_location=self.device, weights_only=False)
            if r_ckpt.get("optimizer") is not None:
                try:
                    optimizer.load_state_dict(r_ckpt["optimizer"])
                except Exception as exc:
                    if is_main_process(self.dist):
                        print(f"[CruxTrainer] Optimizer state skipped on resume ({exc}); starting fresh AdamW.", flush=True)
            if scaler is not None and r_ckpt.get("scaler") is not None:
                scaler.load_state_dict(r_ckpt["scaler"])
            del r_ckpt

        joint_iter = self.dm.build_joint_train_iterator(
            min_surface_similarity=stage_cfg.twin_min_surface_sim,
            enable_hype_aug=True,
        )
        grad_accum = max(1, self.cfg.train.grad_accum_steps)
        autocast_ctx = get_autocast_ctx(self.device, self.cfg.train.precision)

        if is_main_process(self.dist):
            label = "Joint Pretrain" if stage_idx == 1 else "Hard-Twin + Hype Vaccination"
            print(f"=== Stage {stage_idx} ({label}) steps {start_step} -> {total_steps} ===", flush=True)

        t_start = time.time()
        consecutive_nonfinite = 0

        def _organ_grad_norm(mod: torch.nn.Module) -> float:
            sq = 0.0
            for p in mod.parameters():
                if p.grad is not None:
                    g = p.grad.detach().float()
                    sq += float(g.pow(2).sum().item())
            return math.sqrt(sq)

        for step in range(start_step, total_steps):
            lr_cur = _cosine_warmup_lr(
                step,
                total_steps=total_steps,
                warmup_steps=stage_cfg.warmup_steps,
                base_lr=stage_cfg.lr,
                min_ratio=stage_cfg.min_lr_ratio,
            )
            for pg in optimizer.param_groups:
                pg["lr"] = lr_cur

            optimizer.zero_grad(set_to_none=True)
            # Identical hype toggle across all DDP ranks for branch consistency
            do_hype = (step % 10) < round(stage_cfg.hype_aug_prob * 10)
            step_done = step + 1
            should_log = (step_done % max(1, stage_cfg.log_interval) == 0) or (step_done == total_steps)
            micro_tensors: Dict[str, torch.Tensor] = {}
            forward_nonfinite = False

            for micro in range(grad_accum):
                item_b, twin_b = next(joint_iter)
                item_b = _move_batch(item_b, self.device)
                twin_b = _move_batch(twin_b, self.device)

                sync_ctx = (
                    self.model.no_sync()
                    if (micro < grad_accum - 1 and hasattr(self.model, "no_sync"))
                    else nullcontext()
                )
                with sync_ctx:
                    with autocast_ctx:
                        joint_out = self.model(
                            item_b,
                            mode="joint",
                            compute_flow=True,
                            compute_hype=do_hype,
                            twin_batch=twin_b,
                        )
                        l_item = self.loss_engine.compute_item_loss(
                            joint_out["item"],
                            item_b,
                            hype_mult=stage_cfg.hype_loss_mult,
                            fp_mult=stage_cfg.graveyard_fp_mult,
                        )
                        l_twin = self.loss_engine.compute_twin_loss(
                            joint_out["twin"],
                            twin_b,
                            twin_mult=stage_cfg.twin_loss_mult,
                        )
                        loss = (l_item["total"] + l_twin["total"]) / float(grad_accum)

                    # Only check finiteness on CPU in FP16 or on log steps (avoids per-step CUDA sync stall in BF16)
                    if scaler is not None or should_log:
                        if not torch.isfinite(loss):
                            if scaler is not None:
                                forward_nonfinite = True
                                break
                            raise RuntimeError(f"Non-finite loss encountered at stage={stage_idx} step={step}: {loss.item()}")

                    if scaler is not None:
                        scaler.scale(loss).backward()
                    else:
                        loss.backward()

                if should_log:
                    combined_t = {
                        "loss": (l_item["total"].detach() + l_twin["total"].detach()),
                        "item_loss": l_item["total"].detach(),
                        "twin_loss": l_twin["total"].detach(),
                        "reg": l_item["reg"],
                        "bucket": l_item["bucket"],
                        "graveyard_fp": l_item["graveyard_fp"],
                        "flow": l_item["flow"],
                        "hype": l_item["hype"],
                        "twin_acc": l_twin["twin_acc"],
                        "twin_comp_acc": l_twin["twin_comp_acc"],
                        "energy_gap_med": l_twin["energy_gap_med"],
                        "exact_ties": l_twin["exact_ties"],
                        "ponder": l_item["ponder"],
                    }
                    for k, v in combined_t.items():
                        val = v.float() / float(grad_accum)
                        micro_tensors[k] = val if k not in micro_tensors else (micro_tensors[k] + val)

            step_skipped = False
            grad_norm = 0.0
            organ_gnorms: Dict[str, float] = {}
            if forward_nonfinite:
                step_skipped = True
                optimizer.zero_grad(set_to_none=True)
                consecutive_nonfinite += 1
                if is_main_process(self.dist):
                    print(
                        f"[S{stage_idx} {step_done:5d}/{total_steps}] Skipping FP16 step (non-finite forward loss, "
                        f"{consecutive_nonfinite}/10)",
                        flush=True,
                    )
                if consecutive_nonfinite >= 10:
                    raise RuntimeError(
                        f"Non-finite FP16 loss persisted for {consecutive_nonfinite} consecutive steps "
                        f"at stage={stage_idx} step={step}"
                    )
            else:
                def _clip_organs(max_norm: float) -> Tuple[float, Dict[str, float]]:
                    enc_g = float(torch.nn.utils.clip_grad_norm_(raw.encoder.parameters(), max_norm).item())
                    core_g = float(torch.nn.utils.clip_grad_norm_(raw.core.parameters(), max_norm).item())
                    world_g = float(torch.nn.utils.clip_grad_norm_(raw.world.parameters(), max_norm).item())
                    flow_g = float(torch.nn.utils.clip_grad_norm_(raw.flow_gen.parameters(), max_norm).item())
                    tot = math.sqrt(enc_g * enc_g + core_g * core_g + world_g * world_g + flow_g * flow_g)
                    return tot, {
                        "enc_gn": enc_g,
                        "core_gn": core_g,
                        "world_gn": world_g,
                        "flow_gn": flow_g,
                    }

                if scaler is not None:
                    prev_scale = scaler.get_scale()
                    scaler.unscale_(optimizer)
                    grad_norm, organ_gnorms = _clip_organs(self.cfg.train.max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() < prev_scale or not math.isfinite(grad_norm):
                        step_skipped = True
                        consecutive_nonfinite += 1
                        if is_main_process(self.dist):
                            print(
                                f"[S{stage_idx} {step_done:5d}/{total_steps}] FP16 GradScaler overflow "
                                f"(scale {prev_scale:.0f}->{scaler.get_scale():.0f}, gnorm={grad_norm}, "
                                f"{consecutive_nonfinite}/10)",
                                flush=True,
                            )
                        if consecutive_nonfinite >= 10:
                            raise RuntimeError(
                                f"Non-finite FP16 gradients persisted for {consecutive_nonfinite} consecutive steps "
                                f"at stage={stage_idx} step={step}"
                            )
                    else:
                        consecutive_nonfinite = 0
                else:
                    if should_log:
                        grad_norm, organ_gnorms = _clip_organs(self.cfg.train.max_grad_norm)
                    else:
                        # Zero-sync per-organ clipping on non-log steps
                        torch.nn.utils.clip_grad_norm_(raw.encoder.parameters(), self.cfg.train.max_grad_norm)
                        torch.nn.utils.clip_grad_norm_(raw.core.parameters(), self.cfg.train.max_grad_norm)
                        torch.nn.utils.clip_grad_norm_(raw.world.parameters(), self.cfg.train.max_grad_norm)
                        torch.nn.utils.clip_grad_norm_(raw.flow_gen.parameters(), self.cfg.train.max_grad_norm)
                    optimizer.step()
                    consecutive_nonfinite = 0

                if not step_skipped and self.ema is not None:
                    self.ema.update(self.raw_model)

                if not step_skipped:
                    self.global_step += 1

            if not forward_nonfinite and should_log:
                micro_logs = {k: float(v.item()) for k, v in micro_tensors.items()}
                reduced = all_reduce_dict(micro_logs, self.device)
                elapsed = max(1e-3, time.time() - t_start)
                if is_main_process(self.dist):
                    print(
                        f"[S{stage_idx} {step_done:5d}/{total_steps}] g={self.global_step} "
                        f"loss={reduced['loss']:.4f} (reg={reduced['reg']:.3f} twin={reduced['twin_loss']:.3f} "
                        f"acc={reduced['twin_acc']:.1%} comp_acc={reduced['twin_comp_acc']:.1%} "
                        f"e_gap={reduced['energy_gap_med']:.4f} ties={int(round(reduced['exact_ties']))} "
                        f"flow={reduced['flow']:.3f} pnd={reduced['ponder']:.2f}) "
                        f"gn={grad_norm:.2f}[E={organ_gnorms.get('enc_gn', 0):.2f}/C={organ_gnorms.get('core_gn', 0):.2f}/"
                        f"W={organ_gnorms.get('world_gn', 0):.2f}/F={organ_gnorms.get('flow_gn', 0):.2f}] "
                        f"lr={lr_cur:.2e} dt={elapsed:.1f}s",
                        flush=True,
                    )
                    self._log_metrics({
                        "type": "train",
                        "stage": stage_idx,
                        "stage_step": step_done,
                        "global_step": self.global_step,
                        "lr": lr_cur,
                        "grad_norm": grad_norm,
                        **organ_gnorms,
                        **reduced,
                    })

            if stage_cfg.eval_interval > 0 and (step_done % stage_cfg.eval_interval == 0 or step_done == total_steps):
                self._run_validation(stage_idx, step_done)

            if stage_cfg.save_interval > 0 and (step_done % stage_cfg.save_interval == 0 or step_done == total_steps):
                barrier()
                is_rank0 = is_main_process(self.dist)
                if is_rank0 or self.fsdp_active:
                    opt_sd = None if self.fsdp_active else optimizer
                    scl_sd = None if self.fsdp_active else scaler
                    m_save = self.model if self.fsdp_active else self.raw_model
                    save_checkpoint(
                        self.output_dir / "ckpt_latest.pt",
                        model=m_save,
                        cfg=self.cfg,
                        stage=stage_idx,
                        stage_step=step_done,
                        global_step=self.global_step,
                        best_val_score=self.best_val_score,
                        ema=self.ema,
                        optimizer=opt_sd,
                        scaler=scl_sd,
                        write_disk=is_rank0,
                    )
                    save_checkpoint(
                        self.output_dir / f"ckpt_stage{stage_idx}_latest.pt",
                        model=m_save,
                        cfg=self.cfg,
                        stage=stage_idx,
                        stage_step=step_done,
                        global_step=self.global_step,
                        best_val_score=self.best_val_score,
                        ema=self.ema,
                        write_disk=is_rank0,
                    )
                barrier()

    def _run_stage3_grpo(
        self,
        stage_cfg: StageConfig,
        start_step: int = 0,
        max_steps_override: Optional[int] = None,
        resume_ckpt_path: Optional[str] = None,
    ) -> None:
        total_steps = max_steps_override if max_steps_override is not None else stage_cfg.steps
        if not stage_cfg.enabled or total_steps <= 0 or start_step >= total_steps:
            return

        raw = unwrap_model(self.raw_model)

        # Freeze encoder + equilibrium core + world oracle; train ONLY flow_gen!
        for sub in (raw.encoder, raw.core, raw.world):
            sub.eval()
            for p in sub.parameters():
                p.requires_grad_(False)

        raw.flow_gen.train()
        for p in raw.flow_gen.parameters():
            p.requires_grad_(True)

        # Calibrated Stage-2 world reward oracle (prefer EMA if available) & frozen KL anchor flow
        copied_reward_world = False
        if self.ema is not None:
            ema_device = next(self.ema.module.parameters()).device
            if ema_device != self.device:
                reward_world = copy.deepcopy(self.ema.module.world).to(self.device)
                copied_reward_world = True
            else:
                reward_world = self.ema.module.world
        else:
            reward_world = raw.world
        reward_world.eval()
        for p in reward_world.parameters():
            p.requires_grad_(False)

        ref_flow = copy.deepcopy(raw.flow_gen).to(self.device).eval()
        for p in ref_flow.parameters():
            p.requires_grad_(False)

        optimizer = torch.optim.AdamW(
            raw.flow_gen.parameters(),
            lr=stage_cfg.lr,
            weight_decay=stage_cfg.weight_decay,
            betas=(0.9, 0.95),
        )
        use_fp16 = self.device.type == "cuda" and self.cfg.train.precision == "fp16"
        scaler = torch.amp.GradScaler("cuda", init_scale=2048.0, enabled=use_fp16) if use_fp16 else None

        if resume_ckpt_path is not None and start_step > 0:
            r_ckpt = torch.load(Path(resume_ckpt_path), map_location=self.device, weights_only=False)
            if r_ckpt.get("optimizer") is not None:
                optimizer.load_state_dict(r_ckpt["optimizer"])
            if scaler is not None and r_ckpt.get("scaler") is not None:
                scaler.load_state_dict(r_ckpt["scaler"])
            del r_ckpt

        item_loader = self.dm.build_item_loader(
            split="train",
            batch_size=max(2, self.cfg.data.item_batch_size // 2),
            enable_hype_aug=False,
            include_audit_domain=False,
            repeat=True,
        )
        item_iter = iter(item_loader)
        autocast_ctx = get_autocast_ctx(self.device, self.cfg.train.precision)

        if is_main_process(self.dist):
            print(f"=== Stage 3 (Latent-Space GRPO Pivot Sharpening) steps {start_step} -> {total_steps} ===", flush=True)

        t_start = time.time()
        consecutive_nonfinite = 0

        for step in range(start_step, total_steps):
            lr_cur = _cosine_warmup_lr(
                step,
                total_steps=total_steps,
                warmup_steps=stage_cfg.warmup_steps,
                base_lr=stage_cfg.lr,
                min_ratio=stage_cfg.min_lr_ratio,
            )
            for pg in optimizer.param_groups:
                pg["lr"] = lr_cur

            batch = _move_batch(next(item_iter), self.device)
            with torch.no_grad():
                with autocast_ctx:
                    board_out = raw.encode_board_only(batch["baseline_bytes"], batch["baseline_mask"])
                    z_board = board_out["z_board"].float()

            optimizer.zero_grad(set_to_none=True)
            with autocast_ctx:
                grpo_out = compute_crux_grpo_loss(
                    policy_flow=raw.flow_gen,
                    ref_flow=ref_flow,
                    reward_world=reward_world,
                    z_board=z_board,
                    loss_cfg=self.cfg.loss,
                )
            loss = grpo_out["total"]
            forward_nonfinite = False
            if not torch.isfinite(loss):
                if scaler is not None:
                    forward_nonfinite = True
                else:
                    raise RuntimeError(f"Non-finite GRPO loss at step={step}: {loss.item()}")

            step_skipped = False
            grad_norm = 0.0
            if forward_nonfinite:
                step_skipped = True
                optimizer.zero_grad(set_to_none=True)
                consecutive_nonfinite += 1
                if is_main_process(self.dist):
                    print(
                        f"[S3-GRPO {step + 1:4d}/{total_steps}] Skipping FP16 step (non-finite GRPO loss, "
                        f"{consecutive_nonfinite}/10)",
                        flush=True,
                    )
                if consecutive_nonfinite >= 10:
                    raise RuntimeError(
                        f"Non-finite FP16 GRPO loss persisted for {consecutive_nonfinite} consecutive steps at step={step}"
                    )
            else:
                if scaler is not None:
                    scaler.scale(loss).backward()
                    if self.dist.is_distributed:
                        for p in raw.flow_gen.parameters():
                            if p.grad is not None:
                                torch.distributed.all_reduce(p.grad, op=torch.distributed.ReduceOp.AVG)
                    prev_scale = scaler.get_scale()
                    scaler.unscale_(optimizer)
                    grad_norm = float(torch.nn.utils.clip_grad_norm_(raw.flow_gen.parameters(), self.cfg.train.max_grad_norm).item())
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() < prev_scale or not math.isfinite(grad_norm):
                        step_skipped = True
                        consecutive_nonfinite += 1
                        if is_main_process(self.dist):
                            print(
                                f"[S3-GRPO {step + 1:4d}/{total_steps}] FP16 GradScaler overflow "
                                f"(scale {prev_scale:.0f}->{scaler.get_scale():.0f}, gnorm={grad_norm}, "
                                f"{consecutive_nonfinite}/10)",
                                flush=True,
                            )
                        if consecutive_nonfinite >= 10:
                            raise RuntimeError(
                                f"Non-finite FP16 GRPO gradients persisted for {consecutive_nonfinite} consecutive steps at step={step}"
                            )
                    else:
                        consecutive_nonfinite = 0
                else:
                    loss.backward()
                    if self.dist.is_distributed:
                        for p in raw.flow_gen.parameters():
                            if p.grad is not None:
                                torch.distributed.all_reduce(p.grad, op=torch.distributed.ReduceOp.AVG)
                    grad_norm = float(torch.nn.utils.clip_grad_norm_(raw.flow_gen.parameters(), self.cfg.train.max_grad_norm).item())
                    optimizer.step()
                    consecutive_nonfinite = 0

                if not step_skipped and self.ema is not None:
                    self.ema.update(self.raw_model)

                if not step_skipped:
                    self.global_step += 1

            step_done = step + 1

            if not forward_nonfinite and (step_done % max(1, stage_cfg.log_interval) == 0 or step_done == total_steps):
                logs = {
                    "grpo_loss": float(grpo_out["total"].item()),
                    "mean_reward": float(grpo_out["mean_reward"].item()),
                    "kl": float(grpo_out["grpo_kl_loss"].item()),
                    "div": float(grpo_out["mean_diversity"].item()),
                }
                reduced = all_reduce_dict(logs, self.device)
                if is_main_process(self.dist):
                    print(
                        f"[S3-GRPO {step_done:4d}/{total_steps}] g={self.global_step} "
                        f"loss={reduced['grpo_loss']:.4f} R={reduced['mean_reward']:.3f} "
                        f"kl={reduced['kl']:.4f} div={reduced['div']:.3f} dt={time.time()-t_start:.1f}s",
                        flush=True,
                    )
                    self._log_metrics({
                        "type": "train_grpo",
                        "stage": 3,
                        "stage_step": step_done,
                        "global_step": self.global_step,
                        "lr": lr_cur,
                        "grad_norm": grad_norm,
                        **reduced,
                    })

            if stage_cfg.eval_interval > 0 and (step_done % stage_cfg.eval_interval == 0 or step_done == total_steps):
                self._run_validation(3, step_done)

            if stage_cfg.save_interval > 0 and (step_done % stage_cfg.save_interval == 0 or step_done == total_steps):
                barrier()
                if is_main_process(self.dist):
                    save_checkpoint(
                        self.output_dir / "ckpt_latest.pt",
                        model=self.raw_model,
                        cfg=self.cfg,
                        stage=3,
                        stage_step=step_done,
                        global_step=self.global_step,
                        best_val_score=self.best_val_score,
                        ema=self.ema,
                        optimizer=optimizer,
                        scaler=scaler,
                    )
                    save_checkpoint(
                        self.output_dir / "ckpt_stage3_latest.pt",
                        model=self.raw_model,
                        cfg=self.cfg,
                        stage=3,
                        stage_step=step_done,
                        global_step=self.global_step,
                        best_val_score=self.best_val_score,
                        ema=self.ema,
                    )
                barrier()

        del ref_flow
        if copied_reward_world:
            del reward_world
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        # Restore grad flags cleanly
        for p in raw.parameters():
            p.requires_grad_(True)

    def fit(
        self,
        stage: str = "all",
        resume: Optional[str] = None,
        max_steps: Optional[int] = None,
    ) -> Dict[str, Any]:
        resume_meta: Optional[Dict[str, Any]] = None
        if resume == "auto":
            found = find_latest_checkpoint(self.output_dir)
            if found is not None:
                resume = str(found)
            else:
                resume = None

        if resume:
            resume_meta = load_checkpoint(
                resume,
                model=self.raw_model,
                ema=self.ema,
                map_location=self.device,
            )
            self.global_step = int(resume_meta["global_step"])
            self.best_val_score = float(resume_meta["best_val_score"])
            if is_main_process(self.dist):
                print(
                    f"[CruxTrainer] Resumed from {resume} "
                    f"(stage={resume_meta['stage']}, step={resume_meta['stage_step']}, global={self.global_step})",
                    flush=True,
                )

        run_stages = [1, 2, 3] if stage == "all" else [int(stage)]
        r_stage = int(resume_meta["stage"]) if resume_meta else 1
        r_step = int(resume_meta["stage_step"]) if resume_meta else 0

        for s in run_stages:
            if resume_meta and s < r_stage:
                continue
            same_stage = bool(resume_meta and s == r_stage)
            start_s = r_step if same_stage else 0
            r_path = resume if same_stage else None
            if s == 1:
                self._run_supervised_stage(
                    1,
                    self.cfg.train.stage1,
                    start_step=start_s,
                    max_steps_override=max_steps,
                    resume_ckpt_path=r_path,
                )
            elif s == 2:
                self._run_supervised_stage(
                    2,
                    self.cfg.train.stage2,
                    start_step=start_s,
                    max_steps_override=max_steps,
                    resume_ckpt_path=r_path,
                )
            elif s == 3:
                self._run_stage3_grpo(
                    self.cfg.train.stage3,
                    start_step=start_s,
                    max_steps_override=max_steps,
                    resume_ckpt_path=r_path,
                )
            else:
                raise ValueError(f"Unsupported stage index: {s}")

        final_report: Dict[str, Any] = {}
        barrier()
        if is_main_process(self.dist):
            final_ckpt = self.output_dir / "ckpt_final.pt"
            save_checkpoint(
                final_ckpt,
                model=self.raw_model,
                cfg=self.cfg,
                stage=run_stages[-1],
                stage_step=0,
                global_step=self.global_step,
                best_val_score=self.best_val_score,
                ema=self.ema,
            )
            ema_orig_device = None
            if self.ema is not None:
                ema_orig_device = next(self.ema.module.parameters()).device
                if ema_orig_device != self.device:
                    self.ema.module.to(self.device)
                eval_model = self.ema.module
            else:
                eval_model = unwrap_model(self.raw_model)
            try:
                final_report = self.evaluator.evaluate(
                    eval_model,
                    split="test",
                    max_batches=self.cfg.train.eval_max_batches,
                    run_planner_lift=True,
                )
            finally:
                if self.ema is not None and ema_orig_device is not None and ema_orig_device != self.device:
                    self.ema.module.to(ema_orig_device)
                    if self.device.type == "cuda":
                        torch.cuda.empty_cache()
            (self.output_dir / "test_report.json").write_text(
                json.dumps(final_report, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            (self.output_dir / "test_report.md").write_text(
                format_eval_markdown(final_report), encoding="utf-8"
            )
        if self.tb_writer is not None:
            self.tb_writer.close()
        barrier()
        return final_report
