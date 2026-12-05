"""
Typed configuration schema, validation, and YAML I/O for `급소 (CRUX)`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

from crux_model.data.byte_codec import BYTE_VOCAB_SIZE, DEFAULT_STRUCT_DIM


@dataclass
class ModelConfig:
    # Input codec dimensions
    byte_vocab_size: int = BYTE_VOCAB_SIZE
    struct_dim: int = DEFAULT_STRUCT_DIM
    num_scalar_features: int = 3

    # Encoder dimensions
    d_byte: int = 256
    d_model: int = 768
    n_heads: int = 12
    n_slots: int = 32
    enc_conv_layers: int = 3
    enc_byte_layers: int = 2
    enc_slot_refine_layers: int = 2
    p_struct_drop: float = 0.35

    # Text-conditioned dynamic hyper-controller + equilibrium core
    core_layers: int = 4
    ffn_mult: float = 2.75
    hyper_rank: int = 16
    eq_steps_train: int = 5
    eq_steps_eval: int = 8
    backprop_last_k: int = 5
    dropout: float = 0.05

    # Latent World-Transition & Flow Generator
    world_hidden: int = 1024
    flow_hidden: int = 1024
    flow_layers: int = 6
    flow_cond_drop_prob: float = 0.15

    # Memory optimization
    grad_checkpointing: bool = False


@dataclass
class DataConfig:
    final_dir: str = "/home/antigravity/crux_data/final"
    max_baseline_bytes: int = 640
    max_proposal_bytes: int = 1280
    struct_dim: int = DEFAULT_STRUCT_DIM
    item_batch_size: int = 32
    twin_batch_size: int = 16
    num_workers: int = 4
    prefetch_factor: int = 2
    seed: int = 42
    mix_row_groups: int = 8
    balanced_eval: bool = True

    # Hype-vaccination augmentation
    enable_hype_aug: bool = True
    hype_num_phrases: int = 4

    # Stage-2 hard twin filtering & boosting
    twin_min_surface_sim: float = 0.0
    hard_twin_boost: float = 2.0


@dataclass
class LossConfig:
    # Core regression & uncertainty NLL
    w_reg_smooth_l1: float = 2.0
    w_reg_nll: float = 0.35
    axis_weights: tuple[float, float, float, float] = (1.0, 1.35, 1.25, 1.2)
    smooth_l1_beta: float = 0.05

    # Graveyard classification + asymmetric false-positive penalty
    w_bucket_focal: float = 1.0
    focal_gamma: float = 1.5
    bucket_class_weights: tuple[float, float, float] = (1.3, 1.0, 1.4)
    w_graveyard_fp: float = 2.5
    graveyard_fp_threshold: float = 0.55

    # Twin contrastive public execution
    w_twin_rank: float = 1.5
    w_twin_comp_rank: float = 1.0
    twin_beta: float = 4.0
    twin_margin: float = 0.50
    w_twin_delta: float = 1.0
    w_twin_diff_cos: float = 0.6

    # Structural diff prediction & JEPA/VICReg anti-collapse
    w_item_diff_cos: float = 0.5
    w_vicreg: float = 0.25
    vicreg_std_weight: float = 1.0
    vicreg_cov_weight: float = 0.25

    # Hype vaccination
    w_hype_invariance: float = 0.8
    hype_upward_penalty: float = 2.5

    # Aux byte-surprise LM + ponder + slot sparsity
    w_byte_lm: float = 0.05
    w_ponder: float = 0.02
    target_ponder_steps: float = 3.0
    w_slot_sparsity: float = 0.01

    # Conditional Rectified Flow Matching
    w_flow: float = 1.0

    # Stage 3 Latent GRPO weights
    grpo_group_size: int = 8
    grpo_flow_steps: int = 8
    grpo_kl_coef: float = 0.08
    grpo_w_survival: float = 1.0
    grpo_w_disruption: float = 1.2
    grpo_w_efficiency: float = 1.3
    grpo_w_bloat: float = 0.65
    grpo_w_uncertainty: float = 0.35
    grpo_w_diversity: float = 0.40


@dataclass
class StageConfig:
    enabled: bool = True
    steps: int = 10000
    lr: float = 3e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 500
    weight_decay: float = 0.05
    twin_loss_mult: float = 1.0
    hype_aug_prob: float = 0.5
    hype_loss_mult: float = 1.0
    graveyard_fp_mult: float = 1.0
    twin_min_surface_sim: float = 0.0
    eval_interval: int = 500
    save_interval: int = 1000
    log_interval: int = 50


@dataclass
class TrainConfig:
    output_dir: str = "/home/antigravity/crux_runs/default"
    precision: str = "bf16"  # "fp32", "bf16", "fp16"
    grad_accum_steps: int = 2
    max_grad_norm: float = 1.0
    ema_decay: float = 0.999
    use_ema: bool = True
    ema_on_cpu: bool = False
    use_fsdp: bool = False
    compile_model: bool = False
    val_max_batches: int = 64
    eval_max_batches: int = 128
    tensorboard: bool = False
    wandb_project: Optional[str] = None
    seed: int = 42

    stage1: StageConfig = field(
        default_factory=lambda: StageConfig(
            enabled=True,
            steps=40000,
            lr=3e-4,
            warmup_steps=1500,
            twin_loss_mult=1.0,
            hype_aug_prob=0.5,
            hype_loss_mult=1.0,
            graveyard_fp_mult=1.0,
            twin_min_surface_sim=0.0,
            eval_interval=1000,
            save_interval=2000,
            log_interval=50,
        )
    )
    stage2: StageConfig = field(
        default_factory=lambda: StageConfig(
            enabled=True,
            steps=15000,
            lr=1e-4,
            warmup_steps=400,
            twin_loss_mult=2.0,
            hype_aug_prob=1.0,
            hype_loss_mult=2.0,
            graveyard_fp_mult=1.6,
            twin_min_surface_sim=0.35,
            eval_interval=500,
            save_interval=1000,
            log_interval=50,
        )
    )
    stage3: StageConfig = field(
        default_factory=lambda: StageConfig(
            enabled=True,
            steps=5000,
            lr=5e-5,
            warmup_steps=200,
            twin_loss_mult=0.0,
            hype_aug_prob=0.0,
            hype_loss_mult=0.0,
            graveyard_fp_mult=1.0,
            twin_min_surface_sim=0.0,
            eval_interval=250,
            save_interval=500,
            log_interval=25,
        )
    )


@dataclass
class InferenceConfig:
    num_pivots: int = 4
    oversample_factor: int = 2
    flow_steps: int = 14
    cfg_scale: float = 2.0
    guidance_steps: int = 6
    guidance_lr: float = 0.12
    guidance_bloat_weight: float = 0.50
    guidance_unc_weight: float = 0.25
    guidance_diversity_weight: float = 0.35
    top_bottleneck_spans: int = 4
    top_bloat_spans: int = 4
    top_precedents: int = 3
    use_ema: bool = True


@dataclass
class TranslatorConfig:
    base_url: str = "http://localhost:8000/v1"
    api_key: str = "EMPTY"
    model: str = "KRAFTON/Raon-1-mini"
    reasoning_effort: Optional[str] = "none"
    temperature: float = 0.05
    max_tokens: int = 1400
    timeout_sec: float = 60.0
    language: str = "ko"


@dataclass
class CruxConfig:
    name: str = "crux_base"
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    translator: TranslatorConfig = field(default_factory=TranslatorConfig)

    def validate(self) -> None:
        m = self.model
        d = self.data
        assert m.d_model % m.n_heads == 0, (
            f"d_model ({m.d_model}) must be divisible by n_heads ({m.n_heads})"
        )
        assert m.d_byte <= m.d_model, "d_byte should not exceed d_model"
        assert m.n_slots >= 4, "n_slots must be >= 4"
        assert m.eq_steps_train >= 1 and m.eq_steps_eval >= 1
        assert 1 <= m.backprop_last_k <= max(m.eq_steps_train, m.eq_steps_eval)
        assert 0.0 <= m.p_struct_drop <= 1.0
        assert d.max_baseline_bytes >= 32 and d.max_proposal_bytes >= 32
        assert m.struct_dim == d.struct_dim, (
            f"ModelConfig.struct_dim ({m.struct_dim}) != DataConfig.struct_dim ({d.struct_dim})"
        )
        assert self.train.precision in ("fp32", "bf16", "fp16")
        assert self.train.grad_accum_steps >= 1
        for st in (self.train.stage1, self.train.stage2, self.train.stage3):
            assert st.steps >= 0 and 0.0 <= st.hype_aug_prob <= 1.0
            assert 0.0 <= st.twin_min_surface_sim <= 1.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _merge_dataclass(cls, raw: Optional[Dict[str, Any]]):
    if raw is None:
        return cls()
    kwargs: Dict[str, Any] = {}
    defaults = cls()
    for field_name, field_def in cls.__dataclass_fields__.items():
        if field_name not in raw:
            kwargs[field_name] = getattr(defaults, field_name)
            continue
        val = raw[field_name]
        default_val = getattr(defaults, field_name)
        if hasattr(default_val, "__dataclass_fields__") and isinstance(val, dict):
            kwargs[field_name] = _merge_dataclass(type(default_val), val)
        elif isinstance(default_val, tuple) and isinstance(val, list):
            kwargs[field_name] = tuple(val)
        else:
            kwargs[field_name] = val
    return cls(**kwargs)


def load_config(path: str | Path) -> CruxConfig:
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    train_raw = dict(raw.get("train") or {})
    t_defaults = TrainConfig()
    for st_name in ("stage1", "stage2", "stage3"):
        if st_name in train_raw and isinstance(train_raw[st_name], dict):
            train_raw[st_name] = _merge_dataclass(StageConfig, train_raw[st_name])
        else:
            train_raw[st_name] = getattr(t_defaults, st_name)

    train_cfg = TrainConfig(**{
        k: train_raw.get(k, getattr(t_defaults, k))
        for k in TrainConfig.__dataclass_fields__
    })

    cfg = CruxConfig(
        name=str(raw.get("name", p.stem)),
        model=_merge_dataclass(ModelConfig, raw.get("model")),
        data=_merge_dataclass(DataConfig, raw.get("data")),
        loss=_merge_dataclass(LossConfig, raw.get("loss")),
        train=train_cfg,
        inference=_merge_dataclass(InferenceConfig, raw.get("inference")),
        translator=_merge_dataclass(TranslatorConfig, raw.get("translator")),
    )
    cfg.validate()
    return cfg


def save_config(cfg: CruxConfig, path: str | Path) -> None:
    cfg.validate()
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = cfg.to_dict()

    def _convert(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: _convert(v) for k, v in obj.items()}
        if isinstance(obj, tuple):
            return [_convert(x) for x in obj]
        if isinstance(obj, list):
            return [_convert(x) for x in obj]
        return obj

    with p.open("w", encoding="utf-8") as f:
        yaml.safe_dump(_convert(data), f, sort_keys=False, allow_unicode=True)
