"""
`급소 (CRUX)` — Single-Brain Non-LLM Strategic Planning Architecture.

Architecture summary:
- Zero-LLM UTF-8 Byte-Surprise & Entropy-Adaptive Slot Encoder (`DynamicByteSlotEncoder`)
- Text-Conditioned Dynamic Equilibrium Core (`DynamicEquilibriumBrain`)
- Calibrated Latent World-Transition & Planning Energy Head (`CruxEnergyWorldHead`)
- Conditional Rectified Flow-Matching + Energy/Diversity Pivot Generator (`CruxFlowGenerator`)
- Unified Differentiable Single Brain (`CruxBrain`)
"""

from crux_model.config import (
    CruxConfig,
    DataConfig,
    InferenceConfig,
    LossConfig,
    ModelConfig,
    StageConfig,
    TrainConfig,
    TranslatorConfig,
    load_config,
    save_config,
)
from crux_model.models.crux_brain import CruxBrain

__all__ = [
    "CruxBrain",
    "CruxConfig",
    "DataConfig",
    "InferenceConfig",
    "LossConfig",
    "ModelConfig",
    "StageConfig",
    "TrainConfig",
    "TranslatorConfig",
    "load_config",
    "save_config",
]
