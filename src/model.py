from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import tensorflow as tf


BackboneName = Literal["MobileNetV2"]


@dataclass(frozen=True)
class ModelConfig:
    input_shape: tuple[int, int, int] = (256, 256, 3)
    num_classes: int = 1
    backbone: BackboneName = "MobileNetV2"
    output_activation: str = "sigmoid"
    backbone_trainable: bool = True


SUPPORTED_BACKBONES: tuple[str, ...] = ("MobileNetV2",)


def validate_backbone(name: str) -> None:
    if name not in SUPPORTED_BACKBONES:
        available = ", ".join(SUPPORTED_BACKBONES)
        raise ValueError(f"Unsupported backbone '{name}'. Available backbones: {available}")


def build_deeplab_v3_plus(config: ModelConfig) -> tf.keras.Model:
    validate_backbone(config.backbone)
    raise NotImplementedError(
        "DeepLab v3+ with MobileNetV2 backbone will be implemented in the next step."
    )


def build_model(config: ModelConfig | None = None) -> tf.keras.Model:
    return build_deeplab_v3_plus(config or ModelConfig())
