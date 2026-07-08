from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import tensorflow as tf


IMAGE_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
MASK_EXTENSIONS: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".bmp")


@dataclass(frozen=True)
class ProjectPaths:
    root: Path
    dataset_dir: Path
    train_images_dir: Path
    train_masks_dir: Path
    val_images_dir: Path
    val_masks_dir: Path
    test_images_dir: Path
    test_masks_dir: Path
    outputs_dir: Path
    checkpoints_dir: Path
    saved_model_dir: Path
    predictions_dir: Path
    tflite_dir: Path

    @classmethod
    def from_root(cls, root: Path | str | None = None) -> "ProjectPaths":
        project_root = Path(root).resolve() if root is not None else Path(__file__).resolve().parents[1]
        dataset_dir = project_root / "dataset"
        outputs_dir = project_root / "outputs"
        return cls(
            root=project_root,
            dataset_dir=dataset_dir,
            train_images_dir=dataset_dir / "train" / "images",
            train_masks_dir=dataset_dir / "train" / "masks",
            val_images_dir=dataset_dir / "val" / "images",
            val_masks_dir=dataset_dir / "val" / "masks",
            test_images_dir=dataset_dir / "test" / "images",
            test_masks_dir=dataset_dir / "test" / "masks",
            outputs_dir=outputs_dir,
            checkpoints_dir=outputs_dir / "checkpoints",
            saved_model_dir=outputs_dir / "saved_model",
            predictions_dir=outputs_dir / "predictions",
            tflite_dir=outputs_dir / "tflite",
        )


@dataclass(frozen=True)
class TrainingConfig:
    image_size: tuple[int, int] = (256, 256)
    batch_size: int = 8
    epochs: int = 100
    learning_rate: float = 1e-4
    min_learning_rate: float = 1e-7
    lr_reduce_factor: float = 0.5
    lr_reduce_patience: int = 5
    early_stopping_patience: int = 15
    seed: int = 42
    num_classes: int = 1
    backbone: str = "MobileNetV2"
    monitor: str = "val_binary_iou"
    resume_from: Path | None = None


@dataclass(frozen=True)
class PredictionConfig:
    image_size: tuple[int, int] = (256, 256)
    threshold: float = 0.5
    overlay_alpha: float = 0.45


@dataclass(frozen=True)
class TFLiteExportConfig:
    saved_model_dir: Path
    output_file: Path
    quantization: Literal["none", "dynamic_range", "float16", "int8"] = "none"


def ensure_directories(paths: ProjectPaths) -> None:
    for directory in (
        paths.train_images_dir,
        paths.train_masks_dir,
        paths.val_images_dir,
        paths.val_masks_dir,
        paths.test_images_dir,
        paths.test_masks_dir,
        paths.checkpoints_dir,
        paths.saved_model_dir,
        paths.predictions_dir,
        paths.tflite_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)
