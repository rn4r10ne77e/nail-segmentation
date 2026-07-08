from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import tensorflow as tf

from dataset import list_image_mask_pairs
from utils import ProjectPaths, TrainingConfig, ensure_directories, set_global_seed


def _monitor_mode(monitor: str) -> str:
    return "min" if "loss" in monitor.lower() else "max"


def create_callbacks(
    paths: ProjectPaths,
    config: TrainingConfig,
) -> list[tf.keras.callbacks.Callback]:
    mode = _monitor_mode(config.monitor)
    return [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(paths.checkpoints_dir / "last.keras"),
            save_best_only=False,
            save_weights_only=False,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(paths.checkpoints_dir / "best.keras"),
            monitor=config.monitor,
            mode=mode,
            save_best_only=True,
            save_weights_only=False,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor=config.monitor,
            mode=mode,
            patience=config.early_stopping_patience,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.TensorBoard(
            log_dir=str(paths.outputs_dir / "tensorboard"),
            update_freq="epoch",
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor=config.monitor,
            mode=mode,
            factor=config.lr_reduce_factor,
            patience=config.lr_reduce_patience,
            min_lr=config.min_learning_rate,
        ),
    ]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    default_paths = ProjectPaths.from_root()
    parser = argparse.ArgumentParser(description="Train DeepLab v3+ nail segmentation model.")
    parser.add_argument("--project-root", type=Path, default=default_paths.root)
    parser.add_argument("--image-size", type=int, nargs=2, default=(256, 256))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--backbone", type=str, default="MobileNetV2")
    parser.add_argument("--monitor", type=str, default="val_binary_iou")
    parser.add_argument("--resume", type=Path, default=None, help="Checkpoint path for resume training.")
    return parser.parse_args(argv)


def build_training_config(args: argparse.Namespace) -> TrainingConfig:
    return TrainingConfig(
        image_size=tuple(args.image_size),
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        backbone=args.backbone,
        monitor=args.monitor,
        resume_from=args.resume,
    )


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    paths = ProjectPaths.from_root(args.project_root)
    config = build_training_config(args)

    ensure_directories(paths)
    set_global_seed(config.seed)

    train_pairs = list_image_mask_pairs(paths.train_images_dir, paths.train_masks_dir)
    val_pairs = list_image_mask_pairs(paths.val_images_dir, paths.val_masks_dir)
    callbacks = create_callbacks(paths, config)

    print(f"Train pairs: {len(train_pairs)}")
    print(f"Validation pairs: {len(val_pairs)}")
    print(f"Callbacks configured: {len(callbacks)}")
    raise NotImplementedError(
        "Model creation, dataset preprocessing, fit(), best SavedModel export, "
        "and resume handling will be implemented in the next step."
    )


if __name__ == "__main__":
    main()
