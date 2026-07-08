from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import tensorflow as tf

from utils import PredictionConfig, ProjectPaths, ensure_directories


def load_rgb_image(image_path: Path) -> np.ndarray:
    image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def save_rgb_image(image: np.ndarray, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(output_path), image_bgr)


def create_overlay(
    image: np.ndarray,
    mask: np.ndarray,
    alpha: float = 0.45,
    color: tuple[int, int, int] = (0, 255, 120),
) -> np.ndarray:
    binary_mask = (mask > 0).astype(np.uint8)
    color_layer = np.zeros_like(image, dtype=np.uint8)
    color_layer[binary_mask == 1] = color
    return cv2.addWeighted(image, 1.0, color_layer, alpha, 0.0)


def predict_mask(
    model: tf.keras.Model,
    image: np.ndarray,
    config: PredictionConfig,
) -> np.ndarray:
    raise NotImplementedError(
        "Single-image inference will be connected after the model implementation is added."
    )


def save_prediction_outputs(
    image: np.ndarray,
    mask: np.ndarray,
    image_path: Path,
    output_dir: Path,
    config: PredictionConfig,
) -> tuple[Path, Path, Path]:
    stem = image_path.stem
    original_path = output_dir / f"{stem}_original.png"
    mask_path = output_dir / f"{stem}_mask.png"
    overlay_path = output_dir / f"{stem}_overlay.png"

    save_rgb_image(image, original_path)
    cv2.imwrite(str(mask_path), (mask.astype(np.uint8) * 255))
    save_rgb_image(create_overlay(image, mask, alpha=config.overlay_alpha), overlay_path)
    return original_path, mask_path, overlay_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    default_paths = ProjectPaths.from_root()
    parser = argparse.ArgumentParser(description="Run nail segmentation on one image.")
    parser.add_argument("--image", type=Path, required=True, help="Input RGB image path.")
    parser.add_argument(
        "--model",
        type=Path,
        default=default_paths.saved_model_dir,
        help="SavedModel or Keras model path.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_paths.predictions_dir,
        help="Directory for original, mask, and overlay outputs.",
    )
    parser.add_argument("--threshold", type=float, default=0.5, help="Mask threshold.")
    parser.add_argument("--overlay-alpha", type=float, default=0.45, help="Overlay opacity.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    ensure_directories(ProjectPaths.from_root())

    config = PredictionConfig(
        threshold=args.threshold,
        overlay_alpha=args.overlay_alpha,
    )

    image = load_rgb_image(args.image)
    model = tf.keras.models.load_model(args.model)
    mask = predict_mask(model, image, config)
    outputs = save_prediction_outputs(image, mask, args.image, args.output_dir, config)
    print("Saved prediction outputs:")
    for path in outputs:
        print(f"- {path}")


if __name__ == "__main__":
    main()
