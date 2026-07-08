from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import tensorflow as tf

from utils import ProjectPaths, TFLiteExportConfig, ensure_directories


def create_converter(config: TFLiteExportConfig) -> tf.lite.TFLiteConverter:
    converter = tf.lite.TFLiteConverter.from_saved_model(str(config.saved_model_dir))

    if config.quantization in {"dynamic_range", "float16", "int8"}:
        converter.optimizations = [tf.lite.Optimize.DEFAULT]

    if config.quantization == "float16":
        converter.target_spec.supported_types = [tf.float16]

    if config.quantization == "int8":
        raise NotImplementedError(
            "INT8 quantization needs a representative dataset and will be added later."
        )

    return converter


def export_tflite(config: TFLiteExportConfig) -> Path:
    if not config.saved_model_dir.exists():
        raise FileNotFoundError(f"SavedModel directory not found: {config.saved_model_dir}")

    converter = create_converter(config)
    tflite_model = converter.convert()

    config.output_file.parent.mkdir(parents=True, exist_ok=True)
    config.output_file.write_bytes(tflite_model)
    return config.output_file


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    default_paths = ProjectPaths.from_root()
    parser = argparse.ArgumentParser(description="Export a SavedModel to TensorFlow Lite.")
    parser.add_argument(
        "--saved-model-dir",
        type=Path,
        default=default_paths.saved_model_dir,
        help="Path to the TensorFlow SavedModel directory.",
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        default=default_paths.tflite_dir / "nail_segmentation.tflite",
        help="Output .tflite file path.",
    )
    parser.add_argument(
        "--quantization",
        choices=["none", "dynamic_range", "float16", "int8"],
        default="none",
        help="Quantization mode. INT8 is reserved for the later representative dataset step.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    paths = ProjectPaths.from_root()
    ensure_directories(paths)

    config = TFLiteExportConfig(
        saved_model_dir=args.saved_model_dir,
        output_file=args.output_file,
        quantization=args.quantization,
    )
    output_file = export_tflite(config)
    print(f"Exported TFLite model: {output_file}")


if __name__ == "__main__":
    main()
