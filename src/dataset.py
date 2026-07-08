from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import tensorflow as tf

from utils import IMAGE_EXTENSIONS, MASK_EXTENSIONS, TrainingConfig


@dataclass(frozen=True)
class ImageMaskPair:
    image_path: Path
    mask_path: Path


def _index_files_by_stem(directory: Path, extensions: Sequence[str]) -> dict[str, Path]:
    if not directory.exists():
        raise FileNotFoundError(f"Directory does not exist: {directory}")

    indexed: dict[str, Path] = {}
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix.lower() in extensions:
            indexed[path.stem] = path
    return indexed


def list_image_mask_pairs(
    images_dir: Path,
    masks_dir: Path,
    image_extensions: Sequence[str] = IMAGE_EXTENSIONS,
    mask_extensions: Sequence[str] = MASK_EXTENSIONS,
) -> list[ImageMaskPair]:
    """Collect image/mask pairs by matching file stems, e.g. 001.jpg and 001.png."""
    image_files = _index_files_by_stem(images_dir, image_extensions)
    mask_files = _index_files_by_stem(masks_dir, mask_extensions)

    missing_masks = sorted(set(image_files) - set(mask_files))
    if missing_masks:
        preview = ", ".join(missing_masks[:5])
        raise FileNotFoundError(f"Missing masks for image stems: {preview}")

    return [
        ImageMaskPair(image_path=image_files[stem], mask_path=mask_files[stem])
        for stem in sorted(image_files)
    ]


def build_segmentation_dataset(
    pairs: Sequence[ImageMaskPair],
    config: TrainingConfig,
    training: bool,
) -> tf.data.Dataset:
    """Build a tf.data pipeline for binary nail segmentation.

    The concrete image loading, resizing, normalization, mask thresholding, and
    augmentation policy will be implemented together with the training loop.
    """
    raise NotImplementedError(
        "Dataset preprocessing will be implemented in the next development step."
    )
