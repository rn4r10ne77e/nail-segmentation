from __future__ import annotations

from collections.abc import Callable

import tensorflow as tf

from losses import dice_coefficient


MetricFn = Callable[[tf.Tensor, tf.Tensor], tf.Tensor]


def _to_binary_mask(y_pred: tf.Tensor, threshold: float = 0.5) -> tf.Tensor:
    return tf.cast(y_pred >= threshold, tf.float32)


def binary_iou(
    y_true: tf.Tensor,
    y_pred: tf.Tensor,
    threshold: float = 0.5,
    smooth: float = 1.0,
) -> tf.Tensor:
    y_true = tf.cast(y_true, tf.float32)
    y_pred = _to_binary_mask(y_pred, threshold)

    intersection = tf.reduce_sum(y_true * y_pred, axis=[1, 2, 3])
    union = tf.reduce_sum(y_true + y_pred, axis=[1, 2, 3]) - intersection
    iou = (intersection + smooth) / (union + smooth)
    return tf.reduce_mean(iou)


def dice_metric(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    return dice_coefficient(y_true, _to_binary_mask(y_pred))


METRIC_REGISTRY: dict[str, MetricFn] = {
    "binary_iou": binary_iou,
    "dice": dice_metric,
}


def get_metrics(names: list[str] | None = None) -> list[MetricFn]:
    selected_names = names or ["binary_iou", "dice"]
    try:
        return [METRIC_REGISTRY[name] for name in selected_names]
    except KeyError as exc:
        available = ", ".join(sorted(METRIC_REGISTRY))
        raise ValueError(f"Unknown metric '{exc.args[0]}'. Available metrics: {available}") from exc
