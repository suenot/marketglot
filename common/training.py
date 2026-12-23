from __future__ import annotations

import numpy as np


def compute_class_weights(labels: list[int] | np.ndarray, num_classes: int = 3) -> list[float]:
    """Weights inversely proportional to class frequency; a missing class counts as one sample."""
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=num_classes)
    return (len(labels) / (num_classes * np.maximum(counts[:num_classes], 1))).tolist()
