"""Predictions and the classification report shared by every 3-class project."""
from __future__ import annotations

from collections.abc import Callable, Iterable

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix

CLASS_NAMES = ["DOWN", "FLAT", "UP"]
FLAT = CLASS_NAMES.index("FLAT")


def predict_classes(logits_of: Callable[..., torch.Tensor], loader: Iterable) -> np.ndarray:
    """Return the class with the highest logit for every sample, in loader order."""
    with torch.no_grad():
        classes = [logits_of(batch).argmax(dim=-1).cpu().numpy() for batch in loader]
    return np.concatenate(classes) if classes else np.empty(0, dtype=np.int64)


def print_report(labels: np.ndarray, predictions: np.ndarray) -> None:
    """Print the class report and the accuracy next to the simplest rival, "always FLAT"."""
    labels, predictions = np.asarray(labels), np.asarray(predictions)
    classes = range(len(CLASS_NAMES))
    print("\nClassification Report:")
    print(classification_report(labels, predictions, labels=classes, target_names=CLASS_NAMES, zero_division=0))
    print("Confusion Matrix:")
    print(confusion_matrix(labels, predictions, labels=classes))
    print(f"Accuracy: {np.mean(predictions == labels):.2%}, always FLAT: {np.mean(labels == FLAT):.2%}")
