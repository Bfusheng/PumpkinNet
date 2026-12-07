"""Three-class confusion matrices and macro segmentation metrics."""

import numpy as np


def confusion(prediction, target):
    pred = np.asarray(prediction, dtype=np.int64).reshape(-1)
    target = np.asarray(target, dtype=np.int64).reshape(-1)
    if pred.shape != target.shape or np.any((pred < 0) | (pred >= 3)) or np.any(
        (target < 0) | (target >= 3)
    ):
        raise ValueError("Confusion matrix requires equally sized three-class label vectors")
    return np.bincount(3 * target + pred, minlength=9).reshape(3, 3)


def scores(matrix):
    tp = np.diag(matrix).astype(np.float64)
    predicted = matrix.sum(axis=0)
    actual = matrix.sum(axis=1)

    def divide(numerator, denominator):
        return np.divide(numerator, denominator, out=np.zeros(3), where=denominator > 0)

    per_class = {
        "IoU": divide(tp, predicted + actual - tp),
        "Precision": divide(tp, predicted),
        "Recall": divide(tp, actual),
        "F1": divide(2 * tp, predicted + actual),
    }
    return {
        "confusion": matrix.tolist(),
        "per_class": {key: value.tolist() for key, value in per_class.items()},
        "macro": {"m" + key: float(value.mean()) for key, value in per_class.items()},
        "StemIoU": float(per_class["IoU"][1]),
    }
