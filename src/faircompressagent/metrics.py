"""Fixed-class metrics derived from integer confusion matrices."""

import numpy as np


def _confusion(target: np.ndarray, prediction: np.ndarray, classes: int) -> np.ndarray:
    return np.bincount(target * classes + prediction, minlength=classes**2).reshape(classes, classes)


def _summary(matrix: np.ndarray) -> dict:
    count = int(matrix.sum())
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    tp = matrix.diagonal().astype(float)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    f1 = np.divide(2 * tp, support + predicted, out=np.zeros_like(tp), where=(support + predicted) > 0)
    return {
        "samples": count,
        "accuracy": float(tp.sum() / count) if count else None,
        "macro_precision": float(precision.mean()) if count else None,
        "macro_recall": float(recall.mean()) if count else None,
        "macro_f1": float(f1.mean()) if count else None,
        "class_support": support.tolist(),
        "predicted_support": predicted.tolist(),
        "confusion_matrix": matrix.tolist(),
    }


def calculate_metrics(target, prediction, groups, num_classes: int) -> dict:
    target, prediction, groups = (np.asarray(values) for values in (target, prediction, groups))
    if num_classes < 1 or target.ndim != 1 or prediction.shape != target.shape or groups.shape != target.shape:
        raise ValueError("Labels, predictions and groups must be equally sized 1-D arrays.")
    for values in (target, prediction, groups):
        if values.dtype.kind not in "iu":
            raise ValueError("Labels, predictions and groups must contain integers.")
    if not len(target):
        raise ValueError("Cannot evaluate an empty dataset.")
    if (target < 0).any() or (target >= num_classes).any() or (prediction < 0).any() or (prediction >= num_classes).any():
        raise ValueError("Labels and predictions must use the fixed class IDs.")
    if not np.isin(groups, [-1, 0, 1]).all():
        raise ValueError("Group IDs must be 0, 1, or -1 for unknown.")
    # Prevent overflow when callers provide compact integer label arrays.
    target, prediction = target.astype(np.int64), prediction.astype(np.int64)
    matrices = [_confusion(target[groups == g], prediction[groups == g], num_classes) for g in (0, 1)]
    summaries = [_summary(matrix) for matrix in matrices]
    precision = [summary["macro_precision"] for summary in summaries]
    support = np.stack([matrix.sum(axis=1) for matrix in matrices])
    shared = (support > 0).all(axis=0)
    tpr = np.divide(
        np.stack([matrix.diagonal() for matrix in matrices]), support,
        out=np.zeros_like(support, dtype=float), where=support > 0,
    )
    return {
        "p_avg": float(sum(precision) / 2) if all(p is not None for p in precision) else None,
        "eopp1": float(np.abs(tpr[0, shared] - tpr[1, shared]).mean()) if shared.any() else None,
        "eopp1_class_ids": np.flatnonzero(shared).tolist(),
        "unknown_group_samples": int((groups == -1).sum()),
        "overall": _summary(_confusion(target, prediction, num_classes)),
        "groups": {
            "0": {"name": "Light (Fitzpatrick 1-3)", **summaries[0]},
            "1": {"name": "Dark (Fitzpatrick 4-6)", **summaries[1]},
        },
        "protocol": {
            "num_classes": num_classes,
            "utility": "equal mean of two group macro precisions over all fixed classes",
            "zero_division": 0,
            "fairness": "mean absolute TPR gap over classes supported in both groups",
            "unknown_groups": "included in overall metrics; excluded from group metrics",
            "absent_group_or_empty_fairness_support": "unavailable, represented as null",
            "units": "fractions in [0,1]",
        },
    }
