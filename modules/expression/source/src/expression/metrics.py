"""Classification and paired expression-consistency metrics."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from common.labels import LABELS


def classification_metrics(
    targets: Sequence[int],
    predictions: Sequence[int],
) -> dict[str, object]:
    """Return aggregate, macro, weighted, and per-class classification metrics."""
    target_array = np.asarray(targets, dtype=np.int64)
    prediction_array = np.asarray(predictions, dtype=np.int64)
    if target_array.shape != prediction_array.shape:
        raise ValueError("Targets and predictions must have the same shape")
    labels = list(range(len(LABELS)))
    precision, recall, f1, support = precision_recall_fscore_support(
        target_array,
        prediction_array,
        labels=labels,
        zero_division=0,
    )
    report = classification_report(
        target_array,
        prediction_array,
        labels=labels,
        target_names=LABELS,
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(target_array, prediction_array)),
        "macro_f1": float(
            f1_score(
                target_array,
                prediction_array,
                labels=labels,
                average="macro",
                zero_division=0,
            )
        ),
        "weighted_f1": float(
            f1_score(
                target_array,
                prediction_array,
                labels=labels,
                average="weighted",
                zero_division=0,
            )
        ),
        "per_class": {
            label: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
            }
            for index, label in enumerate(LABELS)
        },
        "classification_report": report,
        "confusion_matrix": confusion_matrix(
            target_array,
            prediction_array,
            labels=labels,
        ).tolist(),
    }


def paired_consistency_metrics(
    original_targets: Sequence[int],
    original_predictions: Sequence[int],
    anonymized_predictions: Sequence[int],
    original_confidences: Sequence[float],
    anonymized_confidences: Sequence[float],
) -> dict[str, object]:
    """Compare fixed-model predictions for paired original and anonymized faces."""
    target_array = np.asarray(original_targets, dtype=np.int64)
    original_array = np.asarray(original_predictions, dtype=np.int64)
    anonymized_array = np.asarray(anonymized_predictions, dtype=np.int64)
    original_confidence_array = np.asarray(original_confidences, dtype=np.float64)
    anonymized_confidence_array = np.asarray(anonymized_confidences, dtype=np.float64)
    arrays = (
        target_array,
        original_array,
        anonymized_array,
        original_confidence_array,
        anonymized_confidence_array,
    )
    if any(array.shape != target_array.shape for array in arrays):
        raise ValueError("All paired metric inputs must have the same shape")

    agreement = original_array == anonymized_array
    per_class_consistency: dict[str, float | None] = {}
    for index, label in enumerate(LABELS):
        mask = target_array == index
        per_class_consistency[label] = (
            float(agreement[mask].mean()) if np.any(mask) else None
        )

    return {
        "expression_consistency_rate": float(agreement.mean()),
        "macro_expression_consistency_rate": float(
            np.mean([value for value in per_class_consistency.values() if value is not None])
        ),
        "per_class_consistency": per_class_consistency,
        "mean_original_confidence": float(original_confidence_array.mean()),
        "mean_anonymized_confidence": float(anonymized_confidence_array.mean()),
        "mean_confidence_drop": float(
            (original_confidence_array - anonymized_confidence_array).mean()
        ),
        "original_metrics": classification_metrics(target_array, original_array),
        "anonymized_metrics": classification_metrics(target_array, anonymized_array),
    }
