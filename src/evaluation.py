
from collections.abc import Sequence
from enum import StrEnum

import numpy as np

from .contracts import AttackClass, CLASS_ORDER


class EvaluationOutcome(StrEnum):
    ABSTENTION = "abstention"
    ERROR = "error"


OUTCOME_ORDER = (
    *CLASS_ORDER,
    EvaluationOutcome.ABSTENTION,
    EvaluationOutcome.ERROR,
)


def build_confusion_matrix(
    targets: Sequence[AttackClass],
    predictions: Sequence[AttackClass | EvaluationOutcome],
) -> np.ndarray:

    if len(targets) != len(predictions):
        raise ValueError("Prediction count mismatch")

    if len(targets) == 0:
        raise ValueError("Empty evaluation")

    matrix = np.zeros(
        (len(CLASS_ORDER), len(OUTCOME_ORDER)),
        dtype=np.int64,
    )

    for target, prediction in zip(targets, predictions):
        if not isinstance(target, AttackClass):
            raise ValueError("Invalid target class")

        if not isinstance(
            prediction, (AttackClass, EvaluationOutcome)
        ):
            raise ValueError("Invalid prediction outcome")

        row = CLASS_ORDER.index(target)
        column = OUTCOME_ORDER.index(prediction)

        # Contabilizamos todos los resultados.
        matrix[row, column] += 1

    return matrix


def safe_divide(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def calculate_metrics(matrix: np.ndarray) -> dict:

    if not isinstance(matrix, np.ndarray):
        raise ValueError("Invalid confusion matrix")

    if matrix.shape != (3, 5):
        raise ValueError("Invalid confusion matrix dimensions")

    if not np.issubdtype(matrix.dtype, np.integer):
        raise ValueError("Expected integer counts")

    if np.any(matrix < 0):
        raise ValueError("Negative confusion counts")

    total = int(matrix.sum())

    if total == 0:
        raise ValueError("Empty confusion matrix")

    per_class = {}

    for index, label in enumerate(CLASS_ORDER):
        tp = int(matrix[index, index])
        support = int(matrix[index, :].sum())
        predicted = int(matrix[:, index].sum())

        fp = predicted - tp
        fn = support - tp
        tn = total - tp - fp - fn

        per_class[label.value] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "support": support,
            "precision": safe_divide(tp, tp + fp),
            "recall": safe_divide(tp, tp + fn),
            "f1": safe_divide(2 * tp, 2 * tp + fp + fn),
        }

    all_classes_present = all(
        item["support"] > 0
        for item in per_class.values()
    )

    macro_f1 = None
    balanced_accuracy = None

    if all_classes_present:
        macro_f1 = sum(
            item["f1"] for item in per_class.values()
        ) / len(CLASS_ORDER)

        balanced_accuracy = sum(
            item["recall"] for item in per_class.values()
        ) / len(CLASS_ORDER)

    correct = int(np.trace(matrix[:, :3]))
    classified = int(matrix[:, :3].sum())
    abstentions = int(matrix[:, 3].sum())
    errors = int(matrix[:, 4].sum())

    benign_support = int(matrix[0, :].sum())
    false_alarms = int(matrix[0, 1:3].sum())

    return {
        "total": total,
        "correct": correct,
        "classified": classified,
        "abstentions": abstentions,
        "errors": errors,
        "accuracy": safe_divide(correct, total),
        "macro_f1": macro_f1,
        "balanced_accuracy": balanced_accuracy,
        "far": safe_divide(false_alarms, benign_support),
        "coverage": safe_divide(classified, total),
        "abstention_rate": safe_divide(abstentions, total),
        "error_rate": safe_divide(errors, total),
        "per_class": per_class,
    }
