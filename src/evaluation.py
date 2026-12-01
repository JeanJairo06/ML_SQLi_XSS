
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
