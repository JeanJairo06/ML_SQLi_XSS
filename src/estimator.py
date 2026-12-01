
import math
import warnings
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from .contracts import AttackClass, CLASS_ORDER
from .representation import RepresentationBatch


@dataclass(frozen=True, slots=True)
class PredictionBatch:
    model_id: str
    predictions: tuple[AttackClass, ...]
    score_kind: str
    scores: np.ndarray
    classes: tuple[AttackClass, ...] = CLASS_ORDER

    def __post_init__(self):
        expected_kinds = {
            "M01": "probability",
            "M02": "margin",
        }

        if expected_kinds.get(self.model_id) != self.score_kind:
            raise ValueError("Invalid score kind")

        if self.classes != CLASS_ORDER:
            raise ValueError("Invalid class order")

        if not self.predictions:
            raise ValueError("Empty predictions")

        if any(
            not isinstance(value, AttackClass)
            for value in self.predictions
        ):
            raise ValueError("Invalid prediction class")

        if not isinstance(self.scores, np.ndarray):
            raise ValueError("Invalid score matrix")

        if self.scores.shape != (
            len(self.predictions), len(CLASS_ORDER)
        ):
            raise ValueError("Invalid score dimensions")

        if not np.isfinite(self.scores).all():
            raise ValueError("Non-finite scores")

        if self.score_kind == "probability":
            if np.any(self.scores < 0) or np.any(self.scores > 1):
                raise ValueError("Invalid probabilities")

            if not np.allclose(
                self.scores.sum(axis=1), 1.0,
                atol=1e-6,
                rtol=0,
            ):
                raise ValueError("Invalid probability sum")

    @property
    def n_rows(self) -> int:
        return len(self.predictions)


def validate_regularization_c(value: float) -> float:
    if type(value) not in (int, float):
        raise ValueError("Invalid regularization C")

    value = float(value)

    if not math.isfinite(value) or value <= 0:
        raise ValueError("Invalid regularization C")

    return value


class BaseEstimator(ABC):

    def __init__(self):
        self.model = None
        self.representation_id = None
        self.layout_hash = None
        self.n_features = None

    @abstractmethod
    def _create_model(self):
        pass

    @abstractmethod
    def _get_scores(self, matrix):
        pass

    def fit(
        self,
        batch: RepresentationBatch,
        targets: Sequence[AttackClass],
    ) -> None:

        if self.model is not None:
            raise ValueError("Estimator already fitted")

        if len(targets) != batch.n_rows:
            raise ValueError("Target count mismatch")

        if any(
            not isinstance(target, AttackClass)
            for target in targets
        ):
            raise ValueError("Invalid target class")

        if set(targets) != set(CLASS_ORDER):
            raise ValueError("Missing training class")

        model = self._create_model()

        # No aceptamos un ajuste sin convergencia.
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            model.fit(
                batch.matrix,
                [target.value for target in targets],
            )

        self.model = model
        self.representation_id = batch.representation_id
        self.layout_hash = batch.layout_hash
        self.n_features = batch.n_features

    def _validate_batch(self, batch: RepresentationBatch):
        if self.model is None:
            raise ValueError("Estimator not fitted")

        if batch.representation_id != self.representation_id:
            raise ValueError("Representation ID mismatch")

        if batch.layout_hash != self.layout_hash:
            raise ValueError("Representation layout mismatch")

        if batch.n_features != self.n_features:
            raise ValueError("Representation dimension mismatch")

    def predict(
        self,
        batch: RepresentationBatch,
    ) -> tuple[AttackClass, ...]:

        self._validate_batch(batch)

        predictions = self.model.predict(batch.matrix)

        return tuple(
            AttackClass(value)
            for value in predictions
        )

    def predict_with_scores(
        self,
        batch: RepresentationBatch,
    ) -> PredictionBatch:

        predictions = self.predict(batch)
        scores = np.asarray(self._get_scores(batch.matrix))

        model_classes = tuple(
            AttackClass(value)
            for value in self.model.classes_
        )

        # Conservamos un orden común para todos los modelos.
        indexes = [
            model_classes.index(label)
            for label in CLASS_ORDER
        ]

        return PredictionBatch(
            model_id=self.MODEL_ID,
            predictions=predictions,
            score_kind=self.SCORE_KIND,
            scores=scores[:, indexes],
        )


class LinearSVMEstimator(BaseEstimator):

    MODEL_ID = "M02"
    SCORE_KIND = "margin"

    def __init__(self, *, regularization_c: float = 1.0):
        super().__init__()
        self.regularization_c = validate_regularization_c(
            regularization_c
        )

    def _create_model(self):
        return LinearSVC(
            C=self.regularization_c,
            penalty="l2",
            loss="squared_hinge",
            dual="auto",
            class_weight=None,
            random_state=20261201,
            max_iter=10000,
        )

    def _get_scores(self, matrix):
        return self.model.decision_function(matrix)


class LogisticRegressionEstimator(BaseEstimator):

    MODEL_ID = "M01"
    SCORE_KIND = "probability"

    def __init__(self, *, regularization_c: float = 1.0):
        super().__init__()
        self.regularization_c = validate_regularization_c(
            regularization_c
        )

    def _create_model(self):
        return LogisticRegression(
            C=self.regularization_c,
            solver="lbfgs",
            class_weight=None,
            random_state=20261201,
            max_iter=10000,
        )

    def _get_scores(self, matrix):
        return self.model.predict_proba(matrix)
