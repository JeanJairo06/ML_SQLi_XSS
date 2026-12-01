
import warnings
from abc import ABC, abstractmethod
from collections.abc import Sequence

from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from .contracts import AttackClass, CLASS_ORDER
from .representation import RepresentationBatch


class BaseEstimator(ABC):

    def __init__(self):
        self.model = None
        self.representation_id = None
        self.layout_hash = None
        self.n_features = None

    @abstractmethod
    def _create_model(self):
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


class LinearSVMEstimator(BaseEstimator):

    MODEL_ID = "M02"

    def _create_model(self):
        return LinearSVC(
            C=1.0,
            penalty="l2",
            loss="squared_hinge",
            dual="auto",
            class_weight=None,
            random_state=20261201,
            max_iter=10000,
        )


class LogisticRegressionEstimator(BaseEstimator):

    MODEL_ID = "M01"

    def _create_model(self):
        return LogisticRegression(
            C=1.0,
            solver="lbfgs",
            class_weight=None,
            random_state=20261201,
            max_iter=10000,
        )
