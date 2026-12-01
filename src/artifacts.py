
from dataclasses import dataclass

from .contracts import HTTP_CONTRACT_VERSION, CLASS_ORDER
from .estimator import BaseEstimator
from .representation import TextVectorizer
from .training import ExperimentConfig, ESTIMATORS
from io import BytesIO
from pathlib import Path

import joblib

BUNDLE_VERSION = "1.0"


@dataclass(frozen=True, slots=True)
class ModelBundle:
    config: ExperimentConfig
    vectorizer: TextVectorizer
    estimator: BaseEstimator
    bundle_version: str = BUNDLE_VERSION
    contract_version: str = HTTP_CONTRACT_VERSION

    def __post_init__(self):
        self.validate()

    def validate(self) -> None:

        if self.bundle_version != BUNDLE_VERSION:
            raise ValueError("Unsupported bundle version")

        if self.contract_version != HTTP_CONTRACT_VERSION:
            raise ValueError("Unsupported HTTP contract")

        if not isinstance(self.config, ExperimentConfig):
            raise ValueError("Invalid experiment configuration")

        if not isinstance(self.vectorizer, TextVectorizer):
            raise ValueError("Invalid vectorizer")

        if not isinstance(
            self.estimator, ESTIMATORS[self.config.model_id]
        ):
            raise ValueError("Estimator model mismatch")

        if self.vectorizer.vectorizers is None:
            raise ValueError("Vectorizer not fitted")

        if self.estimator.model is None:
            raise ValueError("Estimator not fitted")

        if self.vectorizer.include_method != self.config.include_method:
            raise ValueError("Representation variant mismatch")

        if self.vectorizer.ngram_range != (3, 3):
            raise ValueError("Unsupported pilot n-gram range")

        if self.estimator.representation_id != "TXT-v1":
            raise ValueError("Representation ID mismatch")

        # Comprobamos la compatibilidad entre los componentes.
        if self.vectorizer.layout_hash != self.estimator.layout_hash:
            raise ValueError("Representation layout mismatch")

        if not self.vectorizer.layout_hash:
            raise ValueError("Missing layout hash")

        if self.vectorizer.n_features != self.estimator.n_features:
            raise ValueError("Representation dimension mismatch")

        if self.estimator.model.n_features_in_ != self.vectorizer.n_features:
            raise ValueError("Estimator dimension mismatch")

        classes = set(self.estimator.model.classes_)
        expected = {label.value for label in CLASS_ORDER}

        if classes != expected:
            raise ValueError("Estimator class mismatch")

        if self.vectorizer.vectorizers is None:
            raise ValueError("Vectorizer not fitted")

        self.vectorizer.validate_fitted_state()
    @property
    def model_id(self) -> str:
        return self.config.model_id

    @property
    def experiment_id(self) -> str:
        return self.config.experiment_id


def save_bundle(bundle: ModelBundle, path: Path) -> None:

    if not isinstance(bundle, ModelBundle):
        raise ValueError("Invalid model bundle")

    bundle.validate()

    # Serializamos antes de crear el archivo definitivo.
    with BytesIO() as buffer:
        joblib.dump(bundle, buffer, compress=3)

        # Impedimos sobrescribir artefactos existentes.
        created = False

        try:
            with path.open("xb") as file:
                created = True
                file.write(buffer.getbuffer())

        except OSError:
            if created:
                path.unlink(missing_ok=True)

            raise
