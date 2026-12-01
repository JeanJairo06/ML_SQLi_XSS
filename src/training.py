
from dataclasses import dataclass

import numpy as np

from .dataset import (
    DatasetRecord,
    class_support,
    split_development,
)
from .estimator import (
    BaseEstimator,
    LinearSVMEstimator,
    LogisticRegressionEstimator,
)
from .evaluation import (
    build_confusion_matrix,
    calculate_metrics,
)
from .representation import TextVectorizer


ESTIMATORS = {
    "M01": LogisticRegressionEstimator,
    "M02": LinearSVMEstimator,
}


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    model_id: str
    representation_id: str
    treatment: str
    holdout: int = 0

    def __post_init__(self):
        if self.model_id not in ESTIMATORS:
            raise ValueError("Unsupported model")

        if self.representation_id not in ("R0-A", "R0-D"):
            raise ValueError("Unsupported representation")

        if self.treatment not in ("original", "balanced"):
            raise ValueError("Unsupported treatment")

        if type(self.holdout) is not int or self.holdout != 0:
            raise ValueError("Unsupported pilot holdout")

    @property
    def include_method(self) -> bool:
        return self.representation_id == "R0-A"

    @property
    def use_balanced(self) -> bool:
        return self.treatment == "balanced"

    @property
    def experiment_id(self) -> str:
        return (
            f"FI03-{self.model_id}-"
            f"{self.representation_id}-"
            f"{self.treatment}-B{self.holdout}"
        )


def pilot_configs() -> tuple[ExperimentConfig, ...]:
    return tuple(
        ExperimentConfig(model, representation, treatment)
        for model in ("M01", "M02")
        for representation in ("R0-A", "R0-D")
        for treatment in ("original", "balanced")
    )


@dataclass(frozen=True, slots=True)
class TrainingResult:
    config: ExperimentConfig
    vectorizer: TextVectorizer
    estimator: BaseEstimator
    fit_support: dict
    evaluation_support: dict
    confusion_matrix: np.ndarray
    metrics: dict

    @property
    def model_id(self) -> str:
        return self.config.model_id


def run_experiment(
    original: list[DatasetRecord],
    balanced: list[DatasetRecord],
    groups: dict[str, str],
    *,
    config: ExperimentConfig,
) -> TrainingResult:

    if not isinstance(config, ExperimentConfig):
        raise ValueError("Invalid experiment configuration")

    fit, evaluation = split_development(
        original,
        balanced,
        groups,
        use_balanced=config.use_balanced,
        holdout=config.holdout,
    )

    fit_support = class_support(
        fit,
        groups,
        require_all_classes=True,
    )

    evaluation_support = class_support(
        evaluation,
        groups,
    )

    fit_groups = {groups[r.sample_id] for r in fit}
    evaluation_groups = {
        groups[r.sample_id] for r in evaluation
    }

    if fit_groups & evaluation_groups:
        raise ValueError("Group overlap detected")

    vectorizer = TextVectorizer(
        include_method=config.include_method,
        ngram_range=(3, 3),
    )

    # Ajustamos exclusivamente con los datos de entrenamiento.
    training_batch = vectorizer.fit_transform(
        [record.request for record in fit]
    )

    estimator = ESTIMATORS[config.model_id]()

    estimator.fit(
        training_batch,
        [record.target for record in fit],
    )

    evaluation_batch = vectorizer.transform(
        [record.request for record in evaluation]
    )

    predictions = estimator.predict(evaluation_batch)

    matrix = build_confusion_matrix(
        [record.target for record in evaluation],
        predictions,
    )

    return TrainingResult(
        config=config,
        vectorizer=vectorizer,
        estimator=estimator,
        fit_support=fit_support,
        evaluation_support=evaluation_support,
        confusion_matrix=matrix,
        metrics=calculate_metrics(matrix),
    )
