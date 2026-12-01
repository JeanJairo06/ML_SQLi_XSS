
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
class TrainingResult:
    model_id: str
    vectorizer: TextVectorizer
    estimator: BaseEstimator
    fit_support: dict
    evaluation_support: dict
    confusion_matrix: np.ndarray
    metrics: dict


def run_experiment(
    original: list[DatasetRecord],
    balanced: list[DatasetRecord],
    groups: dict[str, str],
    *,
    model_id: str,
    include_method: bool = False,
    use_balanced: bool = False,
) -> TrainingResult:

    if model_id not in ESTIMATORS:
        raise ValueError("Unsupported model")

    fit, evaluation = split_development(
        original,
        balanced,
        groups,
        use_balanced=use_balanced,
        holdout=0,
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
        include_method=include_method,
        ngram_range=(3, 3),
    )

    # Ajustamos exclusivamente con los datos de entrenamiento.
    training_batch = vectorizer.fit_transform(
        [record.request for record in fit]
    )

    estimator = ESTIMATORS[model_id]()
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
        model_id=model_id,
        vectorizer=vectorizer,
        estimator=estimator,
        fit_support=fit_support,
        evaluation_support=evaluation_support,
        confusion_matrix=matrix,
        metrics=calculate_metrics(matrix),
    )
