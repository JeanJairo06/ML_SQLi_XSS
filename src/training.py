
import hashlib
import json
import platform

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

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
from .manual_representation import (
    MANUAL_REPRESENTATIONS,
    ManualVectorizer,
)
from .hybrid_representation import (
    HYBRID_REPRESENTATIONS,
    HybridVectorizer,
)
from .structural_representation import StructuralVectorizer


ESTIMATORS = {
    "M01": LogisticRegressionEstimator,
    "M02": LinearSVMEstimator,
}

CONTEXT_REPRESENTATIONS = {
    "R3-A-P3": ("path", (3, 3)),
    "R3-A-P35": ("path", (3, 5)),
    "R3-A-M3": ("method", (3, 3)),
    "R3-A-M35": ("method", (3, 5)),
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
    def ngram_range(self) -> tuple[int, int]:
        return (3, 3)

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
class DevelopmentConfig:
    representation_id: str
    treatment: str
    holdout: int

    def __post_init__(self):
        if self.representation_id not in (
            "R0-A",
            "R0-B",
            "R0-D",
            "R0-C3",
            "R0-C35",
            *MANUAL_REPRESENTATIONS,
            *HYBRID_REPRESENTATIONS,
            *CONTEXT_REPRESENTATIONS,
            "R3-B",
        ):
            raise ValueError("Unsupported representation")

        if self.treatment not in ("original", "balanced"):
            raise ValueError("Unsupported treatment")

        if type(self.holdout) is not int or not 0 <= self.holdout <= 4:
            raise ValueError("Invalid development holdout")

    @property
    def model_id(self) -> str:
        return "M01"

    @property
    def is_manual(self) -> bool:
        return self.representation_id in MANUAL_REPRESENTATIONS

    @property
    def is_hybrid(self) -> bool:
        return self.representation_id in HYBRID_REPRESENTATIONS

    @property
    def is_context(self) -> bool:
        return (
            self.representation_id
            in CONTEXT_REPRESENTATIONS
        )

    @property
    def context_field(self) -> str | None:
        if self.is_context:
            return CONTEXT_REPRESENTATIONS[
                self.representation_id
            ][0]

        return None

    @property
    def is_structural(self) -> bool:
        return self.representation_id == "R3-B"

    @property
    def include_method(self) -> bool:
        return self.representation_id in ("R0-A", "R0-B")

    @property
    def content_only(self) -> bool:
        return self.representation_id in ("R0-C3", "R0-C35")

    @property
    def use_balanced(self) -> bool:
        return self.treatment == "balanced"

    @property
    def ngram_range(self) -> tuple[int, int]:
        if self.is_context:
            return CONTEXT_REPRESENTATIONS[
                self.representation_id
            ][1]

        if self.representation_id in ("R0-B", "R0-C35"):
            return (3, 5)

        return (3, 3)

    @property
    def experiment_id(self) -> str:
        return (
            f"FI04-{self.model_id}-"
            f"{self.representation_id}-"
            f"{self.treatment}-B{self.holdout}"
        )


def development_configs() -> tuple[DevelopmentConfig, ...]:
    return tuple(
        DevelopmentConfig(representation, treatment, fold)
        for representation in ("R0-A", "R0-B", "R0-D")
        for treatment in ("original", "balanced")
        for fold in range(5)
    )


def content_configs() -> tuple[DevelopmentConfig, ...]:
    return tuple(
        DevelopmentConfig(representation, treatment, fold)
        for representation in ("R0-C3", "R0-C35")
        for treatment in ("original", "balanced")
        for fold in range(5)
    )


def manual_configs() -> tuple[DevelopmentConfig, ...]:
    return tuple(
        DevelopmentConfig(representation, treatment, fold)
        for representation in MANUAL_REPRESENTATIONS
        for treatment in ("original", "balanced")
        for fold in range(5)
    )


def hybrid_configs() -> tuple[DevelopmentConfig, ...]:
    return tuple(
        DevelopmentConfig(representation, treatment, fold)
        for representation in HYBRID_REPRESENTATIONS
        for treatment in ("original", "balanced")
        for fold in range(5)
    )


def context_configs() -> tuple[DevelopmentConfig, ...]:
    return tuple(
        DevelopmentConfig(representation, treatment, fold)
        for representation in CONTEXT_REPRESENTATIONS
        for treatment in ("original", "balanced")
        for fold in range(5)
    )


def structural_configs() -> tuple[DevelopmentConfig, ...]:
    return tuple(
        DevelopmentConfig("R3-B", treatment, fold)
        for treatment in ("original", "balanced")
        for fold in range(5)
    )


TUNING_REPRESENTATIONS = ("R0-A", "R0-D")
TUNING_MODELS = ("M01", "M02")
TUNING_REGULARIZATION = (0.1, 1.0, 10.0)


@dataclass(frozen=True, slots=True)
class TuningConfig:
    representation_id: str
    model_id: str
    regularization_c: float
    holdout: int

    def __post_init__(self):
        if self.representation_id not in TUNING_REPRESENTATIONS:
            raise ValueError("Unsupported tuning representation")

        if self.model_id not in TUNING_MODELS:
            raise ValueError("Unsupported tuning model")

        if (
            type(self.regularization_c) not in (int, float)
            or self.regularization_c not in TUNING_REGULARIZATION
        ):
            raise ValueError("Unsupported tuning regularization")

        if type(self.holdout) is not int or not 0 <= self.holdout <= 4:
            raise ValueError("Invalid tuning holdout")

    @property
    def treatment(self) -> str:
        return "balanced"

    @property
    def use_balanced(self) -> bool:
        return True

    @property
    def include_method(self) -> bool:
        return self.representation_id == "R0-A"

    @property
    def ngram_range(self) -> tuple[int, int]:
        return (3, 3)

    @property
    def experiment_id(self) -> str:
        return (
            f"FI05-{self.model_id}-"
            f"{self.representation_id}-"
            f"{self.treatment}-"
            f"C{self.regularization_c:g}-"
            f"B{self.holdout}"
        )


def tuning_configs() -> tuple[TuningConfig, ...]:
    # Espacio de busqueda acotado por PEI-v1.0.
    return tuple(
        TuningConfig(
            representation_id=representation,
            model_id=model,
            regularization_c=value,
            holdout=fold,
        )
        for representation in TUNING_REPRESENTATIONS
        for model in TUNING_MODELS
        for value in TUNING_REGULARIZATION
        for fold in range(5)
    )

@dataclass(frozen=True, slots=True)
class TrainingResult:
    config: ExperimentConfig | DevelopmentConfig | TuningConfig
    vectorizer: (
        TextVectorizer
        | ManualVectorizer
        | HybridVectorizer
        | StructuralVectorizer
    )
    estimator: BaseEstimator
    fit_support: dict
    evaluation_support: dict
    confusion_matrix: np.ndarray
    metrics: dict
    timings: dict
    matrix_cost: dict
    fit_ids_sha256: str
    evaluation_ids_sha256: str

    @property
    def model_id(self) -> str:
        return self.config.model_id


def fingerprint_records(records: list[DatasetRecord]) -> str:
    content = json.dumps(
        [record.sample_id for record in records],
        separators=(",", ":"),
    )

    return hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()


def matrix_statistics(matrix) -> dict:
    # Medimos el almacenamiento de la matriz CSR.
    size = (
        matrix.data.nbytes
        + matrix.indices.nbytes
        + matrix.indptr.nbytes
    )

    rows, columns = matrix.shape

    return {
        "rows": int(rows),
        "columns": int(columns),
        "nnz": int(matrix.nnz),
        "bytes": int(size),
        "dtype": str(matrix.dtype),
        "density": matrix.nnz / (rows * columns),
        "zero_rows": int(np.count_nonzero(np.diff(matrix.indptr) == 0)),
    }


def run_experiment(
    original: list[DatasetRecord],
    balanced: list[DatasetRecord],
    groups: dict[str, str],
    *,
    config: ExperimentConfig | DevelopmentConfig | TuningConfig,
) -> TrainingResult:

    if not isinstance(
        config, (ExperimentConfig, DevelopmentConfig, TuningConfig)
    ):
        raise ValueError("Invalid experiment configuration")

    started = perf_counter()
    timings = {}

    stage = perf_counter()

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

    fit_hash = fingerprint_records(fit)
    evaluation_hash = fingerprint_records(evaluation)

    timings["preparation_seconds"] = perf_counter() - stage

    if isinstance(config, DevelopmentConfig) and config.is_structural:
        vectorizer = StructuralVectorizer()

    elif isinstance(config, DevelopmentConfig) and config.is_hybrid:
        vectorizer = HybridVectorizer(
            representation_id=config.representation_id
        )

    elif isinstance(config, DevelopmentConfig) and config.is_manual:
        vectorizer = ManualVectorizer(
            representation_id=config.representation_id
        )

    else:
        vectorizer = TextVectorizer(
            include_method=config.include_method,
            ngram_range=config.ngram_range,
            content_only=(
                isinstance(config, DevelopmentConfig)
                and config.content_only
            ),
            context_field=(
                config.context_field
                if isinstance(config, DevelopmentConfig)
                else None
            ),
        )

    stage = perf_counter()

    # Ajustamos exclusivamente con los datos de entrenamiento.
    training_batch = vectorizer.fit_transform(
        [record.request for record in fit]
    )

    timings["vectorizer_fit_seconds"] = perf_counter() - stage

    estimator = ESTIMATORS[config.model_id](
        regularization_c=(
            config.regularization_c
            if isinstance(config, TuningConfig)
            else 1.0
        )
    )

    stage = perf_counter()

    estimator.fit(
        training_batch,
        [record.target for record in fit],
    )

    timings["estimator_fit_seconds"] = perf_counter() - stage

    stage = perf_counter()

    evaluation_batch = vectorizer.transform(
        [record.request for record in evaluation]
    )

    timings["transform_seconds"] = perf_counter() - stage

    stage = perf_counter()

    predictions = estimator.predict(evaluation_batch)

    timings["prediction_seconds"] = perf_counter() - stage

    stage = perf_counter()

    matrix = build_confusion_matrix(
        [record.target for record in evaluation],
        predictions,
    )

    metrics = calculate_metrics(matrix)

    timings["evaluation_seconds"] = perf_counter() - stage

    matrix_cost = {
        "fit": matrix_statistics(training_batch.matrix),
        "evaluation": matrix_statistics(evaluation_batch.matrix),
    }

    timings["total_seconds"] = perf_counter() - started

    return TrainingResult(
        config=config,
        vectorizer=vectorizer,
        estimator=estimator,
        fit_support=fit_support,
        evaluation_support=evaluation_support,
        confusion_matrix=matrix,
        metrics=metrics,
        timings=timings,
        matrix_cost=matrix_cost,
        fit_ids_sha256=fit_hash,
        evaluation_ids_sha256=evaluation_hash,
    )


def build_report(result: TrainingResult) -> dict:
    configuration = asdict(result.config)

    if isinstance(result.config, TuningConfig):
        configuration["treatment"] = result.config.treatment
        configuration["ngram_range"] = list(
            result.config.ngram_range
        )

    if isinstance(result.config, DevelopmentConfig):
        configuration["model_id"] = result.config.model_id

        if result.config.is_structural:
            vectorizer = result.vectorizer

            configuration["diagnostic_only"] = True
            configuration["selected_columns"] = list(
                vectorizer.selected_columns
            )
            configuration["method_encoding"] = "one_hot"
            configuration["method_categories_count"] = len(
                vectorizer.encoder.categories_[0]
            )
            configuration["length_unit"] = "unicode_codepoints"
            configuration["path_depth"] = "nonempty_segments"

        elif result.config.is_hybrid:
            vectorizer = result.vectorizer

            configuration["extractor_version"] = "0.3"
            configuration["ngram_range"] = [3, 3]
            configuration["text_representation"] = "R0-A"

            configuration["manual_representation"] = (
                HYBRID_REPRESENTATIONS[
                    result.config.representation_id
                ]
            )

            configuration["block_weights"] = [1.0, 1.0]
            configuration["normalization"] = "l2_per_block"

            configuration["text_features"] = (
                vectorizer.text_vectorizer.n_features
            )

            configuration["manual_features"] = (
                vectorizer.manual_vectorizer.n_features
            )

            configuration["selected_columns"] = [
                list(column)
                for column in (
                    vectorizer.manual_vectorizer.selected_columns
                )
            ]

        elif result.config.is_manual:
            configuration["extractor_version"] = "0.3"

            configuration["nominal_features"] = len(
                result.vectorizer.columns
            )

            configuration["selected_columns"] = [
                list(column)
                for column in result.vectorizer.selected_columns
            ]
        else:
            configuration["ngram_range"] = list(
                result.config.ngram_range
            )

            if result.config.is_context:
                configuration["fields"] = list(
                    result.vectorizer.fields
                )

                configuration["diagnostic_only"] = True

    return {
        "report_version": "1.0",
        "protocol": "PEI-v1.0",
        "experiment_id": result.config.experiment_id,
        "generated_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "configuration": configuration,
        "environment": {
            "python": platform.python_version(),
            "numpy": version("numpy"),
            "scipy": version("scipy"),
            "scikit_learn": version("scikit-learn"),
        },
        "traceability": {
            "fit_ids_sha256": result.fit_ids_sha256,
            "evaluation_ids_sha256": result.evaluation_ids_sha256,
            "layout_hash": result.vectorizer.layout_hash,
        },
        "support": {
            "fit": result.fit_support,
            "evaluation": result.evaluation_support,
        },
        "confusion_matrix": result.confusion_matrix.tolist(),
        "metrics": result.metrics,
        "timings": result.timings,
        "matrix_cost": result.matrix_cost,
    }


def save_report(result: TrainingResult, path: Path) -> None:
    content = json.dumps(
        build_report(result),
        ensure_ascii=False,
        indent=2,
        allow_nan=False,
    )

    # Evitamos sobrescribir evidencias experimentales.
    with path.open("x", encoding="utf-8") as file:
        file.write(content + "\n")


def run_tuning_group(
    original,
    balanced,
    groups,
    *,
    representation_id: str,
    holdout: int,
) -> tuple[TrainingResult, ...]:

    configs = tuple(
        TuningConfig(
            representation_id=representation_id,
            model_id=model,
            regularization_c=value,
            holdout=holdout,
        )
        for model in TUNING_MODELS
        for value in TUNING_REGULARIZATION
    )

    reference = configs[0]

    # Preparacion compartida del fold.
    start = perf_counter()

    fit_records, evaluation_records = split_development(
        original,
        balanced,
        groups,
        use_balanced=True,
        holdout=holdout,
    )

    fit_support = class_support(
        fit_records,
        groups,
        require_all_classes=True,
    )

    evaluation_support = class_support(
        evaluation_records,
        groups,
        require_all_classes=True,
    )

    fit_groups = {
        groups[r.sample_id]
        for r in fit_records
    }

    evaluation_groups = {
        groups[r.sample_id]
        for r in evaluation_records
    }

    if fit_groups & evaluation_groups:
        raise ValueError("Group overlap detected")

    fit_hash = fingerprint_records(fit_records)

    evaluation_hash = fingerprint_records(
        evaluation_records
    )

    fit_requests = [
        r.request for r in fit_records
    ]

    evaluation_requests = [
        r.request for r in evaluation_records
    ]

    fit_targets = [
        r.target for r in fit_records
    ]

    evaluation_targets = [
        r.target for r in evaluation_records
    ]

    preparation_seconds = perf_counter() - start

    # Un unico ajuste TF-IDF por representacion y fold.
    vectorizer = TextVectorizer(
        include_method=reference.include_method,
        ngram_range=reference.ngram_range,
    )

    start = perf_counter()

    fit_batch = vectorizer.fit_transform(
        fit_requests
    )

    vectorizer_fit_seconds = perf_counter() - start

    start = perf_counter()

    evaluation_batch = vectorizer.transform(
        evaluation_requests
    )

    transform_seconds = perf_counter() - start

    matrix_cost = {
        "fit": matrix_statistics(fit_batch.matrix),
        "evaluation": matrix_statistics(
            evaluation_batch.matrix
        ),
    }

    shared_seconds = (
        preparation_seconds
        + vectorizer_fit_seconds
        + transform_seconds
    )

    results = []

    for config in configs:
        estimator = ESTIMATORS[config.model_id](
            regularization_c=config.regularization_c
        )

        start = perf_counter()

        estimator.fit(
            fit_batch,
            fit_targets,
        )

        estimator_fit_seconds = perf_counter() - start

        start = perf_counter()

        predictions = estimator.predict(
            evaluation_batch
        )

        prediction_seconds = perf_counter() - start

        start = perf_counter()

        matrix = build_confusion_matrix(
            evaluation_targets,
            predictions,
        )

        metrics = calculate_metrics(matrix)

        evaluation_seconds = perf_counter() - start

        exclusive_seconds = (
            estimator_fit_seconds
            + prediction_seconds
            + evaluation_seconds
        )

        timings = {
            "preparation_seconds": preparation_seconds,
            "vectorizer_fit_seconds": vectorizer_fit_seconds,
            "transform_seconds": transform_seconds,
            "estimator_fit_seconds": estimator_fit_seconds,
            "prediction_seconds": prediction_seconds,
            "evaluation_seconds": evaluation_seconds,
            "shared_seconds": shared_seconds,
            "exclusive_seconds": exclusive_seconds,
            "shared_configurations": len(configs),
            "amortized_seconds": (
                shared_seconds / len(configs)
                + exclusive_seconds
            ),
            "total_seconds": (
                shared_seconds + exclusive_seconds
            ),
        }

        results.append(
            TrainingResult(
                config=config,
                vectorizer=vectorizer,
                estimator=estimator,
                fit_support=fit_support,
                evaluation_support=evaluation_support,
                confusion_matrix=matrix,
                metrics=metrics,
                timings=timings,
                matrix_cost=matrix_cost,
                fit_ids_sha256=fit_hash,
                evaluation_ids_sha256=evaluation_hash,
            )
        )

    return tuple(results)


@dataclass(frozen=True, slots=True)
class FinalTrainingConfig:
    candidate_id: str = "F03"
    representation_id: str = "R0-D"
    model_id: str = "M02"
    regularization_c: float = 1.0
    treatment: str = "balanced"
    dataset_role: str = "DS04"

    def __post_init__(self):
        if (
            self.candidate_id != "F03"
            or self.representation_id != "R0-D"
            or self.model_id != "M02"
            or type(self.regularization_c) not in (float, int)
            or self.regularization_c != 1.0
            or self.treatment != "balanced"
            or self.dataset_role != "DS04"
        ):
            raise ValueError("Unsupported final configuration")

    @property
    def include_method(self) -> bool:
        return False

    @property
    def ngram_range(self) -> tuple[int, int]:
        return (3, 3)

    @property
    def experiment_id(self) -> str:
        return "FI07-F03-R0-D-M02-balanced-C1-FULL"


@dataclass(frozen=True, slots=True)
class FinalTrainingResult:
    config: FinalTrainingConfig
    vectorizer: TextVectorizer
    estimator: BaseEstimator
    report: dict


def validate_final_partition(
    records: list[DatasetRecord],
    groups: dict[str, str],
) -> dict:
    # El mapa contiene solo grupos con rol train.
    ids = {record.sample_id for record in records}

    if not records or len(ids) != len(records):
        raise ValueError("Empty or duplicate final training records")

    if not ids.issubset(groups):
        raise ValueError("Final training records outside train role")

    return class_support(
        records, groups, require_all_classes=True
    )


def run_final_training(
    records: list[DatasetRecord],
    groups: dict[str, str],
    *,
    config: FinalTrainingConfig,
) -> FinalTrainingResult:
    if type(config) is not FinalTrainingConfig:
        raise ValueError("Invalid final configuration")

    config.__post_init__()
    support = validate_final_partition(records, groups)
    # No hay particion de evaluacion ni exclusion de folds.
    requests = [record.request for record in records]
    targets = [record.target for record in records]
    vectorizer = TextVectorizer(
        include_method=False, ngram_range=(3, 3)
    )
    estimator = ESTIMATORS[config.model_id](
        regularization_c=config.regularization_c
    )

    started = perf_counter()
    batch = vectorizer.fit_transform(requests)
    vectorization_seconds = perf_counter() - started

    started = perf_counter()
    estimator.fit(batch, targets)
    estimation_seconds = perf_counter() - started

    # Publicar solo estadisticas agregadas, nunca vocabulario o filas.
    field_features = {
        field: (
            len(item.vocabulary_) if item is not None else 0
        )
        for field, item in vectorizer.vectorizers.items()
    }
    if sum(field_features.values()) != batch.n_features:
        raise ValueError("Final feature dimension mismatch")

    return FinalTrainingResult(
        config=config,
        vectorizer=vectorizer,
        estimator=estimator,
        report={
            "experiment_id": config.experiment_id,
            "configuration": asdict(config),
            "fit_ids_sha256": fingerprint_records(records),
            "fit_support": support,
            "fit_matrix": matrix_statistics(batch.matrix),
            "field_features": field_features,
            "layout_hash": batch.layout_hash,
            "timings": {
                "vectorization_seconds": vectorization_seconds,
                "estimation_seconds": estimation_seconds,
                "fit_seconds": vectorization_seconds + estimation_seconds,
            },
            "evaluation": "NOT_PERFORMED",
        },
    )
