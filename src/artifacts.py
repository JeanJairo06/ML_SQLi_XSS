
from dataclasses import dataclass

from .contracts import HTTP_CONTRACT_VERSION, CLASS_ORDER
from .estimator import BaseEstimator
from .representation import TextVectorizer
from .training import (
    ExperimentConfig,
    TuningConfig,
    FinalTrainingConfig,
    ESTIMATORS,
)
from io import BytesIO
from pathlib import Path

import joblib
import hashlib
import json
import platform
import re
from .validation import decode_json

from dataclasses import asdict
from importlib.metadata import version

BUNDLE_VERSION = "1.0"
TUNING_BUNDLE_VERSION = "1.1"
FINAL_BUNDLE_VERSION = "1.2"


@dataclass(frozen=True, slots=True)
class ModelBundle:
    config: ExperimentConfig | TuningConfig | FinalTrainingConfig
    vectorizer: TextVectorizer
    estimator: BaseEstimator
    bundle_version: str = BUNDLE_VERSION
    contract_version: str = HTTP_CONTRACT_VERSION

    def __post_init__(self):
        self.validate()

    def validate(self) -> None:

        if self.bundle_version not in (
            BUNDLE_VERSION,
            TUNING_BUNDLE_VERSION,
            FINAL_BUNDLE_VERSION,
        ):
            raise ValueError("Unsupported bundle version")

        if self.contract_version != HTTP_CONTRACT_VERSION:
            raise ValueError("Unsupported HTTP contract")

        if not isinstance(
            self.config,
            (ExperimentConfig, TuningConfig, FinalTrainingConfig),
        ):
            raise ValueError("Invalid experiment configuration")

        is_tuning = isinstance(self.config, TuningConfig)

        is_final = isinstance(self.config, FinalTrainingConfig)

        expected_version = (
            FINAL_BUNDLE_VERSION if is_final
            else TUNING_BUNDLE_VERSION if is_tuning
            else BUNDLE_VERSION
        )

        if self.bundle_version != expected_version:
            raise ValueError("Bundle configuration version mismatch")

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

        # Verificar la regularizacion declarada y efectiva.
        expected_c = (
            self.config.regularization_c
            if is_tuning or is_final
            else 1.0
        )

        declared_c = getattr(
            self.estimator,
            "regularization_c",
            None if is_tuning or is_final else 1.0,
        )

        effective_c = self.estimator.model.get_params().get("C")

        for value in (declared_c, effective_c):
            if (
                type(value) not in (int, float)
                or value != expected_c
            ):
                raise ValueError(
                    "Estimator regularization mismatch"
                )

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

        # La configuracion definitiva exige exactamente R0-D.
        if is_final:
            self.config.__post_init__()
            if self.vectorizer.fields != ("path", "query", "body"):
                raise ValueError("Invalid final field projection")
            if tuple(self.vectorizer.vectorizers) != self.vectorizer.fields:
                raise ValueError("Invalid final field layout")

            for field, item in self.vectorizer.vectorizers.items():
                if item is None:
                    continue
                expected = self.vectorizer._create_vectorizer(field)
                if item.get_params() != expected.get_params():
                    raise ValueError("Invalid final TF-IDF parameters")

            if (
                self.estimator.model.get_params()
                != self.estimator._create_model().get_params()
            ):
                raise ValueError("Invalid final estimator parameters")

    @property
    def model_id(self) -> str:
        return self.config.model_id

    @property
    def experiment_id(self) -> str:
        return self.config.experiment_id



MANIFEST_VERSION = "1.0"
TUNING_MANIFEST_VERSION = "1.1"
FINAL_MANIFEST_VERSION = "1.2"


def _serialize_bundle(bundle: ModelBundle) -> bytes:
    if not isinstance(bundle, ModelBundle):
        raise ValueError("Invalid model bundle")

    bundle.validate()

    with BytesIO() as buffer:
        joblib.dump(bundle, buffer, compress=3)
        return buffer.getvalue()


def _write_new_file(path: Path, content: bytes) -> None:
    created = False

    try:
        with path.open("xb") as file:
            created = True
            file.write(content)

    except OSError:
        if created:
            path.unlink(missing_ok=True)

        raise


def save_bundle(bundle: ModelBundle, path: Path) -> None:
    content = _serialize_bundle(bundle)
    _write_new_file(path, content)


def _build_manifest(
    bundle: ModelBundle,
    content: bytes,
) -> dict:

    is_tuning = isinstance(bundle.config, TuningConfig)
    is_final = isinstance(bundle.config, FinalTrainingConfig)
    configuration = asdict(bundle.config)
    if is_tuning:
        configuration["treatment"] = bundle.config.treatment

    return {
        "manifest_version": (
            FINAL_MANIFEST_VERSION if is_final
            else TUNING_MANIFEST_VERSION if is_tuning
            else MANIFEST_VERSION
        ),
        "bundle_version": bundle.bundle_version,
        "contract_version": bundle.contract_version,
        "experiment_id": bundle.experiment_id,
        "configuration": configuration,
        "representation": {
            "id": bundle.estimator.representation_id,
            "layout_hash": bundle.vectorizer.layout_hash,
            "n_features": bundle.vectorizer.n_features,
        },
        "classes": [
            label.value for label in CLASS_ORDER
        ],
        "environment": {
            "python": platform.python_version(),
            "numpy": version("numpy"),
            "scipy": version("scipy"),
            "scikit_learn": version("scikit-learn"),
            "joblib": version("joblib"),
        },
        "artifact": {
            "filename": "model.joblib",
            "bytes": len(content),
            "sha256": hashlib.sha256(content).hexdigest(),
        },
    }


def save_bundle_with_manifest(
    bundle: ModelBundle,
    directory: Path,
) -> dict:

    content = _serialize_bundle(bundle)
    manifest = _build_manifest(bundle, content)

    manifest_content = (
        json.dumps(
            manifest,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ) + "\n"
    ).encode("utf-8")

    model_path = directory / "model.joblib"
    manifest_path = directory / "manifest.json"

    _write_new_file(model_path, content)

    try:
        _write_new_file(manifest_path, manifest_content)

    except OSError:
        model_path.unlink(missing_ok=True)
        raise

    return manifest


def verify_bundle_bytes(
    content: bytes,
    manifest: dict,
) -> None:

    if not isinstance(content, bytes):
        raise ValueError("Invalid artifact content")

    if not isinstance(manifest, dict):
        raise ValueError("Invalid manifest")

    if manifest.get("manifest_version") not in (
        MANIFEST_VERSION,
        TUNING_MANIFEST_VERSION,
        FINAL_MANIFEST_VERSION,
    ):
        raise ValueError("Unsupported manifest version")

    artifact = manifest.get("artifact")

    if not isinstance(artifact, dict):
        raise ValueError("Invalid artifact metadata")

    if artifact.get("filename") != "model.joblib":
        raise ValueError("Invalid artifact filename")

    expected_size = artifact.get("bytes")
    expected_hash = artifact.get("sha256")

    if type(expected_size) is not int or expected_size <= 0:
        raise ValueError("Invalid artifact size")

    if not isinstance(expected_hash, str):
        raise ValueError("Invalid artifact hash")

    if not re.fullmatch(r"[0-9a-f]{64}", expected_hash):
        raise ValueError("Invalid artifact hash")

    if len(content) != expected_size:
        raise ValueError("Artifact size mismatch")

    actual_hash = hashlib.sha256(content).hexdigest()

    if actual_hash != expected_hash:
        raise ValueError("Artifact integrity mismatch")



def validate_manifest(manifest: dict) -> None:

    if not isinstance(manifest, dict):
        raise ValueError("Invalid manifest")

    manifest_version = manifest.get("manifest_version")
    bundle_version = manifest.get("bundle_version")

    if manifest_version not in (
        MANIFEST_VERSION,
        TUNING_MANIFEST_VERSION,
        FINAL_MANIFEST_VERSION,
    ):
        raise ValueError("Unsupported manifest version")

    expected_bundle_version = (
        FINAL_BUNDLE_VERSION if manifest_version == FINAL_MANIFEST_VERSION
        else TUNING_BUNDLE_VERSION if manifest_version == TUNING_MANIFEST_VERSION
        else BUNDLE_VERSION
    )

    if bundle_version != expected_bundle_version:
        raise ValueError("Unsupported bundle version")

    if manifest.get("contract_version") != HTTP_CONTRACT_VERSION:
        raise ValueError("Unsupported HTTP contract")

    configuration = manifest.get("configuration")

    if not isinstance(configuration, dict):
        raise ValueError("Invalid experiment configuration")

    expected_fields = {
        "model_id",
        "representation_id",
        "treatment",
        "holdout",
    }

    is_tuning = manifest_version == TUNING_MANIFEST_VERSION
    is_final = manifest_version == FINAL_MANIFEST_VERSION

    if is_tuning:
        expected_fields.add("regularization_c")
    if is_final:
        expected_fields = {
            "candidate_id", "representation_id", "model_id",
            "regularization_c", "treatment", "dataset_role",
        }

    if set(configuration) != expected_fields:
        raise ValueError("Invalid configuration fields")

    for field in (
        "model_id",
        "representation_id",
        "treatment",
    ):
        if not isinstance(configuration[field], str):
            raise ValueError("Invalid configuration value")

    if is_final:
        config = FinalTrainingConfig(**configuration)

    elif is_tuning:

        if configuration["treatment"] != "balanced":
            raise ValueError("Invalid tuning treatment")

        config = TuningConfig(
            representation_id=configuration["representation_id"],
            model_id=configuration["model_id"],
            regularization_c=configuration["regularization_c"],
            holdout=configuration["holdout"],
        )

    else:
        config = ExperimentConfig(**configuration)

    if manifest.get("experiment_id") != config.experiment_id:
        raise ValueError("Experiment ID mismatch")

    representation = manifest.get("representation")

    if not isinstance(representation, dict):
        raise ValueError("Invalid representation metadata")

    if representation.get("id") != "TXT-v1":
        raise ValueError("Unsupported representation")

    layout_hash = representation.get("layout_hash")

    if not isinstance(layout_hash, str):
        raise ValueError("Invalid layout hash")

    if not re.fullmatch(r"[0-9a-f]{64}", layout_hash):
        raise ValueError("Invalid layout hash")

    features = representation.get("n_features")

    if type(features) is not int or features <= 0:
        raise ValueError("Invalid representation dimensions")

    if manifest.get("classes") != [
        label.value for label in CLASS_ORDER
    ]:
        raise ValueError("Class order mismatch")

    expected_environment = {
        "python": platform.python_version(),
        "numpy": version("numpy"),
        "scipy": version("scipy"),
        "scikit_learn": version("scikit-learn"),
        "joblib": version("joblib"),
    }

    if manifest.get("environment") != expected_environment:
        raise ValueError("Environment version mismatch")


def load_bundle(
    directory: Path,
    *,
    expected_manifest_sha256: str,
) -> ModelBundle:

    # La huella debe proceder de una fuente confiable.
    if not isinstance(expected_manifest_sha256, str):
        raise ValueError("Invalid trusted manifest hash")

    if not re.fullmatch(
        r"[0-9a-f]{64}", expected_manifest_sha256
    ):
        raise ValueError("Invalid trusted manifest hash")

    manifest_content = (
        directory / "manifest.json"
    ).read_bytes()

    actual_manifest_hash = hashlib.sha256(
        manifest_content
    ).hexdigest()

    if actual_manifest_hash != expected_manifest_sha256:
        raise ValueError("Manifest integrity mismatch")

    manifest = decode_json(manifest_content)

    validate_manifest(manifest)

    content = (
        directory / "model.joblib"
    ).read_bytes()

    verify_bundle_bytes(content, manifest)

    # Deserializamos exactamente los bytes verificados.
    with BytesIO(content) as buffer:
        bundle = joblib.load(buffer)

    if not isinstance(bundle, ModelBundle):
        raise ValueError("Invalid loaded bundle")

    bundle.validate()

    expected_manifest = _build_manifest(bundle, content)

    if expected_manifest != manifest:
        raise ValueError("Bundle metadata mismatch")

    return bundle
