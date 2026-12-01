
from dataclasses import dataclass

from .contracts import HTTP_CONTRACT_VERSION, CLASS_ORDER
from .estimator import BaseEstimator
from .representation import TextVectorizer
from .training import ExperimentConfig, ESTIMATORS
from io import BytesIO
from pathlib import Path

import joblib
import hashlib
import json
import platform
import re

from dataclasses import asdict
from importlib.metadata import version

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



MANIFEST_VERSION = "1.0"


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

    return {
        "manifest_version": MANIFEST_VERSION,
        "bundle_version": bundle.bundle_version,
        "contract_version": bundle.contract_version,
        "experiment_id": bundle.experiment_id,
        "configuration": asdict(bundle.config),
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

    if manifest.get("manifest_version") != MANIFEST_VERSION:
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
