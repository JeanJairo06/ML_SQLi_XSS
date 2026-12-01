
import unittest
from dataclasses import replace

from src.artifacts import ModelBundle
from src.contracts import (
    AttackClass,
    CaptureState,
    FieldObservation,
    HttpRequest,
    HTTP_CONTRACT_VERSION,
)
from src.estimator import (
    LinearSVMEstimator,
    LogisticRegressionEstimator,
)
from src.representation import TextVectorizer
from src.training import ExperimentConfig
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src.artifacts import save_bundle
import hashlib
import json

from src.artifacts import (
    save_bundle_with_manifest,
    verify_bundle_bytes,
)

from src.artifacts import load_bundle
import numpy as np

from src.inference import infer_http_json

class TestModelBundle(unittest.TestCase):

    def setUp(self):
        self.requests = []
        self.targets = []

        for label, path in (
            (AttackClass.BENIGN, "/alpha"),
            (AttackClass.SQLI, "/beta"),
            (AttackClass.XSS, "/gamma"),
        ):
            request = HttpRequest(
                method=FieldObservation(
                    CaptureState.PRESENT, "GET"
                ),
                path=FieldObservation(
                    CaptureState.PRESENT, path
                ),
                query=FieldObservation(
                    CaptureState.EMPTY, ""
                ),
                body=FieldObservation(
                    CaptureState.ABSENT, None
                ),
            )

            self.requests.extend([request] * 5)
            self.targets.extend([label] * 5)

        self.vectorizer = TextVectorizer()

        self.training = self.vectorizer.fit_transform(
            self.requests
        )

        self.estimator = LinearSVMEstimator()
        self.estimator.fit(self.training, self.targets)

        self.bundle = ModelBundle(
            config=ExperimentConfig(
                "M02", "R0-D", "original"
            ),
            vectorizer=self.vectorizer,
            estimator=self.estimator,
        )

    def test_valid_bundle(self):
        self.bundle.validate()

        self.assertEqual(self.bundle.model_id, "M02")
        self.assertEqual(self.bundle.bundle_version, "1.0")

        self.assertEqual(
            self.bundle.contract_version,
            HTTP_CONTRACT_VERSION,
        )

        self.assertEqual(
            self.bundle.experiment_id,
            "FI03-M02-R0-D-original-B0",
        )

        estimator = LogisticRegressionEstimator()
        estimator.fit(self.training, self.targets)

        bundle = ModelBundle(
            config=ExperimentConfig(
                "M01", "R0-D", "original"
            ),
            vectorizer=self.vectorizer,
            estimator=estimator,
        )

        self.assertEqual(bundle.model_id, "M01")

    def test_unfitted_components(self):
        with self.assertRaises(ValueError):
            replace(
                self.bundle,
                vectorizer=TextVectorizer(),
            )

        with self.assertRaises(ValueError):
            replace(
                self.bundle,
                estimator=LinearSVMEstimator(),
            )

    def test_invalid_model(self):
        with self.assertRaises(ValueError):
            replace(
                self.bundle,
                config=ExperimentConfig(
                    "M01", "R0-D", "original"
                ),
            )

    def test_invalid_representation_variant(self):
        with self.assertRaises(ValueError):
            replace(
                self.bundle,
                config=ExperimentConfig(
                    "M02", "R0-A", "original"
                ),
            )

    def test_incompatible_layout(self):
        requests = [
            replace(
                request,
                path=FieldObservation(
                    CaptureState.PRESENT, "/other"
                ),
            )
            for request in self.requests
        ]

        vectorizer = TextVectorizer()
        vectorizer.fit_transform(requests)

        with self.assertRaises(ValueError):
            replace(
                self.bundle,
                vectorizer=vectorizer,
            )

    def test_invalid_versions(self):
        with self.assertRaises(ValueError):
            replace(
                self.bundle,
                bundle_version="unknown",
            )

        with self.assertRaises(ValueError):
            replace(
                self.bundle,
                contract_version="unknown",
            )


    def test_same_vocabulary_different_idf(self):
        vectorizer = TextVectorizer()

        requests = self.requests + [self.requests[0]] * 5
        vectorizer.fit_transform(requests)

        original = self.vectorizer.vectorizers["path"]
        alternative = vectorizer.vectorizers["path"]

        self.assertEqual(
            original.vocabulary_,
            alternative.vocabulary_,
        )

        self.assertEqual(
            self.vectorizer.n_features,
            vectorizer.n_features,
        )

        self.assertNotEqual(
            self.vectorizer.layout_hash,
            vectorizer.layout_hash,
        )

        with self.assertRaises(ValueError):
            replace(
                self.bundle,
                vectorizer=vectorizer,
            )

    def test_modified_idf_rejected(self):
        vectorizer = self.vectorizer.vectorizers["path"]

        vectorizer.idf_ = vectorizer.idf_.copy() + 0.25

        with self.assertRaises(ValueError):
            self.bundle.validate()

    def test_fitted_state_validation(self):
        self.vectorizer.validate_fitted_state()

        with self.assertRaises(ValueError):
            TextVectorizer().validate_fitted_state()


    def test_save_bundle(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.joblib"

            save_bundle(self.bundle, path)

            self.assertTrue(path.is_file())
            self.assertGreater(path.stat().st_size, 0)

    def test_prevent_bundle_overwrite(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.joblib"

            save_bundle(self.bundle, path)
            original = path.read_bytes()

            with self.assertRaises(FileExistsError):
                save_bundle(self.bundle, path)

            self.assertEqual(path.read_bytes(), original)

    def test_invalid_bundle_not_saved(self):
        vectorizer = self.vectorizer.vectorizers["path"]
        vectorizer.idf_ = vectorizer.idf_.copy() + 0.25

        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.joblib"

            with self.assertRaises(ValueError):
                save_bundle(self.bundle, path)

            self.assertFalse(path.exists())

    def test_serialization_failure(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.joblib"

            with patch(
                "src.artifacts.joblib.dump",
                side_effect=RuntimeError("Serialization failed"),
            ):
                with self.assertRaises(RuntimeError):
                    save_bundle(self.bundle, path)

            self.assertFalse(path.exists())


    def test_manifest_generation(self):
        with TemporaryDirectory() as directory:
            directory = Path(directory)

            manifest = save_bundle_with_manifest(
                self.bundle, directory
            )

            content = (
                directory / "model.joblib"
            ).read_bytes()

            stored = json.loads(
                (directory / "manifest.json").read_text(
                    encoding="utf-8"
                )
            )

            self.assertEqual(stored, manifest)

            self.assertEqual(
                manifest["artifact"]["sha256"],
                hashlib.sha256(content).hexdigest(),
            )

            self.assertEqual(
                manifest["artifact"]["bytes"],
                len(content),
            )

            self.assertEqual(
                manifest["experiment_id"],
                self.bundle.experiment_id,
            )

            verify_bundle_bytes(content, manifest)

    def test_modified_artifact_rejected(self):
        with TemporaryDirectory() as directory:
            directory = Path(directory)

            manifest = save_bundle_with_manifest(
                self.bundle, directory
            )

            content = (
                directory / "model.joblib"
            ).read_bytes()

            modified = (
                bytes([content[0] ^ 1]) + content[1:]
            )

            with self.assertRaisesRegex(
                ValueError, "integrity mismatch"
            ):
                verify_bundle_bytes(modified, manifest)

    def test_truncated_artifact_rejected(self):
        with TemporaryDirectory() as directory:
            directory = Path(directory)

            manifest = save_bundle_with_manifest(
                self.bundle, directory
            )

            content = (
                directory / "model.joblib"
            ).read_bytes()

            with self.assertRaisesRegex(
                ValueError, "size mismatch"
            ):
                verify_bundle_bytes(
                    content[:-1], manifest
                )

    def test_invalid_manifest_rejected(self):
        with TemporaryDirectory() as directory:
            directory = Path(directory)

            manifest = save_bundle_with_manifest(
                self.bundle, directory
            )

            content = (
                directory / "model.joblib"
            ).read_bytes()

            manifest["artifact"]["sha256"] = "invalid"

            with self.assertRaises(ValueError):
                verify_bundle_bytes(content, manifest)

    def test_manifest_overwrite_rejected(self):
        with TemporaryDirectory() as directory:
            directory = Path(directory)

            save_bundle_with_manifest(
                self.bundle, directory
            )

            model_path = directory / "model.joblib"
            manifest_path = directory / "manifest.json"

            original_model = model_path.read_bytes()
            original_manifest = manifest_path.read_bytes()

            with self.assertRaises(FileExistsError):
                save_bundle_with_manifest(
                    self.bundle, directory
                )

            self.assertEqual(
                model_path.read_bytes(),
                original_model,
            )

            self.assertEqual(
                manifest_path.read_bytes(),
                original_manifest,
            )

    def test_manifest_conflict_cleanup(self):
        with TemporaryDirectory() as directory:
            directory = Path(directory)

            manifest_path = directory / "manifest.json"
            manifest_path.write_bytes(b"existing")

            with self.assertRaises(FileExistsError):
                save_bundle_with_manifest(
                    self.bundle, directory
                )

            self.assertFalse(
                (directory / "model.joblib").exists()
            )

            self.assertEqual(
                manifest_path.read_bytes(),
                b"existing",
            )


    def save_test_bundle(self, directory):
        save_bundle_with_manifest(
            self.bundle, directory
        )

        return hashlib.sha256(
            (directory / "manifest.json").read_bytes()
        ).hexdigest()

    def test_load_trusted_bundle(self):
        with TemporaryDirectory() as directory:
            directory = Path(directory)

            digest = self.save_test_bundle(directory)

            bundle = load_bundle(
                directory,
                expected_manifest_sha256=digest,
            )

            self.assertIsInstance(bundle, ModelBundle)
            self.assertEqual(bundle.config, self.bundle.config)
            self.assertEqual(bundle.model_id, "M02")

            self.assertEqual(
                bundle.vectorizer.layout_hash,
                self.vectorizer.layout_hash,
            )

            bundle.validate()

    def test_invalid_manifest_digest(self):
        with TemporaryDirectory() as directory:
            directory = Path(directory)

            self.save_test_bundle(directory)

            for digest in ("invalid", "0" * 64):
                with self.subTest(digest=digest):
                    with patch(
                        "src.artifacts.joblib.load"
                    ) as loader:

                        with self.assertRaises(ValueError):
                            load_bundle(
                                directory,
                                expected_manifest_sha256=digest,
                            )

                        loader.assert_not_called()

    def test_modified_manifest_rejected(self):
        with TemporaryDirectory() as directory:
            directory = Path(directory)

            digest = self.save_test_bundle(directory)

            path = directory / "manifest.json"
            path.write_bytes(path.read_bytes() + b" ")

            with patch(
                "src.artifacts.joblib.load"
            ) as loader:

                with self.assertRaisesRegex(
                    ValueError, "Manifest integrity mismatch"
                ):
                    load_bundle(
                        directory,
                        expected_manifest_sha256=digest,
                    )

                loader.assert_not_called()

    def test_incompatible_manifest_rejected(self):
        with TemporaryDirectory() as directory:
            directory = Path(directory)

            manifest = save_bundle_with_manifest(
                self.bundle, directory
            )

            manifest["environment"]["python"] = "0.0.0"

            content = json.dumps(manifest).encode("utf-8")

            (directory / "manifest.json").write_bytes(content)

            digest = hashlib.sha256(content).hexdigest()

            with patch(
                "src.artifacts.joblib.load"
            ) as loader:

                with self.assertRaisesRegex(
                    ValueError, "Environment version mismatch"
                ):
                    load_bundle(
                        directory,
                        expected_manifest_sha256=digest,
                    )

                loader.assert_not_called()

    def test_modified_model_before_load(self):
        with TemporaryDirectory() as directory:
            directory = Path(directory)

            digest = self.save_test_bundle(directory)

            path = directory / "model.joblib"
            content = path.read_bytes()

            path.write_bytes(
                bytes([content[0] ^ 1]) + content[1:]
            )

            with patch(
                "src.artifacts.joblib.load"
            ) as loader:

                with self.assertRaisesRegex(
                    ValueError, "Artifact integrity mismatch"
                ):
                    load_bundle(
                        directory,
                        expected_manifest_sha256=digest,
                    )

                loader.assert_not_called()

    def test_invalid_loaded_type(self):
        with TemporaryDirectory() as directory:
            directory = Path(directory)

            digest = self.save_test_bundle(directory)

            with patch(
                "src.artifacts.joblib.load",
                return_value=object(),
            ):
                with self.assertRaisesRegex(
                    ValueError, "Invalid loaded bundle"
                ):
                    load_bundle(
                        directory,
                        expected_manifest_sha256=digest,
                    )

    def test_loaded_bundle_metadata_mismatch(self):
        with TemporaryDirectory() as directory:
            directory = Path(directory)

            manifest = save_bundle_with_manifest(
                self.bundle, directory
            )

            manifest["representation"]["n_features"] += 1

            content = json.dumps(manifest).encode("utf-8")

            (directory / "manifest.json").write_bytes(content)

            digest = hashlib.sha256(content).hexdigest()

            with self.assertRaisesRegex(
                ValueError, "Bundle metadata mismatch"
            ):
                load_bundle(
                    directory,
                    expected_manifest_sha256=digest,
                )


    def roundtrip_bundle(self, bundle):
        with TemporaryDirectory() as directory:
            directory = Path(directory)

            save_bundle_with_manifest(bundle, directory)

            digest = hashlib.sha256(
                (directory / "manifest.json").read_bytes()
            ).hexdigest()

            return load_bundle(
                directory,
                expected_manifest_sha256=digest,
            )

    def test_representation_roundtrip(self):
        for include_method in (True, False):
            with self.subTest(method=include_method):
                vectorizer = TextVectorizer(
                    include_method=include_method
                )

                training = vectorizer.fit_transform(
                    self.requests
                )

                estimator = LinearSVMEstimator()
                estimator.fit(training, self.targets)

                bundle = ModelBundle(
                    config=ExperimentConfig(
                        "M02",
                        "R0-A" if include_method else "R0-D",
                        "original",
                    ),
                    vectorizer=vectorizer,
                    estimator=estimator,
                )

                restored = self.roundtrip_bundle(bundle)

                original = bundle.vectorizer.transform(
                    self.requests
                )

                recovered = restored.vectorizer.transform(
                    self.requests
                )

                self.assertEqual(
                    original.layout_hash,
                    recovered.layout_hash,
                )

                np.testing.assert_array_equal(
                    original.matrix.toarray(),
                    recovered.matrix.toarray(),
                )

    def test_prediction_roundtrip(self):
        for model_id, estimator_class in (
            ("M01", LogisticRegressionEstimator),
            ("M02", LinearSVMEstimator),
        ):
            with self.subTest(model=model_id):
                estimator = estimator_class()
                estimator.fit(self.training, self.targets)

                bundle = ModelBundle(
                    config=ExperimentConfig(
                        model_id, "R0-D", "original"
                    ),
                    vectorizer=self.vectorizer,
                    estimator=estimator,
                )

                restored = self.roundtrip_bundle(bundle)

                original = bundle.estimator.predict_with_scores(
                    bundle.vectorizer.transform(self.requests)
                )

                recovered = restored.estimator.predict_with_scores(
                    restored.vectorizer.transform(self.requests)
                )

                self.assertEqual(
                    original.predictions,
                    recovered.predictions,
                )

                self.assertEqual(
                    original.score_kind,
                    recovered.score_kind,
                )

                self.assertEqual(
                    original.classes,
                    recovered.classes,
                )

                np.testing.assert_allclose(
                    original.scores,
                    recovered.scores,
                    rtol=0,
                    atol=1e-12,
                )

    def test_inference_roundtrip(self):
        restored = self.roundtrip_bundle(self.bundle)

        payload = {
            "contract_version": HTTP_CONTRACT_VERSION,
            "predictors": {
                "method": {
                    "state": "present",
                    "raw": "GET",
                },
                "path": {
                    "state": "present",
                    "raw": "/alpha",
                },
                "query": {
                    "state": "empty",
                    "raw": "",
                },
                "body": {
                    "state": "absent",
                    "raw": None,
                },
            },
        }

        content = json.dumps(payload).encode("utf-8")

        def infer(bundle):
            return infer_http_json(
                content,
                vectorizer=bundle.vectorizer,
                estimator=bundle.estimator,
                field_limits={
                    field: 100
                    for field in (
                        "method", "path", "query", "body"
                    )
                },
                max_request_bytes=400,
                max_message_bytes=4096,
            )

        original = infer(self.bundle)
        recovered = infer(restored)

        self.assertEqual(
            original.predictions,
            recovered.predictions,
        )

        np.testing.assert_allclose(
            original.scores,
            recovered.scores,
            rtol=0,
            atol=1e-12,
        )
