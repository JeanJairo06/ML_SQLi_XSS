
import hashlib
import json
import tempfile
import unittest

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np

from src.contracts import (
    CLASS_ORDER,
    CaptureState,
    FieldObservation,
    HttpRequest,
)

from src.training import (
    ExperimentConfig,
    TuningConfig,
    ESTIMATORS,
)

from src.representation import TextVectorizer

from src.artifacts import (
    ModelBundle,
    TUNING_BUNDLE_VERSION,
    save_bundle_with_manifest,
    validate_manifest,
    load_bundle,
)


class TestTuningArtifacts(unittest.TestCase):

    def setUp(self):
        self.requests = []
        self.targets = []

        # Datos sinteticos para las tres clases.
        for target, path in zip(
            CLASS_ORDER,
            ("/alpha", "/bravo", "/charlie"),
        ):
            for _ in range(6):
                self.requests.append(
                    HttpRequest(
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
                )

                self.targets.append(target)

    def make_bundle(
        self,
        representation="R0-A",
        model="M02",
        value=1.0,
    ):
        config = TuningConfig(
            representation_id=representation,
            model_id=model,
            regularization_c=value,
            holdout=0,
        )

        vectorizer = TextVectorizer(
            include_method=config.include_method,
            ngram_range=config.ngram_range,
        )

        batch = vectorizer.fit_transform(
            self.requests
        )

        estimator = ESTIMATORS[model](
            regularization_c=value
        )

        estimator.fit(batch, self.targets)

        return ModelBundle(
            config=config,
            vectorizer=vectorizer,
            estimator=estimator,
            bundle_version=TUNING_BUNDLE_VERSION,
        )

    def manifest_hash(self, directory):
        return hashlib.sha256(
            (directory / "manifest.json").read_bytes()
        ).hexdigest()

    def test_candidate_roundtrip(self):

        candidates = (
            ("R0-A", "M02", 1.0),
            ("R0-A", "M01", 10.0),
            ("R0-D", "M02", 1.0),
        )

        for representation, model, value in candidates:

            with self.subTest(
                representation=representation,
                model=model,
                regularization=value,
            ):
                bundle = self.make_bundle(
                    representation, model, value
                )

                with tempfile.TemporaryDirectory() as tmp:
                    directory = Path(tmp)

                    manifest = save_bundle_with_manifest(
                        bundle, directory
                    )

                    loaded = load_bundle(
                        directory,
                        expected_manifest_sha256=(
                            self.manifest_hash(directory)
                        ),
                    )

                    self.assertEqual(
                        loaded.config, bundle.config
                    )

                    self.assertEqual(
                        manifest["manifest_version"], "1.1"
                    )

                    self.assertEqual(
                        manifest["configuration"][
                            "regularization_c"
                        ],
                        value,
                    )

                    self.assertEqual(
                        manifest["configuration"]["treatment"],
                        "balanced",
                    )

                    self.assertEqual(
                        loaded.vectorizer.layout_hash,
                        bundle.vectorizer.layout_hash,
                    )

                    original_batch = (
                        bundle.vectorizer.transform(
                            self.requests
                        )
                    )

                    loaded_batch = (
                        loaded.vectorizer.transform(
                            self.requests
                        )
                    )

                    original = (
                        bundle.estimator.predict_with_scores(
                            original_batch
                        )
                    )

                    restored = (
                        loaded.estimator.predict_with_scores(
                            loaded_batch
                        )
                    )

                    self.assertEqual(
                        original.predictions,
                        restored.predictions,
                    )

                    np.testing.assert_allclose(
                        original.scores,
                        restored.scores,
                        rtol=0,
                        atol=0,
                    )

    def test_configuration_version_mismatch(self):
        bundle = self.make_bundle()

        with self.assertRaises(ValueError):
            replace(bundle, bundle_version="1.0")

    def test_declared_regularization_mismatch(self):
        bundle = self.make_bundle()

        bundle.estimator.regularization_c = 10.0

        with self.assertRaises(ValueError):
            bundle.validate()

    def test_effective_regularization_mismatch(self):
        bundle = self.make_bundle()

        bundle.estimator.model.set_params(C=10.0)

        with self.assertRaises(ValueError):
            bundle.validate()

    def test_invalid_manifest_configuration(self):
        bundle = self.make_bundle()

        with tempfile.TemporaryDirectory() as tmp:
            manifest = save_bundle_with_manifest(
                bundle, Path(tmp)
            )

            cases = (
                ("regularization_c", 0),
                ("regularization_c", True),
                ("regularization_c", 0.5),
                ("regularization_c", "1.0"),
                ("treatment", "original"),
                ("holdout", 5),
                ("model_id", "M03"),
                ("representation_id", "R1-A"),
            )

            for field, value in cases:
                with self.subTest(field=field, value=value):
                    modified = deepcopy(manifest)

                    modified["configuration"][field] = value

                    with self.assertRaises(ValueError):
                        validate_manifest(modified)

    def test_manifest_version_mismatch(self):
        bundle = self.make_bundle()

        with tempfile.TemporaryDirectory() as tmp:
            manifest = save_bundle_with_manifest(
                bundle, Path(tmp)
            )

            manifest["bundle_version"] = "1.0"

            with self.assertRaises(ValueError):
                validate_manifest(manifest)

    def test_manifest_bundle_metadata_mismatch(self):
        bundle = self.make_bundle()

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)

            manifest = save_bundle_with_manifest(
                bundle, directory
            )

            modified_config = replace(
                bundle.config,
                regularization_c=10.0,
            )

            manifest["configuration"][
                "regularization_c"
            ] = 10.0

            manifest["experiment_id"] = (
                modified_config.experiment_id
            )

            # Simular un manifiesto inconsistente
            # con el artefacto original.
            (directory / "manifest.json").write_text(
                json.dumps(manifest),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(
                ValueError,
                "Bundle metadata mismatch",
            ):
                load_bundle(
                    directory,
                    expected_manifest_sha256=(
                        self.manifest_hash(directory)
                    ),
                )

    def test_pilot_manifest_compatibility(self):
        tuning = self.make_bundle()

        config = ExperimentConfig(
            model_id="M02",
            representation_id="R0-A",
            treatment="balanced",
            holdout=0,
        )

        bundle = ModelBundle(
            config=config,
            vectorizer=tuning.vectorizer,
            estimator=tuning.estimator,
        )

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)

            manifest = save_bundle_with_manifest(
                bundle, directory
            )

            self.assertEqual(
                manifest["manifest_version"], "1.0"
            )

            self.assertEqual(
                manifest["bundle_version"], "1.0"
            )

            self.assertNotIn(
                "regularization_c",
                manifest["configuration"],
            )

            loaded = load_bundle(
                directory,
                expected_manifest_sha256=(
                    self.manifest_hash(directory)
                ),
            )

            self.assertEqual(loaded.config, config)
