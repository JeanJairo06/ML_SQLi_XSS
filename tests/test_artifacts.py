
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
