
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
