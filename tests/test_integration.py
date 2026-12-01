
import unittest

import numpy as np

from src.contracts import (
    AttackClass,
    CaptureState,
    FieldObservation,
    HttpRequest,
)
from src.estimator import (
    LinearSVMEstimator,
    LogisticRegressionEstimator,
    PredictionBatch,
)
from src.representation import TextVectorizer
from src.validation import validate_http


class TestModelIntegration(unittest.TestCase):

    def setUp(self):
        self.limits = {
            field: 8192
            for field in ("method", "path", "query", "body")
        }

        # Datos artificiales para verificar el flujo técnico.
        self.requests = []
        self.targets = []

        for label, text in (
            (AttackClass.BENIGN, "/alpha"),
            (AttackClass.SQLI, "/beta"),
            (AttackClass.XSS, "/gamma"),
        ):
            for _ in range(5):
                self.requests.append(self.make_request(text))
                self.targets.append(label)

    def make_request(self, path):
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

        return validate_http(
            request,
            field_limits=self.limits,
            max_request_bytes=32768,
        )

    def test_estimator_integration(self):
        for estimator_class in (
            LinearSVMEstimator,
            LogisticRegressionEstimator,
        ):
            with self.subTest(estimator=estimator_class.__name__):
                vectorizer = TextVectorizer()
                training = vectorizer.fit_transform(self.requests)

                estimator = estimator_class()
                estimator.fit(training, self.targets)

                evaluation = vectorizer.transform(self.requests)
                result = estimator.predict_with_scores(evaluation)

                self.assertIsInstance(result, PredictionBatch)
                self.assertEqual(result.n_rows, len(self.requests))
                self.assertEqual(result.scores.shape, (15, 3))
                self.assertEqual(
                    result.predictions, tuple(self.targets)
                )

    def test_representation_variants(self):
        for include_method in (True, False):
            with self.subTest(include_method=include_method):
                vectorizer = TextVectorizer(
                    include_method=include_method
                )

                training = vectorizer.fit_transform(self.requests)

                estimator = LinearSVMEstimator()
                estimator.fit(training, self.targets)

                evaluation = vectorizer.transform(self.requests)

                self.assertEqual(
                    training.layout_hash,
                    evaluation.layout_hash,
                )
                self.assertEqual(
                    estimator.predict(evaluation),
                    tuple(self.targets),
                )

    def test_single_request_inference(self):
        vectorizer = TextVectorizer()
        training = vectorizer.fit_transform(self.requests)

        estimator = LinearSVMEstimator()
        estimator.fit(training, self.targets)

        evaluation = vectorizer.transform(
            [self.make_request("/alpha")]
        )

        result = estimator.predict_with_scores(evaluation)

        self.assertEqual(result.n_rows, 1)
        self.assertEqual(result.scores.shape, (1, 3))

    def test_vocabulary_remains_fixed(self):
        vectorizer = TextVectorizer()
        training = vectorizer.fit_transform(self.requests)

        vocabulary = dict(
            vectorizer.vectorizers["path"].vocabulary_
        )
        idf = vectorizer.vectorizers["path"].idf_.copy()

        evaluation = vectorizer.transform(
            [self.make_request("/delta")]
        )

        self.assertEqual(
            vocabulary,
            vectorizer.vectorizers["path"].vocabulary_,
        )

        np.testing.assert_array_equal(
            idf,
            vectorizer.vectorizers["path"].idf_,
        )

        self.assertEqual(
            training.layout_hash,
            evaluation.layout_hash,
        )

        self.assertEqual(
            training.n_features,
            evaluation.n_features,
        )
