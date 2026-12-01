
import json
import unittest
from unittest.mock import patch

import numpy as np

from src.contracts import AttackClass
from src.estimator import (
    LinearSVMEstimator,
    LogisticRegressionEstimator,
    PredictionBatch,
)
from src.inference import infer_http_json
from src.representation import TextVectorizer
from src.validation import parse_http_json


class TestInference(unittest.TestCase):

    def setUp(self):
        self.limits = {
            field: 100
            for field in ("method", "path", "query", "body")
        }

        self.requests = []
        self.targets = []

        for label, path in (
            (AttackClass.BENIGN, "/alpha"),
            (AttackClass.SQLI, "/beta"),
            (AttackClass.XSS, "/gamma"),
        ):
            request = parse_http_json(
                self.message(path),
                max_message_bytes=4096,
                field_limits=self.limits,
                max_request_bytes=400,
            )

            self.requests.extend([request] * 5)
            self.targets.extend([label] * 5)

        self.vectorizer = TextVectorizer()

        self.training = self.vectorizer.fit_transform(
            self.requests
        )

        self.estimator = LinearSVMEstimator()
        self.estimator.fit(self.training, self.targets)

    @staticmethod
    def message(path):
        payload = {
            "contract_version": "oe4.http.v1",
            "predictors": {
                "method": {
                    "state": "present",
                    "raw": "GET",
                },
                "path": {
                    "state": "present",
                    "raw": path,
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

        return json.dumps(payload).encode("utf-8")

    def infer(
        self,
        content,
        *,
        vectorizer=None,
        estimator=None,
        max_message_bytes=4096,
    ):
        return infer_http_json(
            content,
            vectorizer=(
                self.vectorizer
                if vectorizer is None
                else vectorizer
            ),
            estimator=(
                self.estimator
                if estimator is None
                else estimator
            ),
            field_limits=self.limits,
            max_request_bytes=400,
            max_message_bytes=max_message_bytes,
        )

    def test_valid_inference(self):
        for estimator_class in (
            LinearSVMEstimator,
            LogisticRegressionEstimator,
        ):
            with self.subTest(model=estimator_class.__name__):
                estimator = estimator_class()
                estimator.fit(self.training, self.targets)

                result = self.infer(
                    self.message("/alpha"),
                    estimator=estimator,
                )

                self.assertIsInstance(result, PredictionBatch)
                self.assertEqual(result.n_rows, 1)
                self.assertEqual(result.scores.shape, (1, 3))

                self.assertEqual(
                    result.predictions,
                    (AttackClass.BENIGN,),
                )

                expected = estimator.predict_with_scores(
                    self.vectorizer.transform(
                        [self.requests[0]]
                    )
                )

                np.testing.assert_allclose(
                    result.scores, expected.scores
                )

    def test_invalid_message_rejected(self):
        with patch.object(
            self.vectorizer, "transform"
        ) as transform:

            with self.assertRaises(ValueError):
                self.infer(b'{"predictors":')

            transform.assert_not_called()

    def test_message_limit(self):
        with self.assertRaises(ValueError):
            self.infer(
                self.message("/alpha"),
                max_message_bytes=10,
            )

    def test_unfitted_vectorizer(self):
        with self.assertRaises(ValueError):
            self.infer(
                self.message("/alpha"),
                vectorizer=TextVectorizer(),
            )

    def test_unfitted_estimator(self):
        with self.assertRaises(ValueError):
            self.infer(
                self.message("/alpha"),
                estimator=LinearSVMEstimator(),
            )

    def test_incompatible_vectorizer(self):
        vectorizer = TextVectorizer(include_method=True)
        vectorizer.fit_transform(self.requests)

        with self.assertRaises(ValueError):
            self.infer(
                self.message("/alpha"),
                vectorizer=vectorizer,
            )
