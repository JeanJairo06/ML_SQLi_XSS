
import unittest
from dataclasses import replace

import numpy as np
from scipy.sparse import csr_matrix

from src.contracts import AttackClass, CLASS_ORDER
from src.estimator import (
    LinearSVMEstimator,
    LogisticRegressionEstimator,
    PredictionBatch,
)
from src.representation import RepresentationBatch


class TestLinearSVMEstimator(unittest.TestCase):

    estimator_class = LinearSVMEstimator
    expected_model_id = "M02"
    expected_score_kind = "margin"

    def setUp(self):
        self.batch = RepresentationBatch(
            matrix=csr_matrix(
                [
                    [1, 0, 0],
                    [1, 0, 0],
                    [0, 1, 0],
                    [0, 1, 0],
                    [0, 0, 1],
                    [0, 0, 1],
                ],
                dtype=np.float32,
            ),
            representation_id="TXT-v1",
            layout_hash="a" * 64,
        )

        self.targets = [
            AttackClass.BENIGN,
            AttackClass.BENIGN,
            AttackClass.SQLI,
            AttackClass.SQLI,
            AttackClass.XSS,
            AttackClass.XSS,
        ]

    def fitted_estimator(self):
        estimator = self.estimator_class()
        estimator.fit(self.batch, self.targets)

        return estimator

    def test_fit_and_predict(self):
        estimator = self.fitted_estimator()

        self.assertEqual(
            estimator.predict(self.batch),
            tuple(self.targets),
        )

    def test_predict_before_fit(self):
        estimator = self.estimator_class()

        with self.assertRaises(ValueError):
            estimator.predict(self.batch)

    def test_target_count_mismatch(self):
        estimator = self.estimator_class()

        with self.assertRaises(ValueError):
            estimator.fit(self.batch, self.targets[:-1])

    def test_missing_training_class(self):
        estimator = self.estimator_class()

        with self.assertRaises(ValueError):
            estimator.fit(
                self.batch,
                [AttackClass.BENIGN] * 6,
            )

    def test_invalid_target(self):
        estimator = self.estimator_class()

        with self.assertRaises(ValueError):
            estimator.fit(self.batch, ["unknown"] * 6)

    def test_prevent_refitting(self):
        estimator = self.fitted_estimator()

        with self.assertRaises(ValueError):
            estimator.fit(self.batch, self.targets)

    def test_incompatible_representation(self):
        estimator = self.fitted_estimator()

        batches = (
            replace(
                self.batch,
                representation_id="OTHER-v1",
            ),
            replace(
                self.batch,
                layout_hash="b" * 64,
            ),
            replace(
                self.batch,
                matrix=csr_matrix(
                    [[1, 0]],
                    dtype=np.float32,
                ),
            ),
        )

        for batch in batches:
            with self.subTest(batch=batch):
                with self.assertRaises(ValueError):
                    estimator.predict(batch)

    def test_prediction_batch(self):
        estimator = self.fitted_estimator()
        result = estimator.predict_with_scores(self.batch)

        self.assertIsInstance(result, PredictionBatch)
        self.assertEqual(result.model_id, self.expected_model_id)
        self.assertEqual(result.score_kind, self.expected_score_kind)
        self.assertEqual(result.n_rows, 6)
        self.assertEqual(result.scores.shape, (6, 3))
        self.assertEqual(result.classes, CLASS_ORDER)
        self.assertEqual(result.predictions, tuple(self.targets))

    def test_score_semantics(self):
        estimator = self.fitted_estimator()
        result = estimator.predict_with_scores(self.batch)

        if self.expected_score_kind == "probability":
            expected = estimator.model.predict_proba(
                self.batch.matrix
            )

            self.assertTrue(np.all(result.scores >= 0))
            self.assertTrue(np.all(result.scores <= 1))

            np.testing.assert_allclose(
                result.scores.sum(axis=1),
                1.0,
                atol=1e-6,
            )
        else:
            expected = estimator.model.decision_function(
                self.batch.matrix
            )

        indexes = [
            list(estimator.model.classes_).index(label.value)
            for label in CLASS_ORDER
        ]

        np.testing.assert_allclose(
            result.scores,
            expected[:, indexes],
        )

    def test_invalid_scores(self):
        estimator = self.fitted_estimator()
        result = estimator.predict_with_scores(self.batch)

        matrices = (
            np.zeros((6, 2)),
            np.full((6, 3), np.nan),
            np.full((6, 3), np.inf),
        )

        if self.expected_score_kind == "probability":
            matrices += (
                np.full((6, 3), -0.1),
                np.full((6, 3), 1.5),
                np.zeros((6, 3)),
            )

        for scores in matrices:
            with self.subTest(scores=scores):
                with self.assertRaises(ValueError):
                    replace(result, scores=scores)

    def test_scores_before_fit(self):
        estimator = self.estimator_class()

        with self.assertRaises(ValueError):
            estimator.predict_with_scores(self.batch)

    def test_invalid_score_kind(self):
        estimator = self.fitted_estimator()
        result = estimator.predict_with_scores(self.batch)

        with self.assertRaises(ValueError):
            replace(result, score_kind="unknown")


class TestLogisticRegressionEstimator(TestLinearSVMEstimator):

    estimator_class = LogisticRegressionEstimator
    expected_model_id = "M01"
    expected_score_kind = "probability"
