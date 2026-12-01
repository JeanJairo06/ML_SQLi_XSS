
import unittest
from dataclasses import replace

import numpy as np
from scipy.sparse import csr_matrix

from src.contracts import AttackClass
from src.estimator import (
    LinearSVMEstimator,
    LogisticRegressionEstimator,
)
from src.representation import RepresentationBatch


class TestLinearSVMEstimator(unittest.TestCase):

    estimator_class = LinearSVMEstimator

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


class TestLogisticRegressionEstimator(TestLinearSVMEstimator):

    estimator_class = LogisticRegressionEstimator
