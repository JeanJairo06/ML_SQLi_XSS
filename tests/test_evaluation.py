
import unittest

import numpy as np

from src.contracts import AttackClass, CLASS_ORDER
from src.evaluation import (
    EvaluationOutcome,
    build_confusion_matrix,
)


class TestEvaluation(unittest.TestCase):

    def test_perfect_classification(self):
        matrix = build_confusion_matrix(
            CLASS_ORDER,
            CLASS_ORDER,
        )

        expected = np.array([
            [1, 0, 0, 0, 0],
            [0, 1, 0, 0, 0],
            [0, 0, 1, 0, 0],
        ])

        np.testing.assert_array_equal(matrix, expected)

    def test_mixed_outcomes(self):
        targets = [
            AttackClass.BENIGN,
            AttackClass.BENIGN,
            AttackClass.SQLI,
            AttackClass.SQLI,
            AttackClass.XSS,
            AttackClass.XSS,
        ]

        predictions = [
            AttackClass.BENIGN,
            AttackClass.SQLI,
            AttackClass.SQLI,
            EvaluationOutcome.ABSTENTION,
            AttackClass.BENIGN,
            EvaluationOutcome.ERROR,
        ]

        matrix = build_confusion_matrix(
            targets,
            predictions,
        )

        expected = np.array([
            [1, 1, 0, 0, 0],
            [0, 1, 0, 1, 0],
            [1, 0, 0, 0, 1],
        ])

        np.testing.assert_array_equal(matrix, expected)
        self.assertEqual(matrix.sum(), len(targets))

    def test_missing_class(self):
        matrix = build_confusion_matrix(
            [AttackClass.BENIGN],
            [AttackClass.BENIGN],
        )

        self.assertEqual(matrix.shape, (3, 5))
        self.assertEqual(matrix[1:].sum(), 0)

    def test_prediction_count_mismatch(self):
        with self.assertRaises(ValueError):
            build_confusion_matrix(CLASS_ORDER, [])

    def test_empty_evaluation(self):
        with self.assertRaises(ValueError):
            build_confusion_matrix([], [])

    def test_invalid_outcomes(self):
        cases = (
            (["unknown"], [AttackClass.BENIGN]),
            ([AttackClass.BENIGN], ["unknown"]),
            ([AttackClass.BENIGN], [None]),
        )

        for targets, predictions in cases:
            with self.subTest(
                targets=targets,
                predictions=predictions,
            ):
                with self.assertRaises(ValueError):
                    build_confusion_matrix(
                        targets,
                        predictions,
                    )
