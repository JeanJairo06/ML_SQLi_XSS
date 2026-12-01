
import unittest

import numpy as np

from src.contracts import AttackClass, CLASS_ORDER
from src.evaluation import (
    EvaluationOutcome,
    build_confusion_matrix,
    calculate_metrics,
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

class TestEvaluationMetrics(unittest.TestCase):

    def test_perfect_metrics(self):
        matrix = build_confusion_matrix(
            CLASS_ORDER, CLASS_ORDER
        )

        result = calculate_metrics(matrix)

        self.assertEqual(result["accuracy"], 1.0)
        self.assertEqual(result["macro_f1"], 1.0)
        self.assertEqual(result["balanced_accuracy"], 1.0)
        self.assertEqual(result["far"], 0.0)
        self.assertEqual(result["coverage"], 1.0)

    def test_mixed_metrics(self):
        matrix = np.array([
            [1, 1, 0, 0, 0],
            [0, 1, 0, 1, 0],
            [1, 0, 0, 0, 1],
        ])

        result = calculate_metrics(matrix)

        self.assertEqual(result["total"], 6)
        self.assertEqual(result["correct"], 2)
        self.assertEqual(result["classified"], 4)

        self.assertAlmostEqual(result["accuracy"], 1 / 3)
        self.assertAlmostEqual(result["macro_f1"], 1 / 3)
        self.assertAlmostEqual(
            result["balanced_accuracy"], 1 / 3
        )
        self.assertAlmostEqual(result["far"], 0.5)
        self.assertAlmostEqual(result["coverage"], 4 / 6)
        self.assertAlmostEqual(result["abstention_rate"], 1 / 6)
        self.assertAlmostEqual(result["error_rate"], 1 / 6)

        xss = result["per_class"]["xss"]

        self.assertIsNone(xss["precision"])
        self.assertEqual(xss["recall"], 0.0)
        self.assertEqual(xss["f1"], 0.0)
        self.assertEqual(xss["support"], 2)

    def test_missing_class_metrics(self):
        matrix = build_confusion_matrix(
            [AttackClass.BENIGN],
            [AttackClass.BENIGN],
        )

        result = calculate_metrics(matrix)

        self.assertIsNone(result["macro_f1"])
        self.assertIsNone(result["balanced_accuracy"])
        self.assertIsNone(
            result["per_class"]["sqli"]["recall"]
        )

    def test_all_abstentions(self):
        matrix = build_confusion_matrix(
            CLASS_ORDER,
            [EvaluationOutcome.ABSTENTION] * 3,
        )

        result = calculate_metrics(matrix)

        self.assertEqual(result["coverage"], 0.0)
        self.assertEqual(result["abstention_rate"], 1.0)
        self.assertEqual(result["macro_f1"], 0.0)
        self.assertEqual(result["accuracy"], 0.0)

    def test_all_errors(self):
        matrix = build_confusion_matrix(
            CLASS_ORDER,
            [EvaluationOutcome.ERROR] * 3,
        )

        result = calculate_metrics(matrix)

        self.assertEqual(result["error_rate"], 1.0)
        self.assertEqual(result["coverage"], 0.0)
        self.assertEqual(result["macro_f1"], 0.0)

    def test_invalid_metric_matrix(self):
        matrices = (
            np.zeros((3, 3), dtype=np.int64),
            np.ones((3, 5), dtype=np.float64),
            np.full((3, 5), -1, dtype=np.int64),
            np.zeros((3, 5), dtype=np.int64),
            None,
        )

        for matrix in matrices:
            with self.subTest(matrix=matrix):
                with self.assertRaises(ValueError):
                    calculate_metrics(matrix)
