
import unittest

from src.estimator import (
    LogisticRegressionEstimator,
    LinearSVMEstimator,
)


ESTIMATOR_TYPES = (
    LogisticRegressionEstimator,
    LinearSVMEstimator,
)


class TestRegularization(unittest.TestCase):

    def test_default_regularization(self):
        for estimator_type in ESTIMATOR_TYPES:
            with self.subTest(estimator=estimator_type.__name__):
                estimator = estimator_type()

                self.assertEqual(
                    estimator.regularization_c, 1.0
                )

                self.assertEqual(
                    estimator._create_model().get_params()["C"],
                    1.0,
                )

    def test_configurable_regularization(self):
        for estimator_type in ESTIMATOR_TYPES:
            for value in (0.1, 1.0, 10.0):
                with self.subTest(
                    estimator=estimator_type.__name__,
                    regularization=value,
                ):
                    estimator = estimator_type(
                        regularization_c=value
                    )

                    self.assertEqual(
                        estimator._create_model().get_params()["C"],
                        value,
                    )

    def test_invalid_regularization(self):
        invalid_values = (
            0,
            -1,
            True,
            False,
            None,
            "1.0",
            float("nan"),
            float("inf"),
            float("-inf"),
        )

        for estimator_type in ESTIMATOR_TYPES:
            for value in invalid_values:
                with self.subTest(
                    estimator=estimator_type.__name__,
                    regularization=value,
                ):
                    with self.assertRaises(ValueError):
                        estimator_type(
                            regularization_c=value
                        )

    def test_independent_estimators(self):
        for estimator_type in ESTIMATOR_TYPES:
            first = estimator_type(regularization_c=0.1)
            second = estimator_type(regularization_c=10.0)

            self.assertEqual(
                first._create_model().get_params()["C"],
                0.1,
            )

            self.assertEqual(
                second._create_model().get_params()["C"],
                10.0,
            )
