
import unittest

from itertools import product

from src.training import (
    TuningConfig,
    tuning_configs,
)


class TestTuningConfig(unittest.TestCase):

    def test_experimental_budget(self):
        configs = tuning_configs()

        self.assertEqual(len(configs), 60)

        self.assertEqual(
            len({c.experiment_id for c in configs}),
            60,
        )

    def test_complete_search_space(self):
        expected = set(product(
            ("R0-A", "R0-D"),
            ("M01", "M02"),
            (0.1, 1.0, 10.0),
            range(5),
        ))

        observed = {
            (
                config.representation_id,
                config.model_id,
                config.regularization_c,
                config.holdout,
            )
            for config in tuning_configs()
        }

        self.assertEqual(observed, expected)

    def test_fixed_protocol(self):
        for config in tuning_configs():
            self.assertEqual(
                config.treatment, "balanced"
            )

            self.assertTrue(config.use_balanced)

            self.assertEqual(
                config.ngram_range, (3, 3)
            )

            self.assertEqual(
                config.include_method,
                config.representation_id == "R0-A",
            )

    def test_invalid_configurations(self):
        cases = (
            ("R1-A", "M01", 1.0, 0),
            ("R0-A", "M03", 1.0, 0),
            ("R0-A", "M01", 0.5, 0),
            ("R0-A", "M01", True, 0),
            ("R0-A", "M01", float("nan"), 0),
            ("R0-A", "M01", 1.0, -1),
            ("R0-A", "M01", 1.0, 5),
            ("R0-A", "M01", 1.0, True),
        )

        for arguments in cases:
            with self.subTest(arguments=arguments):
                with self.assertRaises(ValueError):
                    TuningConfig(*arguments)
