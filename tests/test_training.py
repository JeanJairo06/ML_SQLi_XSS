
import unittest

from src.contracts import (
    AttackClass,
    CaptureState,
    FieldObservation,
    HttpRequest,
)
from src.dataset import DatasetRecord, development_fold
from src.training import (
    ExperimentConfig,
    TrainingResult,
    pilot_configs,
    run_experiment,
)


class TestTraining(unittest.TestCase):

    def setUp(self):
        self.original = []
        self.balanced = []
        self.groups = {}

        for label, path in (
            (AttackClass.BENIGN, "/alpha"),
            (AttackClass.SQLI, "/beta"),
            (AttackClass.XSS, "/gamma"),
        ):
            fit_group = self.find_group(label, 1)
            eval_group = self.find_group(label, 0)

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

            for index in range(12):
                sample_id = f"{len(self.original):064x}"

                record = DatasetRecord(
                    sample_id=sample_id,
                    request=request,
                    target=label,
                )

                self.original.append(record)

                self.groups[sample_id] = (
                    fit_group if index < 10 else eval_group
                )

                if index < 5 or index >= 10:
                    self.balanced.append(record)

    @staticmethod
    def find_group(label, fold):
        for index in range(1000):
            group = f"{label.value}-{fold}-{index}"

            if development_fold(group) == fold:
                return group

        raise RuntimeError("Synthetic group not found")

    def run_config(self, config):
        return run_experiment(
            self.original,
            self.balanced,
            self.groups,
            config=config,
        )

    def test_experimental_combinations(self):
        for config in pilot_configs():
            with self.subTest(config=config.experiment_id):
                result = self.run_config(config)

                self.assertIsInstance(result, TrainingResult)
                self.assertEqual(result.config, config)
                self.assertEqual(result.model_id, config.model_id)

                self.assertEqual(
                    result.confusion_matrix.shape,
                    (3, 5),
                )

                self.assertEqual(result.metrics["total"], 6)

                fit_count = sum(
                    value["samples"]
                    for value in result.fit_support.values()
                )

                self.assertEqual(
                    fit_count,
                    15 if config.use_balanced else 30,
                )

    def test_shared_evaluation(self):
        original = self.run_config(
            ExperimentConfig("M02", "R0-D", "original")
        )

        balanced = self.run_config(
            ExperimentConfig("M02", "R0-D", "balanced")
        )

        self.assertEqual(
            original.evaluation_support,
            balanced.evaluation_support,
        )

    def test_invalid_model(self):
        with self.assertRaises(ValueError):
            ExperimentConfig("unknown", "R0-D", "original")

    def test_incomplete_group_map(self):
        del self.groups[self.original[0].sample_id]

        with self.assertRaises(ValueError):
            self.run_config(
                ExperimentConfig("M02", "R0-D", "original")
            )

    def test_pilot_configurations(self):
        configs = pilot_configs()

        expected = {
            (model, representation, treatment)
            for model in ("M01", "M02")
            for representation in ("R0-A", "R0-D")
            for treatment in ("original", "balanced")
        }

        actual = {
            (c.model_id, c.representation_id, c.treatment)
            for c in configs
        }

        self.assertEqual(len(configs), 8)
        self.assertEqual(actual, expected)
        self.assertEqual(
            len({c.experiment_id for c in configs}),
            8,
        )
        self.assertTrue(all(c.holdout == 0 for c in configs))

    def test_configuration_properties(self):
        config = ExperimentConfig(
            "M02", "R0-D", "balanced"
        )

        self.assertFalse(config.include_method)
        self.assertTrue(config.use_balanced)

        self.assertEqual(
            config.experiment_id,
            "FI03-M02-R0-D-balanced-B0",
        )

        full = ExperimentConfig(
            "M01", "R0-A", "original"
        )

        self.assertTrue(full.include_method)
        self.assertFalse(full.use_balanced)

    def test_invalid_configuration(self):
        cases = (
            ("M01", "unknown", "original", 0),
            ("M01", "R0-A", "unknown", 0),
            ("M01", "R0-A", "original", 5),
            ("M01", "R0-A", "original", 1),
            ("M01", "R0-A", "original", True),
        )

        for arguments in cases:
            with self.subTest(arguments=arguments):
                with self.assertRaises(ValueError):
                    ExperimentConfig(*arguments)

        with self.assertRaises(ValueError):
            self.run_config(None)
