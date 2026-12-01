
import unittest

from src.contracts import (
    AttackClass,
    CaptureState,
    FieldObservation,
    HttpRequest,
)
from src.dataset import DatasetRecord, development_fold
from src.training import run_experiment, TrainingResult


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

            # Registros sintéticos para comprobar la integración.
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

    def test_experimental_combinations(self):
        for model_id in ("M01", "M02"):
            for include_method in (True, False):
                for use_balanced in (True, False):
                    with self.subTest(
                        model=model_id,
                        method=include_method,
                        balanced=use_balanced,
                    ):
                        result = run_experiment(
                            self.original,
                            self.balanced,
                            self.groups,
                            model_id=model_id,
                            include_method=include_method,
                            use_balanced=use_balanced,
                        )

                        self.assertIsInstance(
                            result, TrainingResult
                        )

                        self.assertEqual(
                            result.model_id, model_id
                        )

                        self.assertEqual(
                            result.confusion_matrix.shape,
                            (3, 5),
                        )

                        self.assertEqual(
                            result.metrics["total"], 6
                        )

                        fit_count = sum(
                            value["samples"]
                            for value
                            in result.fit_support.values()
                        )

                        self.assertEqual(
                            fit_count,
                            15 if use_balanced else 30,
                        )

    def test_shared_evaluation(self):
        original_result = run_experiment(
            self.original,
            self.balanced,
            self.groups,
            model_id="M02",
        )

        balanced_result = run_experiment(
            self.original,
            self.balanced,
            self.groups,
            model_id="M02",
            use_balanced=True,
        )

        self.assertEqual(
            original_result.evaluation_support,
            balanced_result.evaluation_support,
        )

    def test_invalid_model(self):
        with self.assertRaises(ValueError):
            run_experiment(
                self.original,
                self.balanced,
                self.groups,
                model_id="unknown",
            )

    def test_incomplete_group_map(self):
        del self.groups[self.original[0].sample_id]

        with self.assertRaises(ValueError):
            run_experiment(
                self.original,
                self.balanced,
                self.groups,
                model_id="M02",
            )
