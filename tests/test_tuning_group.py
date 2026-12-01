
import hashlib
import unittest

from unittest.mock import patch

import numpy as np

from src.contracts import (
    CLASS_ORDER,
    CaptureState,
    FieldObservation,
    HttpRequest,
)

from src.dataset import (
    DatasetRecord,
    development_fold,
)

from src.representation import TextVectorizer

from src.training import (
    run_experiment,
    run_tuning_group,
    build_report,
)


class TestTuningGroup(unittest.TestCase):

    def setUp(self):
        self.original = []
        self.balanced = []
        self.groups = {}

        # Datos sinteticos sin utilizar el corpus real.
        for target, path in zip(
            CLASS_ORDER,
            ("/alpha", "/bravo", "/charlie"),
        ):
            for index in range(12):
                fold = 1 if index < 10 else 0

                sample_id = hashlib.sha256(
                    f"{target.value}-{index}".encode()
                ).hexdigest()

                attempt = 0

                while True:
                    group = hashlib.sha256(
                        f"{sample_id}-{attempt}".encode()
                    ).hexdigest()

                    if development_fold(group) == fold:
                        break

                    attempt += 1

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

                record = DatasetRecord(
                    sample_id, request, target
                )

                self.original.append(record)
                self.groups[sample_id] = group

                if index < 5 or index >= 10:
                    self.balanced.append(record)

    def run_group(self, representation="R0-A"):
        return run_tuning_group(
            self.original,
            self.balanced,
            self.groups,
            representation_id=representation,
            holdout=0,
        )

    def test_single_vectorization(self):
        original_fit = TextVectorizer.fit_transform
        original_transform = TextVectorizer.transform

        with patch.object(
            TextVectorizer,
            "fit_transform",
            autospec=True,
            side_effect=original_fit,
        ) as fit_mock:

            with patch.object(
                TextVectorizer,
                "transform",
                autospec=True,
                side_effect=original_transform,
            ) as transform_mock:

                results = self.run_group()

        self.assertEqual(len(results), 6)
        self.assertEqual(fit_mock.call_count, 1)
        self.assertEqual(transform_mock.call_count, 1)

    def test_shared_representation(self):
        results = self.run_group()

        reference = results[0]

        for result in results:
            self.assertIs(
                result.vectorizer,
                reference.vectorizer,
            )

            self.assertEqual(
                result.fit_ids_sha256,
                reference.fit_ids_sha256,
            )

            self.assertEqual(
                result.evaluation_ids_sha256,
                reference.evaluation_ids_sha256,
            )

            self.assertEqual(
                result.matrix_cost,
                reference.matrix_cost,
            )

            self.assertEqual(
                result.metrics["total"], 6
            )

    def test_independent_estimators(self):
        results = self.run_group()

        self.assertEqual(
            len({id(r.estimator) for r in results}),
            6,
        )

        for result in results:
            self.assertEqual(
                result.estimator.regularization_c,
                result.config.regularization_c,
            )

            self.assertEqual(
                result.estimator.layout_hash,
                result.vectorizer.layout_hash,
            )

    def test_individual_equivalence(self):
        for representation in ("R0-A", "R0-D"):
            for grouped in self.run_group(representation):

                with self.subTest(
                    experiment=grouped.config.experiment_id
                ):
                    individual = run_experiment(
                        self.original,
                        self.balanced,
                        self.groups,
                        config=grouped.config,
                    )

                    self.assertEqual(
                        grouped.vectorizer.layout_hash,
                        individual.vectorizer.layout_hash,
                    )

                    self.assertEqual(
                        grouped.fit_ids_sha256,
                        individual.fit_ids_sha256,
                    )

                    self.assertEqual(
                        grouped.evaluation_ids_sha256,
                        individual.evaluation_ids_sha256,
                    )

                    np.testing.assert_array_equal(
                        grouped.confusion_matrix,
                        individual.confusion_matrix,
                    )

                    self.assertEqual(
                        grouped.metrics,
                        individual.metrics,
                    )

    def test_timing_consistency(self):
        results = self.run_group()

        for result in results:
            timings = result.timings

            self.assertEqual(
                timings["shared_configurations"], 6
            )

            self.assertAlmostEqual(
                timings["total_seconds"],
                timings["shared_seconds"]
                + timings["exclusive_seconds"],
            )

            self.assertAlmostEqual(
                timings["amortized_seconds"],
                timings["shared_seconds"] / 6
                + timings["exclusive_seconds"],
            )

    def test_report_traceability(self):
        results = self.run_group()

        reports = [
            build_report(result)
            for result in results
        ]

        self.assertEqual(
            len({r["experiment_id"] for r in reports}),
            6,
        )

        for report, result in zip(reports, results):
            self.assertEqual(
                report["configuration"]["regularization_c"],
                result.config.regularization_c,
            )

            self.assertEqual(
                report["configuration"]["treatment"],
                "balanced",
            )
