
import hashlib
import json
import tempfile
import unittest

from copy import deepcopy
from pathlib import Path

from src.contracts import (
    AttackClass,
    CaptureState,
    FieldObservation,
    HttpRequest,
)

from src.dataset import DatasetRecord
from src.evaluation import EvaluationOutcome
from src.stability import (
    evaluate_strata,
    load_source_metadata,
    sample_strata,
    validate_strata_reconciliation,
)


class TestSourceMetadata(unittest.TestCase):

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)

        self.path = Path(self.directory.name) / "dataset.jsonl"

        self.sample_a = "a" * 64
        self.sample_b = "b" * 64

    def write_dataset(self, rows):
        content = "".join(
            json.dumps(row) + "\n"
            for row in rows
        ).encode("utf-8")

        self.path.write_bytes(content)

        return hashlib.sha256(content).hexdigest()

    def make_row(self, sample_id, sources):
        return {
            "sample_id": sample_id,
            "metadata": {
                "sources": sources,
            },
        }

    def test_valid_source_metadata(self):
        digest = self.write_dataset([
            self.make_row(self.sample_a, ["source_a"]),
            self.make_row(self.sample_b, ["source_b"]),
        ])

        result = load_source_metadata(
            self.path,
            expected_sha256=digest,
            expected_ids=[self.sample_a, self.sample_b],
        )

        self.assertEqual(result, {
            self.sample_a: ("source_a",),
            self.sample_b: ("source_b",),
        })

    def test_multiple_sources(self):
        digest = self.write_dataset([
            self.make_row(
                self.sample_a,
                ["source_b", "source_a"],
            ),
        ])

        result = load_source_metadata(
            self.path,
            expected_sha256=digest,
            expected_ids=[self.sample_a],
        )

        self.assertEqual(
            result[self.sample_a],
            ("source_a", "source_b"),
        )

    def test_invalid_hash(self):
        self.write_dataset([
            self.make_row(self.sample_a, ["source_a"]),
        ])

        with self.assertRaises(ValueError):
            load_source_metadata(
                self.path,
                expected_sha256="0" * 64,
                expected_ids=[self.sample_a],
            )

    def test_incomplete_coverage(self):
        digest = self.write_dataset([
            self.make_row(self.sample_a, ["source_a"]),
        ])

        with self.assertRaises(ValueError):
            load_source_metadata(
                self.path,
                expected_sha256=digest,
                expected_ids=[self.sample_a, self.sample_b],
            )

    def test_duplicate_sample(self):
        digest = self.write_dataset([
            self.make_row(self.sample_a, ["source_a"]),
            self.make_row(self.sample_a, ["source_b"]),
        ])

        with self.assertRaises(ValueError):
            load_source_metadata(
                self.path,
                expected_sha256=digest,
                expected_ids=[self.sample_a],
            )

    def test_invalid_sources(self):
        cases = (
            [],
            None,
            "source_a",
            [None],
            [""],
            [" "],
            [123],
            ["source_a", "source_a"],
        )

        for sources in cases:
            with self.subTest(sources=sources):
                digest = self.write_dataset([
                    self.make_row(self.sample_a, sources),
                ])

                with self.assertRaises(ValueError):
                    load_source_metadata(
                        self.path,
                        expected_sha256=digest,
                        expected_ids=[self.sample_a],
                    )

    def test_empty_expected_ids(self):
        digest = self.write_dataset([])

        with self.assertRaises(ValueError):
            load_source_metadata(
                self.path,
                expected_sha256=digest,
                expected_ids=[],
            )


class TestSampleStrata(unittest.TestCase):

    def make_record(self, query_state, body_state):
        return DatasetRecord(
            "a" * 64,
            HttpRequest(
                method=FieldObservation(
                    CaptureState.PRESENT, "GET"
                ),
                path=FieldObservation(
                    CaptureState.PRESENT, "/example"
                ),
                query=FieldObservation(
                    query_state,
                    "" if query_state == CaptureState.EMPTY else None,
                ),
                body=FieldObservation(
                    body_state,
                    "" if body_state == CaptureState.EMPTY else None,
                ),
            ),
            AttackClass.BENIGN,
        )

    def test_exclusive_strata(self):
        record = self.make_record(
            CaptureState.ABSENT,
            CaptureState.EMPTY,
        )

        result = sample_strata(
            record,
            ("source_a",),
        )

        self.assertEqual(set(result), {
            ("global", ("all",)),
            ("source", ("source_a",)),
            ("source_set", ("source_a",)),
            ("query_capture", ("absent",)),
            ("body_capture", ("empty",)),
            ("joint_capture", ("absent", "empty")),
        })

    def test_multiple_source_membership(self):
        record = self.make_record(
            CaptureState.REDACTED,
            CaptureState.NOT_CAPTURED,
        )

        result = sample_strata(
            record,
            ("source_a", "source_b"),
        )

        self.assertEqual(
            result.count(("global", ("all",))),
            1,
        )

        self.assertIn(
            ("source", ("source_a",)),
            result,
        )

        self.assertIn(
            ("source", ("source_b",)),
            result,
        )

        self.assertIn(
            ("source_set", ("source_a", "source_b")),
            result,
        )

        self.assertIn(
            ("joint_capture", ("redacted", "not_captured")),
            result,
        )


class TestStratifiedEvaluation(unittest.TestCase):

    def setUp(self):
        self.records = []
        self.groups = {}
        self.sources = {}

        targets = (
            AttackClass.BENIGN,
            AttackClass.BENIGN,
            AttackClass.SQLI,
            AttackClass.SQLI,
            AttackClass.XSS,
            AttackClass.XSS,
        )

        for index, target in enumerate(targets):
            sample_id = f"{index:064x}"

            request = HttpRequest(
                method=FieldObservation(
                    CaptureState.PRESENT, "GET"
                ),
                path=FieldObservation(
                    CaptureState.PRESENT, "/example"
                ),
                query=FieldObservation(
                    CaptureState.ABSENT, None
                ),
                body=FieldObservation(
                    CaptureState.EMPTY, ""
                ),
            )

            self.records.append(
                DatasetRecord(
                    sample_id,
                    request,
                    target,
                )
            )

            self.groups[sample_id] = f"group_{index // 2}"

            self.sources[sample_id] = (
                ("source_a", "source_b")
                if index == 0
                else ("source_a",)
                if index < 3
                else ("source_b",)
            )

        self.predictions = (
            AttackClass.BENIGN,
            AttackClass.SQLI,
            AttackClass.SQLI,
            EvaluationOutcome.ERROR,
            AttackClass.XSS,
            EvaluationOutcome.ABSTENTION,
        )

    def evaluate(self):
        return evaluate_strata(
            self.records,
            self.predictions,
            self.groups,
            self.sources,
        )

    def find_entry(self, results, dimension, values):
        return next(
            entry for entry in results
            if entry["dimension"] == dimension
            and entry["values"] == list(values)
        )

    def test_global_confusion_matrix(self):
        result = self.find_entry(
            self.evaluate(), "global", ("all",)
        )

        self.assertEqual(
            result["confusion_matrix"],
            [
                [1, 1, 0, 0, 0],
                [0, 1, 0, 0, 1],
                [0, 0, 1, 1, 0],
            ],
        )

        self.assertEqual(result["samples"], 6)
        self.assertEqual(result["strong_components"], 3)

    def test_global_metrics(self):
        result = self.find_entry(
            self.evaluate(), "global", ("all",)
        )

        metrics = result["metrics"]

        self.assertAlmostEqual(metrics["accuracy"], 0.5)
        self.assertAlmostEqual(metrics["far"], 0.5)
        self.assertAlmostEqual(
            metrics["macro_f1"],
            (2 / 3 + 0.5 + 2 / 3) / 3,
        )
        self.assertEqual(metrics["abstentions"], 1)
        self.assertEqual(metrics["errors"], 1)

    def test_overlapping_sources(self):
        results = self.evaluate()

        source_a = self.find_entry(
            results, "source", ("source_a",)
        )

        source_b = self.find_entry(
            results, "source", ("source_b",)
        )

        self.assertEqual(source_a["samples"], 3)
        self.assertEqual(source_b["samples"], 4)

        self.assertEqual(
            source_a["samples"] + source_b["samples"],
            7,
        )

    def test_exclusive_dimensions(self):
        results = self.evaluate()

        for dimension in (
            "source_set",
            "query_capture",
            "body_capture",
            "joint_capture",
        ):
            with self.subTest(dimension=dimension):
                self.assertEqual(
                    sum(
                        entry["samples"]
                        for entry in results
                        if entry["dimension"] == dimension
                    ),
                    6,
                )

    def test_missing_class_metrics(self):
        result = self.find_entry(
            self.evaluate(),
            "source_set",
            ("source_a", "source_b"),
        )

        self.assertIsNone(
            result["metrics"]["macro_f1"]
        )

        self.assertIsNone(
            result["metrics"]["balanced_accuracy"]
        )

    def test_prediction_count_mismatch(self):
        with self.assertRaises(ValueError):
            evaluate_strata(
                self.records,
                self.predictions[:-1],
                self.groups,
                self.sources,
            )

    def test_missing_source_metadata(self):
        self.sources.pop(self.records[0].sample_id)

        with self.assertRaises(ValueError):
            self.evaluate()

    def test_missing_group_metadata(self):
        self.groups.pop(self.records[0].sample_id)

        with self.assertRaises(ValueError):
            self.evaluate()

    def test_duplicate_sample(self):
        self.records[1] = self.records[0]

        with self.assertRaises(ValueError):
            self.evaluate()

    def test_invalid_source_membership(self):
        self.sources[self.records[0].sample_id] = (
            "source_a", "source_a"
        )

        with self.assertRaises(ValueError):
            self.evaluate()

    def test_reconciliation_rejects_modified_matrix(self):
        results = deepcopy(self.evaluate())

        entry = self.find_entry(
            results,
            "query_capture",
            ("absent",),
        )

        entry["confusion_matrix"][0][0] -= 1
        entry["confusion_matrix"][0][1] += 1

        with self.assertRaises(ValueError):
            validate_strata_reconciliation(
                results,
                expected_rows=6,
            )

    def test_reconciliation_rejects_source_mismatch(self):
        results = deepcopy(self.evaluate())

        entry = self.find_entry(
            results, "source", ("source_a",)
        )

        entry["confusion_matrix"][0][0] -= 1
        entry["confusion_matrix"][0][1] += 1

        with self.assertRaises(ValueError):
            validate_strata_reconciliation(
                results,
                expected_rows=6,
            )
