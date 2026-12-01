
import hashlib
import json
import tempfile
import unittest

from pathlib import Path

from src.contracts import (
    AttackClass,
    CaptureState,
    FieldObservation,
    HttpRequest,
)

from src.dataset import DatasetRecord

from src.stability import (
    load_source_metadata,
    sample_strata,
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
