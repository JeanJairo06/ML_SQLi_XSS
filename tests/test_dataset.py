import hashlib
import json

from pathlib import Path
from tempfile import TemporaryDirectory

from src.dataset import load_dataset
import unittest

from src.contracts import AttackClass, CaptureState
from src.dataset import adapt_row
from dataclasses import replace
from src.dataset import class_support

from src.dataset import (
    development_fold,
    load_train_groups,
    split_development,
)

class TestDatasetAdapter(unittest.TestCase):

    def setUp(self):
        self.row = {
            "predictors": {
                "method": "GET",
                "path": "/products",
                "query": "",
                "body": None,
            },
            "capture_status": {
                "method": "present",
                "path": "present",
                "query": "empty",
                "body": "absent",
            },
            "target": "benign",
            "sample_id": "synthetic-id",
            "metadata": {"sources": ["synthetic"]},
        }

    def adapt(self):
        return adapt_row(
            self.row,
            field_limits=dict.fromkeys(
                ("method", "path", "query", "body"), 100
            ),
            max_request_bytes=400,
        )

    def test_valid_row(self):
        request, target = self.adapt()

        self.assertEqual(request.method.raw, "GET")
        self.assertEqual(request.path.raw, "/products")
        self.assertEqual(target, AttackClass.BENIGN)

    def test_metadata_excluded(self):
        request, _ = self.adapt()

        for name in ("metadata", "sample_id", "target"):
            self.assertFalse(hasattr(request, name))

    def test_redacted_field(self):
        self.row["predictors"]["body"] = "[REDACTED]"
        self.row["capture_status"]["body"] = "redacted"

        request, _ = self.adapt()

        self.assertIsNone(request.body.raw)
        self.assertEqual(request.body.state, CaptureState.REDACTED)

    def test_invalid_target(self):
        self.row["target"] = "unknown"

        with self.assertRaises(ValueError):
            self.adapt()

    def test_invalid_state(self):
        self.row["capture_status"]["body"] = "unknown"

        with self.assertRaises(ValueError):
            self.adapt()

    def test_missing_field(self):
        del self.row["predictors"]["path"]

        with self.assertRaises(ValueError):
            self.adapt()

    def test_inconsistent_capture(self):
        self.row["predictors"]["body"] = "text"

        with self.assertRaises(ValueError):
            self.adapt()


    def load_rows(self, rows, expected_hash=None, expected_rows=None):
        content = "".join(
            json.dumps(row) + "\n" for row in rows
        ).encode("utf-8")

        digest = hashlib.sha256(content).hexdigest()

        with TemporaryDirectory() as directory:
            path = Path(directory) / "dataset.jsonl"
            path.write_bytes(content)

            return load_dataset(
                path,
                expected_sha256=(
                    digest if expected_hash is None else expected_hash
                ),
                expected_rows=(
                    len(rows) if expected_rows is None else expected_rows
                ),
                field_limits=dict.fromkeys(
                    ("method", "path", "query", "body"), 100
                ),
                max_request_bytes=400,
            )

    def test_load_dataset(self):
        self.row["sample_id"] = "a" * 64

        records = self.load_rows([self.row])

        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].target, AttackClass.BENIGN)

    def test_hash_mismatch(self):
        self.row["sample_id"] = "a" * 64

        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.load_rows([self.row], expected_hash="0" * 64)

    def test_duplicate_sample_id(self):
        self.row["sample_id"] = "a" * 64

        with self.assertRaises(ValueError):
            self.load_rows([self.row, self.row])

    def test_row_count_mismatch(self):
        self.row["sample_id"] = "a" * 64

        with self.assertRaisesRegex(ValueError, "dataset size"):
            self.load_rows([self.row], expected_rows=2)


    def load_content(self, content):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "dataset.jsonl"
            path.write_bytes(content)

            return load_dataset(
                path,
                expected_sha256=hashlib.sha256(content).hexdigest(),
                expected_rows=1,
                field_limits=dict.fromkeys(
                    ("method", "path", "query", "body"), 100
                ),
                max_request_bytes=400,
            )

    def test_invalid_json(self):
        with self.assertRaisesRegex(ValueError, "line 1"):
            self.load_content(b'{"predictors":')

    def test_duplicate_json_key(self):
        self.row["sample_id"] = "a" * 64
        content = json.dumps(self.row)
        content = content.replace(
            '"method": "GET"',
            '"method": "GET", "method": "GET"',
            1,
        )

        with self.assertRaises(ValueError):
            self.load_content(content.encode("utf-8"))

    def test_invalid_json_constant(self):
        self.row["sample_id"] = "a" * 64
        self.row["metadata"]["value"] = float("nan")

        with self.assertRaises(ValueError):
            self.load_rows([self.row])

    def test_invalid_utf8(self):
        with self.assertRaisesRegex(ValueError, "line 1"):
            self.load_content(b"\xff\n")

    def test_invalid_sample_id(self):
        for sample_id in (None, "", "abc", "A" * 64):
            with self.subTest(sample_id=sample_id):
                self.row["sample_id"] = sample_id

                with self.assertRaises(ValueError):
                    self.load_rows([self.row])
    

    def development_fixture(self):
        records = []

        for value in ("a", "b", "c", "d"):
            self.row["sample_id"] = value * 64
            records.extend(self.load_rows([self.row]))

        groups = {
            "a" * 64: "group-a",
            "b" * 64: "group-b",
            "c" * 64: "group-a",
            "d" * 64: "group-c",
        }

        return records, groups

    def test_development_fold(self):
        self.assertEqual(development_fold("group-a"), 4)
        self.assertEqual(development_fold("group-b"), 0)
        self.assertEqual(development_fold("group-c"), 2)

    def test_group_separation(self):
        records, groups = self.development_fixture()

        fit, evaluation = split_development(
            records, records, groups
        )

        fit_groups = {groups[r.sample_id] for r in fit}
        eval_groups = {groups[r.sample_id] for r in evaluation}

        self.assertFalse(fit_groups & eval_groups)

    def test_shared_evaluation(self):
        records, groups = self.development_fixture()
        balanced = records[:2]

        _, original_eval = split_development(
            records, balanced, groups
        )

        balanced_fit, balanced_eval = split_development(
            records, balanced, groups, use_balanced=True
        )

        self.assertEqual(original_eval, balanced_eval)
        self.assertEqual(balanced_fit, [records[0]])

    def test_invalid_balanced_subset(self):
        records, groups = self.development_fixture()

        invalid = replace(records[0], target=AttackClass.XSS)

        with self.assertRaises(ValueError):
            split_development(records, [invalid], groups)

    def test_incomplete_group_map(self):
        records, groups = self.development_fixture()
        del groups[records[0].sample_id]

        with self.assertRaises(ValueError):
            split_development(records, records, groups)

    def test_load_train_groups(self):
        content = (
            "sample_id,strong_component_id,role\n"
            "a,group-a,train\n"
            "b,group-b,validation\n"
        ).encode("utf-8")

        with TemporaryDirectory() as directory:
            path = Path(directory) / "groups.csv"
            path.write_bytes(content)

            groups = load_train_groups(
                path,
                expected_sha256=hashlib.sha256(content).hexdigest(),
                expected_rows=1,
            )

            self.assertEqual(groups, {"a": "group-a"})

            with self.assertRaises(ValueError):
                load_train_groups(
                    path,
                    expected_sha256="0" * 64,
                    expected_rows=1,
                )

    def test_class_support(self):
        records, groups = self.development_fixture()

        records[1] = replace(
            records[1], target=AttackClass.SQLI
        )
        records[3] = replace(
            records[3], target=AttackClass.XSS
        )

        support = class_support(
            records, groups, require_all_classes=True
        )

        self.assertEqual(
            support["benign"], {"samples": 2, "groups": 1}
        )
        self.assertEqual(
            support["sqli"], {"samples": 1, "groups": 1}
        )
        self.assertEqual(
            support["xss"], {"samples": 1, "groups": 1}
        )

    def test_missing_training_class(self):
        records, groups = self.development_fixture()

        with self.assertRaisesRegex(ValueError, "Missing training class"):
            class_support(
                records, groups, require_all_classes=True
            )

    def test_missing_evaluation_class(self):
        records, groups = self.development_fixture()

        support = class_support(records, groups)

        self.assertEqual(
            support["xss"], {"samples": 0, "groups": 0}
        )

    def test_support_missing_group(self):
        records, groups = self.development_fixture()
        del groups[records[0].sample_id]

        with self.assertRaises(ValueError):
            class_support(records, groups)


if __name__ == "__main__":
    unittest.main()
