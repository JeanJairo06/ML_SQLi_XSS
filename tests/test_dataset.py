
import unittest

from src.contracts import AttackClass, CaptureState
from src.dataset import adapt_row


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


if __name__ == "__main__":
    unittest.main()
