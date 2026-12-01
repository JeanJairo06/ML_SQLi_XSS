import hashlib
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from src.artifacts import (
    FINAL_BUNDLE_VERSION, ModelBundle, load_bundle,
    save_bundle_with_manifest, validate_manifest,
)
from src.contracts import (
    CLASS_ORDER, CaptureState, FieldObservation, HttpRequest,
)
from src.dataset import DatasetRecord
from src.training import (
    FinalTrainingConfig, TuningConfig, run_final_training,
    validate_final_partition,
)
from run_final_training import main, verify_roundtrip


class TestFinalTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = []
        cls.groups = {}
        for target, path in zip(CLASS_ORDER, ("/alpha", "/bravo", "/charlie")):
            for index in range(6):
                sample_id = hashlib.sha256(
                    f"{target.value}:{index}".encode()
                ).hexdigest()
                request = HttpRequest(
                    method=FieldObservation(CaptureState.PRESENT, "GET"),
                    path=FieldObservation(CaptureState.PRESENT, path),
                    query=FieldObservation(CaptureState.EMPTY, ""),
                    body=FieldObservation(CaptureState.ABSENT, None),
                )
                cls.records.append(DatasetRecord(sample_id, request, target))
                cls.groups[sample_id] = f"{target.value}:{index}"
        cls.config = FinalTrainingConfig()
        cls.result = run_final_training(
            cls.records, cls.groups, config=cls.config,
        )

    def bundle(self):
        return ModelBundle(
            config=self.config,
            vectorizer=self.result.vectorizer,
            estimator=self.result.estimator,
            bundle_version=FINAL_BUNDLE_VERSION,
        )

    def test_config_has_no_holdout(self):
        self.assertFalse(hasattr(self.config, "holdout"))
        self.assertFalse(self.config.include_method)

    def test_config_rejects_alternatives(self):
        for change in (
            {"representation_id": "R0-A"}, {"model_id": "M01"},
            {"regularization_c": 10}, {"regularization_c": True},
            {"dataset_role": "DS05"}, {"treatment": "original"},
            {"candidate_id": "F01"},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                replace(self.config, **change)

    def test_all_records_are_used(self):
        report = self.result.report
        self.assertEqual(report["fit_matrix"]["rows"], 18)
        self.assertEqual(report["evaluation"], "NOT_PERFORMED")
        self.assertEqual(
            report["fit_support"],
            {label.value: {"samples": 6, "groups": 6} for label in CLASS_ORDER},
        )
        self.assertEqual(set(report["field_features"]), {"path", "query", "body"})
        self.assertEqual(sum(report["field_features"].values()),
                         report["fit_matrix"]["columns"])

    def test_partition_rejects_duplicate(self):
        with self.assertRaises(ValueError):
            validate_final_partition(self.records + self.records[:1], self.groups)

    def test_partition_rejects_unmapped(self):
        groups = self.groups.copy()
        del groups[self.records[0].sample_id]
        with self.assertRaises(ValueError):
            validate_final_partition(self.records, groups)

    def test_partition_requires_three_classes(self):
        with self.assertRaises(ValueError):
            validate_final_partition(self.records[:12], self.groups)

    def test_partition_rejects_empty(self):
        with self.assertRaises(ValueError):
            validate_final_partition([], self.groups)

    def test_roundtrip(self):
        bundle = self.bundle()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            manifest = save_bundle_with_manifest(bundle, path)
            self.assertEqual(manifest["manifest_version"], "1.2")
            self.assertNotIn("holdout", manifest["configuration"])
            digest = hashlib.sha256((path / "manifest.json").read_bytes()).hexdigest()
            loaded = load_bundle(path, expected_manifest_sha256=digest)
            check = verify_roundtrip(bundle, loaded, self.records)
            self.assertEqual(check["rows"], 18)
            self.assertTrue(check["scores_exact"])
            self.assertEqual(check["status"], "PASS")

    def test_final_config_cannot_use_old_bundle_version(self):
        with self.assertRaises(ValueError):
            ModelBundle(
                config=self.config, vectorizer=self.result.vectorizer,
                estimator=self.result.estimator, bundle_version="1.1",
            )

    def test_tuning_config_cannot_use_final_bundle_version(self):
        with self.assertRaises(ValueError):
            ModelBundle(
                config=TuningConfig("R0-D", "M02", 1.0, 0),
                vectorizer=self.result.vectorizer,
                estimator=self.result.estimator,
                bundle_version=FINAL_BUNDLE_VERSION,
            )

    def test_manifest_rejects_holdout(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = save_bundle_with_manifest(self.bundle(), Path(tmp))
            manifest["configuration"]["holdout"] = 0
            with self.assertRaises(ValueError):
                validate_manifest(manifest)

    def test_final_estimator_parameters_are_checked(self):
        bundle = self.bundle()
        model = bundle.estimator.model
        old = model.get_params()["C"]
        try:
            model.set_params(C=10)
            with self.assertRaises(ValueError):
                bundle.validate()
        finally:
            model.set_params(C=old)

    def test_execution_requires_explicit_flag(self):
        with patch("run_final_training.git") as git:
            with self.assertRaises(SystemExit):
                main(["--dataset-manifest", "dummy.json"])
            git.assert_not_called()


if __name__ == "__main__":
    unittest.main()
