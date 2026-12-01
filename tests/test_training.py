
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import unittest
import hashlib
from dataclasses import replace
from unittest.mock import patch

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
    DevelopmentConfig,
    development_configs,
    build_report,
    save_report,
    manual_configs,
    hybrid_configs,
    context_configs,
    structural_configs,
    TuningConfig,
)
from src.training import content_configs

from src.manual_representation import (
    ManualVectorizer,
    manual_columns,
)
from src.hybrid_representation import HybridVectorizer
from src.representation import TextVectorizer
from src.structural_representation import StructuralVectorizer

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


    def test_execution_timings(self):
        result = self.run_config(
            ExperimentConfig("M02", "R0-D", "original")
        )

        self.assertEqual(
            len(result.timings), 7
        )

        for elapsed in result.timings.values():
            self.assertGreaterEqual(elapsed, 0)

        self.assertGreater(
            result.timings["total_seconds"], 0
        )

    def test_matrix_cost(self):
        result = self.run_config(
            ExperimentConfig("M02", "R0-D", "original")
        )

        fit = result.matrix_cost["fit"]
        evaluation = result.matrix_cost["evaluation"]

        self.assertEqual(fit["rows"], 30)
        self.assertEqual(evaluation["rows"], 6)
        self.assertEqual(
            fit["columns"], evaluation["columns"]
        )
        self.assertEqual(fit["dtype"], "float32")
        self.assertGreater(fit["bytes"], 0)
        self.assertGreater(fit["nnz"], 0)
        self.assertGreaterEqual(fit["density"], 0)
        self.assertLessEqual(fit["density"], 1)

    def test_partition_fingerprints(self):
        original = self.run_config(
            ExperimentConfig("M02", "R0-D", "original")
        )

        balanced = self.run_config(
            ExperimentConfig("M02", "R0-D", "balanced")
        )

        self.assertEqual(
            original.evaluation_ids_sha256,
            balanced.evaluation_ids_sha256,
        )

        self.assertNotEqual(
            original.fit_ids_sha256,
            balanced.fit_ids_sha256,
        )

        self.assertEqual(
            len(original.fit_ids_sha256), 64
        )

    def test_report_generation(self):
        result = self.run_config(
            ExperimentConfig("M01", "R0-A", "original")
        )

        report = build_report(result)

        self.assertEqual(
            report["experiment_id"],
            result.config.experiment_id,
        )

        self.assertEqual(
            report["metrics"], result.metrics
        )

        with TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"

            save_report(result, path)

            content = path.read_text(encoding="utf-8")
            stored = json.loads(content)

            self.assertEqual(
                stored["experiment_id"],
                report["experiment_id"],
            )

            self.assertEqual(
                stored["confusion_matrix"],
                result.confusion_matrix.tolist(),
            )

            self.assertNotIn("/alpha", content)
            self.assertNotIn("/beta", content)
            self.assertNotIn("/gamma", content)

            with self.assertRaises(FileExistsError):
                save_report(result, path)


    def test_exact_pilot_partitions(self):
        evaluation = [
            record
            for index, record in enumerate(self.original)
            if index % 12 >= 10
        ]

        balanced_ids = {
            record.sample_id for record in self.balanced
        }

        def digest(records):
            content = json.dumps(
                [record.sample_id for record in records],
                separators=(",", ":"),
            )
            return hashlib.sha256(
                content.encode("utf-8")
            ).hexdigest()

        for config in pilot_configs():
            with self.subTest(config=config.experiment_id):
                fit = [
                    record
                    for index, record in enumerate(self.original)
                    if index % 12 < 10
                    and (
                        not config.use_balanced
                        or record.sample_id in balanced_ids
                    )
                ]

                result = self.run_config(config)

                self.assertEqual(
                    result.fit_ids_sha256,
                    digest(fit),
                )

                self.assertEqual(
                    result.evaluation_ids_sha256,
                    digest(evaluation),
                )

    def test_evaluation_excluded_from_vocabulary(self):
        records = {}

        for record in self.original:
            if development_fold(
                self.groups[record.sample_id]
            ) == 0:
                request = replace(
                    record.request,
                    query=FieldObservation(
                        CaptureState.PRESENT,
                        "evaluation-only",
                    ),
                )

                record = replace(record, request=request)

            records[record.sample_id] = record

        self.original = [
            records[r.sample_id] for r in self.original
        ]

        self.balanced = [
            records[r.sample_id] for r in self.balanced
        ]

        for treatment in ("original", "balanced"):
            with self.subTest(treatment=treatment):
                result = self.run_config(
                    ExperimentConfig(
                        "M02", "R0-D", treatment
                    )
                )

                self.assertIsNone(
                    result.vectorizer.vectorizers["query"]
                )

    def test_missing_fit_class_rejected(self):
        self.balanced = [
            record for record in self.balanced
            if record.target != AttackClass.XSS
        ]

        with patch(
            "src.training.TextVectorizer.fit_transform"
        ) as vectorizer_fit:

            with self.assertRaises(ValueError):
                self.run_config(
                    ExperimentConfig(
                        "M02", "R0-D", "balanced"
                    )
                )

            vectorizer_fit.assert_not_called()

    def test_missing_evaluation_class_metrics(self):
        removed = {
            record.sample_id
            for record in self.original
            if record.target == AttackClass.XSS
            and development_fold(
                self.groups[record.sample_id]
            ) == 0
        }

        self.assertTrue(removed)

        self.original = [
            record for record in self.original
            if record.sample_id not in removed
        ]

        self.balanced = [
            record for record in self.balanced
            if record.sample_id not in removed
        ]

        for sample_id in removed:
            del self.groups[sample_id]

        result = self.run_config(
            ExperimentConfig("M02", "R0-D", "original")
        )

        self.assertIsNone(result.metrics["macro_f1"])
        self.assertIsNone(
            result.metrics["balanced_accuracy"]
        )
        self.assertEqual(result.metrics["total"], 4)

    def test_training_preserves_inputs(self):
        original = self.original.copy()
        balanced = self.balanced.copy()
        groups = self.groups.copy()

        self.run_config(
            ExperimentConfig("M02", "R0-D", "balanced")
        )

        self.assertEqual(self.original, original)
        self.assertEqual(self.balanced, balanced)
        self.assertEqual(self.groups, groups)


    def test_development_configurations(self):
        configs = development_configs()

        self.assertEqual(len(configs), 30)

        self.assertEqual(
            len({c.experiment_id for c in configs}),
            30,
        )

        self.assertEqual(
            {c.holdout for c in configs},
            {0, 1, 2, 3, 4},
        )

        self.assertTrue(
            all(c.model_id == "M01" for c in configs)
        )

    def test_development_ngram_range(self):
        config = DevelopmentConfig("R0-B", "original", 0)

        result = self.run_config(config)

        self.assertEqual(config.ngram_range, (3, 5))
        self.assertEqual(
            result.vectorizer.ngram_range,
            (3, 5),
        )
        self.assertEqual(result.metrics["total"], 6)

    def test_alternative_holdout(self):
        config = DevelopmentConfig("R0-A", "original", 1)

        result = self.run_config(config)

        self.assertEqual(
            result.matrix_cost["fit"]["rows"], 6
        )

        self.assertEqual(
            result.metrics["total"], 30
        )

    def test_invalid_development_configuration(self):
        cases = (
            ("unknown", "original", 0),
            ("R0-A", "unknown", 0),
            ("R0-A", "original", -1),
            ("R0-A", "original", 5),
            ("R0-A", "original", True),
        )

        for arguments in cases:
            with self.subTest(arguments=arguments):
                with self.assertRaises(ValueError):
                    DevelopmentConfig(*arguments)


    def test_content_configurations(self):
        configs = content_configs()

        self.assertEqual(len(configs), 20)

        self.assertEqual(
            len({c.experiment_id for c in configs}),
            20,
        )

        for config in configs:
            self.assertTrue(config.content_only)
            self.assertFalse(config.include_method)

            expected = (
                (3, 5)
                if config.representation_id == "R0-C35"
                else (3, 3)
            )

            self.assertEqual(config.ngram_range, expected)

    def test_content_only_training(self):
        records = {}

        for record in self.original:
            request = record.request

            if development_fold(
                self.groups[record.sample_id]
            ) != 0:
                request = replace(
                    request,
                    query=FieldObservation(
                        CaptureState.PRESENT,
                        request.path.raw[1:],
                    ),
                )

            records[record.sample_id] = replace(
                record,
                request=request,
            )

        self.original = [
            records[r.sample_id] for r in self.original
        ]

        self.balanced = [
            records[r.sample_id] for r in self.balanced
        ]

        for representation in ("R0-C3", "R0-C35"):
            with self.subTest(representation=representation):
                result = self.run_config(
                    DevelopmentConfig(
                        representation, "original", 0
                    )
                )

                self.assertEqual(
                    result.vectorizer.fields,
                    ("query", "body"),
                )

                self.assertEqual(result.metrics["total"], 6)

                self.assertEqual(
                    result.matrix_cost["evaluation"]["zero_rows"],
                    6,
                )

    def test_empty_content_training(self):
        with self.assertRaisesRegex(
            ValueError, "Empty training representation"
        ):
            self.run_config(
                DevelopmentConfig(
                    "R0-C3", "original", 0
                )
            )

    def test_manual_configurations(self):
        configs = manual_configs()

        self.assertEqual(len(configs), 40)

        self.assertEqual(
            len({c.experiment_id for c in configs}),
            40,
        )

        self.assertEqual(
            {c.representation_id for c in configs},
            {"R1-A", "R1-B", "R1-C", "R1-D"},
        )

        self.assertTrue(
            all(c.model_id == "M01" for c in configs)
        )

        self.assertTrue(
            all(c.is_manual for c in configs)
        )

    @staticmethod
    def synthetic_manual_projection(
        request, *, representation_id
    ):
        size = len(manual_columns(representation_id))

        values = {
            "/alpha": 1.0,
            "/beta": 2.0,
            "/gamma": 3.0,
        }

        return (
            values[request.path.raw],
            *([None] * (size - 1)),
        )

    def test_manual_training_integration(self):
        with patch(
            "src.manual_representation.project_manual",
            side_effect=self.synthetic_manual_projection,
        ):
            for representation in (
                "R1-A", "R1-B", "R1-C", "R1-D"
            ):
                for treatment in ("original", "balanced"):
                    with self.subTest(
                        representation=representation,
                        treatment=treatment,
                    ):
                        result = self.run_config(
                            DevelopmentConfig(
                                representation,
                                treatment,
                                0,
                            )
                        )

                        self.assertIsInstance(
                            result.vectorizer,
                            ManualVectorizer,
                        )

                        self.assertEqual(
                            result.metrics["total"], 6
                        )

                        self.assertEqual(
                            result.estimator.representation_id,
                            "MAN-v1",
                        )

                        self.assertEqual(
                            result.vectorizer.n_features, 1
                        )

    def test_manual_report(self):
        with patch(
            "src.manual_representation.project_manual",
            side_effect=self.synthetic_manual_projection,
        ):
            result = self.run_config(
                DevelopmentConfig(
                    "R1-A", "original", 0
                )
            )

        report = build_report(result)
        configuration = report["configuration"]

        self.assertEqual(
            configuration["extractor_version"], "0.3"
        )

        self.assertEqual(
            configuration["nominal_features"], 30
        )

        self.assertEqual(
            len(configuration["selected_columns"]), 1
        )

        self.assertNotIn(
            "ngram_range", configuration
        )

    def test_hybrid_configurations(self):
        configs = hybrid_configs()

        self.assertEqual(len(configs), 20)

        self.assertEqual(
            len({c.experiment_id for c in configs}),
            20,
        )

        self.assertEqual(
            {c.representation_id for c in configs},
            {"R2-A", "R2-B"},
        )

        self.assertTrue(
            all(c.is_hybrid for c in configs)
        )

        self.assertTrue(
            all(c.model_id == "M01" for c in configs)
        )

    def test_hybrid_training_integration(self):
        with patch(
            "src.manual_representation.project_manual",
            side_effect=self.synthetic_manual_projection,
        ):
            for representation in ("R2-A", "R2-B"):
                for treatment in ("original", "balanced"):
                    with self.subTest(
                        representation=representation,
                        treatment=treatment,
                    ):
                        result = self.run_config(
                            DevelopmentConfig(
                                representation,
                                treatment,
                                0,
                            )
                        )

                        vectorizer = result.vectorizer

                        self.assertIsInstance(
                            vectorizer,
                            HybridVectorizer,
                        )

                        self.assertEqual(
                            result.metrics["total"], 6
                        )

                        self.assertEqual(
                            result.estimator.representation_id,
                            "HYB-v1",
                        )

                        self.assertEqual(
                            vectorizer.n_features,
                            vectorizer.text_vectorizer.n_features
                            + vectorizer.manual_vectorizer.n_features,
                        )

    def test_hybrid_report(self):
        with patch(
            "src.manual_representation.project_manual",
            side_effect=self.synthetic_manual_projection,
        ):
            result = self.run_config(
                DevelopmentConfig(
                    "R2-B", "original", 0
                )
            )

        configuration = build_report(result)["configuration"]

        self.assertEqual(
            configuration["text_representation"],
            "R0-A",
        )

        self.assertEqual(
            configuration["manual_representation"],
            "R1-C",
        )

        self.assertEqual(
            configuration["block_weights"],
            [1.0, 1.0],
        )

        self.assertEqual(
            configuration["normalization"],
            "l2_per_block",
        )

        self.assertEqual(
            configuration["text_features"]
            + configuration["manual_features"],
            result.vectorizer.n_features,
        )

    def test_context_configurations(self):
        configs = context_configs()

        self.assertEqual(len(configs), 40)

        self.assertEqual(
            len({c.experiment_id for c in configs}),
            40,
        )

        for config in configs:
            self.assertTrue(config.is_context)
            self.assertFalse(config.include_method)
            self.assertFalse(config.content_only)
            self.assertEqual(config.model_id, "M01")

    def test_context_field_selection(self):
        for config in context_configs():
            vectorizer = TextVectorizer(
                context_field=config.context_field,
                ngram_range=config.ngram_range,
            )

            self.assertEqual(
                vectorizer.fields,
                (config.context_field,),
            )

    def test_invalid_context_selection(self):
        cases = (
            {"context_field": "unknown"},
            {"context_field": "path", "content_only": True},
            {"context_field": "method", "include_method": True},
        )

        for arguments in cases:
            with self.subTest(arguments=arguments):
                with self.assertRaises(ValueError):
                    TextVectorizer(**arguments)

    def test_structural_configurations(self):
        configs = structural_configs()

        self.assertEqual(len(configs), 10)

        self.assertEqual(
            len({c.experiment_id for c in configs}),
            10,
        )

        self.assertTrue(
            all(c.is_structural for c in configs)
        )

        self.assertTrue(
            all(c.model_id == "M01" for c in configs)
        )

        self.assertEqual(
            {c.holdout for c in configs},
            set(range(5)),
        )

    def test_structural_training_integration(self):
        for treatment in ("original", "balanced"):
            with self.subTest(treatment=treatment):
                result = self.run_config(
                    DevelopmentConfig(
                        "R3-B", treatment, 0
                    )
                )

                self.assertIsInstance(
                    result.vectorizer,
                    StructuralVectorizer,
                )

                self.assertEqual(
                    result.metrics["total"], 6
                )

                self.assertEqual(
                    result.estimator.representation_id,
                    "STR-v1",
                )

                self.assertEqual(
                    result.vectorizer.n_features,
                    len(result.vectorizer.selected_columns)
                    + len(result.vectorizer.encoder.categories_[0]),
                )

    def test_structural_report(self):
        result = self.run_config(
            DevelopmentConfig(
                "R3-B", "original", 0
            )
        )

        configuration = build_report(result)["configuration"]

        self.assertTrue(
            configuration["diagnostic_only"]
        )

        self.assertEqual(
            configuration["method_encoding"],
            "one_hot",
        )

        self.assertEqual(
            configuration["length_unit"],
            "unicode_codepoints",
        )

        self.assertNotIn(
            "ngram_range", configuration
        )

    def test_tuning_training_integration(self):
        for model in ("M01", "M02"):
            for value in (0.1, 1.0, 10.0):
                with self.subTest(model=model, regularization=value):
                    result = self.run_config(
                        TuningConfig(
                            "R0-A", model, value, 0
                        )
                    )

                    self.assertEqual(
                        result.estimator.regularization_c,
                        value,
                    )

                    self.assertEqual(
                        result.metrics["total"], 6
                    )

                    self.assertEqual(
                        result.model_id, model
                    )

    def test_tuning_reference_equivalence(self):
        reference = self.run_config(
            DevelopmentConfig(
                "R0-A", "balanced", 0
            )
        )

        tuning = self.run_config(
            TuningConfig(
                "R0-A", "M01", 1.0, 0
            )
        )

        self.assertEqual(
            reference.fit_ids_sha256,
            tuning.fit_ids_sha256,
        )

        self.assertEqual(
            reference.evaluation_ids_sha256,
            tuning.evaluation_ids_sha256,
        )

        self.assertEqual(
            reference.vectorizer.layout_hash,
            tuning.vectorizer.layout_hash,
        )

        self.assertEqual(
            reference.metrics,
            tuning.metrics,
        )

    def test_tuning_report(self):
        result = self.run_config(
            TuningConfig(
                "R0-D", "M02", 10.0, 0
            )
        )

        configuration = build_report(result)["configuration"]

        self.assertEqual(
            configuration["regularization_c"], 10.0
        )

        self.assertEqual(
            configuration["model_id"], "M02"
        )

        self.assertEqual(
            configuration["treatment"], "balanced"
        )

        self.assertEqual(
            configuration["ngram_range"], [3, 3]
        )
