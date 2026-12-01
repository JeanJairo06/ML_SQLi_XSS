
import hashlib
import json
import tempfile
import unittest

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from run_benchmark import (
    build_conditions,
    verify_artifacts,
    prepare_workloads,
    thread_environment,
    run_warm,
    run_cold,
)

from run_cold_worker import cold_request
from src.training import fingerprint_records


class TestBenchmarkRunner(unittest.TestCase):

    def setUp(self):

        self.entries = [
            {
                "artifact_id": f"{candidate}-B{fold}",
                "candidate_id": candidate,
                "fold": fold,
            }
            for candidate in ("F01", "F02", "F03")
            for fold in range(5)
        ]

        self.directory = Path("models/example")

        self.entry = {
            "artifact_id": "F01-B0",
            "reference_experiment_id": "synthetic",
            "manifest_sha256": "a" * 64,
        }

        self.workload = {
            "content": b"[]",
            "sha256": "b" * 64,
        }

    def test_official_condition_coverage(self):

        conditions = build_conditions(
            self.entries, "official"
        )

        self.assertEqual(len(conditions), 530)
        self.assertEqual(len(set(conditions)), 530)

        warm = [
            item for item in conditions
            if item[1] == "warm"
        ]

        cold = [
            item for item in conditions
            if item[1] == "cold"
        ]

        self.assertEqual(len(warm), 500)
        self.assertEqual(len(cold), 30)

        self.assertEqual(
            conditions,
            build_conditions(self.entries, "official"),
        )

        f01_selected = [
            item for item in conditions
            if item[0] == "F01-B0"
        ]

        f02_selected = [
            item for item in conditions
            if item[0] == "F02-B0"
        ]

        f03_selected = [
            item for item in conditions
            if item[0] == "F03-B0"
        ]

        self.assertEqual(len(f01_selected), 38)
        self.assertEqual(len(f02_selected), 34)
        self.assertEqual(len(f03_selected), 34)

        validation = [
            item for item in conditions
            if item[4] == "json_validation"
        ]

        self.assertEqual(len(validation), 20)

        self.assertTrue(
            all(
                item[0].startswith("F01-")
                and item[2] == 1
                for item in validation
            )
        )

    def test_smoke_condition_coverage(self):

        conditions = build_conditions(
            self.entries, "smoke"
        )

        self.assertEqual(len(conditions), 4)

        self.assertEqual(
            set(conditions),
            {
                ("F01-B0", "warm", 1, 1, "pipeline"),
                ("F01-B0", "cold", 1, 1, "startup"),
                ("F01-B0", "warm", 1, 1, "json_validation"),
                ("F01-B0", "warm", 1, 1, "json_pipeline"),
            },
        )

    def test_thread_environment(self):

        for threads in (1, 12):

            environment = thread_environment(threads)

            for variable in (
                "OPENBLAS_NUM_THREADS",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "BLIS_NUM_THREADS",
            ):
                self.assertEqual(
                    environment[variable],
                    str(threads),
                )

    def test_invalid_index_integrity(self):

        with tempfile.TemporaryDirectory() as tmp:

            directory = Path(tmp)

            (directory / "index.json").write_bytes(b"[]")

            with self.assertRaisesRegex(
                RuntimeError,
                "Artifact index integrity mismatch",
            ):
                verify_artifacts(
                    directory,
                    "a" * 64,
                )

    def workload_fixture(self):

        records = []
        groups = {}

        for fold in range(5):

            for index in range(3):

                sample_id = f"{fold * 3 + index:064x}"

                records.append(
                    SimpleNamespace(
                        sample_id=sample_id,
                        request=cold_request(),
                    )
                )

                groups[sample_id] = str(fold)

        for entry in self.entries:

            selected = [
                record
                for record in records
                if int(groups[record.sample_id])
                == entry["fold"]
            ]

            entry["evaluation_ids_sha256"] = (
                fingerprint_records(selected)
            )

            entry["evaluation_rows"] = len(selected)

        return records, groups

    @patch("run_benchmark.WORKLOAD_SIZE", 2)
    def test_deterministic_workloads(self):

        records, groups = self.workload_fixture()

        with (
            patch(
                "run_benchmark.load_dataset",
                return_value=records,
            ),
            patch(
                "run_benchmark.load_train_groups",
                return_value=groups,
            ),
            patch(
                "run_benchmark.development_fold",
                side_effect=int,
            ),
        ):

            first = prepare_workloads(
                Path("dataset.jsonl"),
                Path("groups.csv"),
                self.entries,
            )

            second = prepare_workloads(
                Path("dataset.jsonl"),
                Path("groups.csv"),
                self.entries,
            )

        self.assertEqual(first, second)
        self.assertEqual(set(first), set(range(5)))

        for workload in first.values():

            self.assertEqual(workload["samples"], 2)

            self.assertEqual(
                hashlib.sha256(
                    workload["content"]
                ).hexdigest(),
                workload["sha256"],
            )

            envelopes = json.loads(workload["content"])

            self.assertEqual(len(envelopes), 2)

            for envelope in envelopes:

                self.assertEqual(
                    set(envelope),
                    {"contract_version", "predictors"},
                )

    @patch("run_benchmark.WORKLOAD_SIZE", 2)
    def test_partition_identity_mismatch(self):

        records, groups = self.workload_fixture()

        self.entries[0]["evaluation_ids_sha256"] = "invalid"

        with (
            patch(
                "run_benchmark.load_dataset",
                return_value=records,
            ),
            patch(
                "run_benchmark.load_train_groups",
                return_value=groups,
            ),
            patch(
                "run_benchmark.development_fold",
                side_effect=int,
            ),
        ):

            with self.assertRaisesRegex(
                RuntimeError,
                "Evaluation partition mismatch",
            ):
                prepare_workloads(
                    Path("dataset.jsonl"),
                    Path("groups.csv"),
                    self.entries,
                )

    def warm_response(self):

        return {
            "experiment_id": "synthetic",
            "manifest_sha256": "a" * 64,
            "workload_sha256": "b" * 64,
            "threads": 1,
            "stage": "pipeline",
            "measurements": {
                "batch_size": 1,
                "warmup": 20,
                "repetitions": 100,
                "total_requests": 100,
                "durations_ns": [1000] * 100,
            },
        }

    def test_warm_worker_integration(self):

        response = self.warm_response()

        process = SimpleNamespace(
            returncode=0,
            stdout=json.dumps(response).encode("utf-8"),
        )

        with patch(
            "run_benchmark.subprocess.run",
            return_value=process,
        ) as run:

            result = run_warm(
                self.directory,
                self.entry,
                self.workload,
                1,
                1,
                "pipeline",
            )

        self.assertEqual(result, response)

        self.assertEqual(
            run.call_args.kwargs["input"],
            self.workload["content"],
        )

    def test_warm_worker_rejects_invalid_response(self):

        cases = (
            ("experiment_id", "unexpected"),
            ("manifest_sha256", "invalid"),
            ("workload_sha256", "invalid"),
            ("threads", 12),
            ("stage", "prediction"),
            ("measurements", {
                "batch_size": 1,
                "warmup": 20,
                "repetitions": 99,
                "total_requests": 99,
                "durations_ns": [1000] * 99,
            }),
        )

        for field, value in cases:

            with self.subTest(field=field):

                response = self.warm_response()
                response[field] = value

                process = SimpleNamespace(
                    returncode=0,
                    stdout=json.dumps(
                        response
                    ).encode("utf-8"),
                )

                with patch(
                    "run_benchmark.subprocess.run",
                    return_value=process,
                ):

                    with self.assertRaises(RuntimeError):

                        run_warm(
                            self.directory,
                            self.entry,
                            self.workload,
                            1,
                            1,
                            "pipeline",
                        )

    def cold_response(self):

        return {
            "measurements": [
                {
                    "experiment_id": "synthetic",
                    "load_ns": 1000,
                    "first_inference_ns": 200,
                    "load_and_inference_ns": 1200,
                    "threadpools": [
                        {
                            "num_threads": 1,
                            "filepath": "local",
                        }
                    ],
                }
                for _ in range(20)
            ]
        }

    def test_cold_worker_integration(self):

        response = self.cold_response()

        with patch(
            "run_benchmark.measure_cold_starts",
            return_value=response,
        ):

            result = run_cold(
                self.directory,
                self.entry,
                1,
            )

        self.assertEqual(
            len(result["measurements"]),
            20,
        )

        for item in result["measurements"]:

            self.assertNotIn(
                "filepath",
                item["threadpools"][0],
            )

    def test_cold_duration_reconciliation(self):

        response = self.cold_response()

        response["measurements"][0][
            "load_and_inference_ns"
        ] = 1500

        with patch(
            "run_benchmark.measure_cold_starts",
            return_value=response,
        ):

            with self.assertRaisesRegex(
                RuntimeError,
                "Cold duration reconciliation mismatch",
            ):

                run_cold(
                    self.directory,
                    self.entry,
                    1,
                )
