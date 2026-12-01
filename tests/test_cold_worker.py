
import json
import unittest

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from run_cold_worker import (
    cold_request,
    execute_worker,
    measure_cold_starts,
)

from src.contracts import CaptureState


class TestColdWorker(unittest.TestCase):

    def setUp(self):
        self.directory = Path("models/example")
        self.manifest_hash = "a" * 64

    def worker_response(self):
        return {
            "experiment_id": "synthetic",
            "manifest_sha256": self.manifest_hash,
            "threads": 1,
            "load_ns": 10_000_000,
            "first_inference_ns": 2_000_000,
            "load_and_inference_ns": 12_000_000,
            "memory": {
                "peak_rss_mib": 100.0,
            },
            "threadpools": [],
        }

    def test_fixed_request(self):
        first = cold_request()
        second = cold_request()

        self.assertEqual(first, second)
        self.assertEqual(first.method.raw, "GET")
        self.assertEqual(first.path.raw, "/example")
        self.assertEqual(
            first.query.state,
            CaptureState.EMPTY,
        )
        self.assertEqual(
            first.body.state,
            CaptureState.ABSENT,
        )

    def test_invalid_thread_count(self):
        for threads in (0, -1, 2, 16, True, "1"):

            with self.subTest(threads=threads):
                with self.assertRaises(ValueError):
                    measure_cold_starts(
                        self.directory,
                        manifest_sha256=self.manifest_hash,
                        threads=threads,
                    )

    def test_independent_process_invocations(self):

        response = SimpleNamespace(
            stdout=json.dumps(self.worker_response())
        )

        with patch(
            "run_cold_worker.subprocess.run",
            return_value=response,
        ) as run:

            result = measure_cold_starts(
                self.directory,
                manifest_sha256=self.manifest_hash,
                threads=1,
            )

        self.assertEqual(run.call_count, 20)
        self.assertEqual(result["repetitions"], 20)

        self.assertEqual(
            [
                entry["repetition"]
                for entry in result["measurements"]
            ],
            list(range(1, 21)),
        )

    def test_thread_environment(self):

        response = SimpleNamespace(
            stdout=json.dumps(self.worker_response())
        )

        with patch(
            "run_cold_worker.subprocess.run",
            return_value=response,
        ) as run:

            measure_cold_starts(
                self.directory,
                manifest_sha256=self.manifest_hash,
                threads=1,
            )

        for call in run.call_args_list:

            environment = call.kwargs["env"]

            for variable in (
                "OPENBLAS_NUM_THREADS",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "BLIS_NUM_THREADS",
            ):
                self.assertEqual(
                    environment[variable], "1"
                )

            self.assertTrue(call.kwargs["check"])
            self.assertEqual(call.kwargs["timeout"], 120)

    def test_cold_statistics(self):

        response = SimpleNamespace(
            stdout=json.dumps(self.worker_response())
        )

        with patch(
            "run_cold_worker.subprocess.run",
            return_value=response,
        ), patch(
            "run_cold_worker.perf_counter_ns",
            side_effect=[
                value
                for index in range(20)
                for value in (
                    index * 100_000_000,
                    index * 100_000_000 + 50_000_000,
                )
            ],
        ):

            result = measure_cold_starts(
                self.directory,
                manifest_sha256=self.manifest_hash,
                threads=1,
            )

        expected = {
            "load": 10.0,
            "first_inference": 2.0,
            "load_and_inference": 12.0,
            "process_wall": 50.0,
        }

        for field, value in expected.items():

            statistics = result["statistics"][field]

            for metric in (
                "mean_ms",
                "p50_ms",
                "p95_ms",
                "p99_ms",
                "min_ms",
                "max_ms",
            ):
                self.assertAlmostEqual(
                    statistics[metric], value
                )

        self.assertEqual(
            result["mean_peak_rss_mib"], 100.0
        )

        self.assertEqual(
            result["max_peak_rss_mib"], 100.0
        )

    def test_manifest_identity_mismatch(self):

        payload = self.worker_response()
        payload["manifest_sha256"] = "b" * 64

        with patch(
            "run_cold_worker.subprocess.run",
            return_value=SimpleNamespace(
                stdout=json.dumps(payload)
            ),
        ):
            with self.assertRaisesRegex(
                RuntimeError,
                "Manifest identity mismatch",
            ):
                measure_cold_starts(
                    self.directory,
                    manifest_sha256=self.manifest_hash,
                    threads=1,
                )

    def test_thread_identity_mismatch(self):

        payload = self.worker_response()
        payload["threads"] = 12

        with patch(
            "run_cold_worker.subprocess.run",
            return_value=SimpleNamespace(
                stdout=json.dumps(payload)
            ),
        ):
            with self.assertRaisesRegex(
                RuntimeError,
                "Thread count mismatch",
            ):
                measure_cold_starts(
                    self.directory,
                    manifest_sha256=self.manifest_hash,
                    threads=1,
                )

    def test_invalid_duration(self):

        payload = self.worker_response()
        payload["load_ns"] = 0

        with patch(
            "run_cold_worker.subprocess.run",
            return_value=SimpleNamespace(
                stdout=json.dumps(payload)
            ),
        ):
            with self.assertRaisesRegex(
                RuntimeError,
                "Invalid cold start duration",
            ):
                measure_cold_starts(
                    self.directory,
                    manifest_sha256=self.manifest_hash,
                    threads=1,
                )

    def test_worker_invalid_threads(self):

        with self.assertRaises(ValueError):
            execute_worker(
                self.directory,
                manifest_sha256=self.manifest_hash,
                threads=0,
            )
