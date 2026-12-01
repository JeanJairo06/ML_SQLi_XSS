
import hashlib
import json
import unittest

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from src.benchmark import measure_batches

from src.contracts import (
    HTTP_CONTRACT_VERSION,
    CaptureState,
)

from run_warm_worker import (
    load_workload,
    execute_worker,
    encode_request,
    parse_messages,
)


class TestWarmWorker(unittest.TestCase):

    def setUp(self):

        self.directory = Path("models/example")
        self.manifest_hash = "a" * 64

        self.envelope = {
            "contract_version": HTTP_CONTRACT_VERSION,
            "predictors": {
                "method": {
                    "state": "present",
                    "raw": "GET",
                },
                "path": {
                    "state": "present",
                    "raw": "/example",
                },
                "query": {
                    "state": "empty",
                    "raw": "",
                },
                "body": {
                    "state": "absent",
                    "raw": None,
                },
            },
        }

        self.content = json.dumps(
            [self.envelope, self.envelope]
        ).encode("utf-8")

        self.workload_hash = self.digest(
            self.content
        )

    def digest(self, content):
        return hashlib.sha256(content).hexdigest()

    def test_preparation_outside_timer(self):

        events = []

        def prepare(batch):
            events.append("prepare")
            return batch

        def operation(batch):
            events.append("operation")

        def clock():
            events.append("clock")
            return len(events) * 1000

        with patch(
            "src.benchmark.perf_counter_ns",
            side_effect=clock,
        ):
            result = measure_batches(
                operation,
                ((1,), (2,)),
                warmup=1,
                prepare=prepare,
            )

        self.assertEqual(
            events,
            [
                "prepare",
                "operation",
                "prepare",
                "clock",
                "operation",
                "clock",
            ],
        )

        self.assertEqual(
            result["durations_ns"],
            [2000],
        )

    def test_invalid_preparation(self):

        with self.assertRaises(ValueError):
            measure_batches(
                lambda batch: None,
                ((1,),),
                warmup=0,
                prepare=123,
            )

    @patch("run_warm_worker.WORKLOAD_SIZE", 2)
    def test_valid_workload(self):

        requests = load_workload(
            self.content,
            expected_sha256=self.workload_hash,
        )

        self.assertEqual(len(requests), 2)
        self.assertEqual(requests[0], requests[1])

        self.assertEqual(
            requests[0].method.raw, "GET"
        )

        self.assertEqual(
            requests[0].body.state,
            CaptureState.ABSENT,
        )

    def test_workload_integrity_mismatch(self):

        with self.assertRaisesRegex(
            ValueError,
            "Workload integrity mismatch",
        ):
            load_workload(
                self.content,
                expected_sha256="b" * 64,
            )

    @patch("run_warm_worker.WORKLOAD_SIZE", 3)
    def test_invalid_workload_size(self):

        with self.assertRaisesRegex(
            ValueError,
            "Invalid workload size",
        ):
            load_workload(
                self.content,
                expected_sha256=self.workload_hash,
            )

    @patch("run_warm_worker.WORKLOAD_SIZE", 2)
    def test_invalid_envelope(self):

        self.envelope["contract_version"] = "invalid"

        content = json.dumps(
            [self.envelope, self.envelope]
        ).encode("utf-8")

        with self.assertRaises(ValueError):
            load_workload(
                content,
                expected_sha256=self.digest(content),
            )

    @patch("run_warm_worker.WORKLOAD_SIZE", 2)
    def test_duplicate_json_keys(self):

        content = self.content.replace(
            b'"contract_version":',
            b'"contract_version": "duplicate", '
            b'"contract_version":',
            1,
        )

        with self.assertRaises(ValueError):
            load_workload(
                content,
                expected_sha256=self.digest(content),
            )

    @patch("run_warm_worker.WORKLOAD_SIZE", 2)
    @patch("run_warm_worker.WARMUP", 1)
    @patch("run_warm_worker.REPETITIONS", 2)
    def test_independent_stages(self):

        requests = load_workload(
            self.content,
            expected_sha256=self.workload_hash,
        )

        for stage in (
            "vectorization",
            "prediction",
            "pipeline",
        ):

            with self.subTest(stage=stage):

                matrix = object()

                vectorizer = Mock()
                vectorizer.transform.return_value = matrix

                estimator = Mock()

                bundle = SimpleNamespace(
                    experiment_id="synthetic",
                    vectorizer=vectorizer,
                    estimator=estimator,
                )

                with (
                    patch(
                        "run_warm_worker.load_bundle",
                        return_value=bundle,
                    ),
                    patch(
                        "run_warm_worker.threadpool_limits"
                    ),
                    patch(
                        "run_warm_worker.threadpool_info",
                        return_value=[
                            {
                                "num_threads": 1,
                                "filepath": "local",
                            }
                        ],
                    ),
                    patch(
                        "run_warm_worker.memory_statistics",
                        return_value={
                            "peak_rss_mib": 100.0
                        },
                    ),
                    patch(
                        "src.benchmark.perf_counter_ns",
                        side_effect=(
                            0, 1000, 2000, 3000
                        ),
                    ),
                ):

                    result = execute_worker(
                        self.directory,
                        requests,
                        manifest_sha256=self.manifest_hash,
                        workload_sha256=self.workload_hash,
                        threads=1,
                        batch_size=1,
                        stage=stage,
                    )

                self.assertEqual(
                    vectorizer.transform.call_count,
                    3,
                )

                expected_predictions = (
                    0 if stage == "vectorization" else 3
                )

                self.assertEqual(
                    estimator.predict.call_count,
                    expected_predictions,
                )

                for call in estimator.predict.call_args_list:
                    self.assertIs(call.args[0], matrix)

                self.assertEqual(
                    result["stage"], stage
                )

                self.assertEqual(
                    result["measurements"]["repetitions"],
                    2,
                )

                self.assertNotIn(
                    "filepath",
                    result["threadpools"][0],
                )

    @patch("run_warm_worker.WORKLOAD_SIZE", 2)
    def test_json_roundtrip(self):

        requests = load_workload(
            self.content,
            expected_sha256=self.workload_hash,
        )

        messages = tuple(
            encode_request(request)
            for request in requests
        )

        restored = parse_messages(messages)

        self.assertEqual(restored, requests)

        self.assertTrue(
            all(
                isinstance(message, bytes)
                for message in messages
            )
        )

    def test_json_rejects_invalid_message(self):

        self.envelope["contract_version"] = "invalid"

        message = json.dumps(
            self.envelope
        ).encode("utf-8")

        with self.assertRaises(ValueError):
            parse_messages((message,))

    @patch("run_warm_worker.WORKLOAD_SIZE", 2)
    @patch("run_warm_worker.WARMUP", 1)
    @patch("run_warm_worker.REPETITIONS", 2)
    def test_json_stages(self):

        requests = load_workload(
            self.content,
            expected_sha256=self.workload_hash,
        )

        for stage in (
            "json_validation",
            "json_pipeline",
        ):

            with self.subTest(stage=stage):

                matrix = object()

                vectorizer = Mock()
                vectorizer.transform.return_value = matrix

                estimator = Mock()

                bundle = SimpleNamespace(
                    experiment_id="synthetic",
                    vectorizer=vectorizer,
                    estimator=estimator,
                )

                with (
                    patch(
                        "run_warm_worker.load_bundle",
                        return_value=bundle,
                    ),
                    patch(
                        "run_warm_worker.threadpool_limits"
                    ),
                    patch(
                        "run_warm_worker.threadpool_info",
                        return_value=[
                            {"num_threads": 1}
                        ],
                    ),
                    patch(
                        "run_warm_worker.memory_statistics",
                        return_value={
                            "peak_rss_mib": 100.0
                        },
                    ),
                    patch(
                        "run_warm_worker.parse_messages",
                        wraps=parse_messages,
                    ) as parser,
                    patch(
                        "src.benchmark.perf_counter_ns",
                        side_effect=(
                            0, 1000, 2000, 3000
                        ),
                    ),
                ):

                    result = execute_worker(
                        self.directory,
                        requests,
                        manifest_sha256=self.manifest_hash,
                        workload_sha256=self.workload_hash,
                        threads=1,
                        batch_size=1,
                        stage=stage,
                    )

                self.assertEqual(
                    parser.call_count, 3
                )

                expected = (
                    3 if stage == "json_pipeline"
                    else 0
                )

                self.assertEqual(
                    vectorizer.transform.call_count,
                    expected,
                )

                self.assertEqual(
                    estimator.predict.call_count,
                    expected,
                )

                self.assertEqual(
                    result["stage"],
                    stage,
                )

                self.assertEqual(
                    result["measurements"]["repetitions"],
                    2,
                )

    def test_invalid_conditions(self):

        cases = (
            {"threads": 0},
            {"threads": True},
            {"batch_size": 16},
            {"batch_size": True},
            {"stage": "invalid"},
        )

        for case in cases:

            with self.subTest(case=case):

                options = {
                    "threads": 1,
                    "batch_size": 1,
                    "stage": "pipeline",
                }

                options.update(case)

                with self.assertRaises(ValueError):

                    execute_worker(
                        self.directory,
                        (),
                        manifest_sha256=self.manifest_hash,
                        workload_sha256=self.workload_hash,
                        **options,
                    )

    @patch("run_warm_worker.WORKLOAD_SIZE", 2)
    def test_thread_limit_mismatch(self):

        requests = load_workload(
            self.content,
            expected_sha256=self.workload_hash,
        )

        with (
            patch("run_warm_worker.load_bundle"),
            patch("run_warm_worker.threadpool_limits"),
            patch(
                "run_warm_worker.threadpool_info",
                return_value=[{"num_threads": 12}],
            ),
        ):

            with self.assertRaisesRegex(
                RuntimeError,
                "Thread limit mismatch",
            ):

                execute_worker(
                    self.directory,
                    requests,
                    manifest_sha256=self.manifest_hash,
                    workload_sha256=self.workload_hash,
                    threads=1,
                    batch_size=1,
                    stage="pipeline",
                )
