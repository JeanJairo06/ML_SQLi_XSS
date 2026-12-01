
import unittest

from unittest.mock import patch

from src.benchmark import (
    BATCH_SIZES,
    THREAD_COUNTS,
    WARMUP,
    REPETITIONS,
    COLD_REPETITIONS,
    BENCHMARK_SEED,
    make_batch_indices,
    measure_batches,
)


class TestBenchmark(unittest.TestCase):

    def test_fixed_protocol(self):
        self.assertEqual(BATCH_SIZES, (1, 32, 128, 512))
        self.assertEqual(THREAD_COUNTS, (1, 12))
        self.assertEqual(WARMUP, 20)
        self.assertEqual(REPETITIONS, 100)
        self.assertEqual(COLD_REPETITIONS, 20)
        self.assertEqual(BENCHMARK_SEED, 20261201)

    def test_deterministic_batches(self):
        first = make_batch_indices(1000, 32)
        second = make_batch_indices(1000, 32)

        self.assertEqual(first, second)

    def test_batch_dimensions(self):
        for size in BATCH_SIZES:
            with self.subTest(batch_size=size):
                batches = make_batch_indices(1000, size)

                self.assertEqual(
                    len(batches),
                    WARMUP + REPETITIONS,
                )

                for batch in batches:
                    self.assertEqual(len(batch), size)
                    self.assertEqual(len(set(batch)), size)

                    self.assertTrue(
                        all(0 <= index < 1000 for index in batch)
                    )

    def test_invalid_batch_parameters(self):
        cases = (
            (0, 1),
            (-1, 1),
            (True, 1),
            (100, 0),
            (100, 101),
            (100, True),
        )

        for population, size in cases:
            with self.subTest(population=population, size=size):
                with self.assertRaises(ValueError):
                    make_batch_indices(population, size)

    def test_invalid_sampling_parameters(self):
        cases = (
            {"warmup": -1},
            {"warmup": True},
            {"repetitions": 0},
            {"repetitions": True},
            {"seed": "20261201"},
        )

        for options in cases:
            with self.subTest(options=options):
                with self.assertRaises(ValueError):
                    make_batch_indices(100, 10, **options)

    def test_warmup_exclusion(self):
        calls = []

        def operation(batch):
            calls.append(batch)

        batches = ((1,), (2,), (3,), (4,))

        with patch(
            "src.benchmark.perf_counter_ns",
            side_effect=(
                0, 1_000_000,
                2_000_000, 4_000_000,
            ),
        ):
            result = measure_batches(
                operation,
                batches,
                warmup=2,
            )

        self.assertEqual(calls, list(batches))
        self.assertEqual(result["warmup"], 2)
        self.assertEqual(result["repetitions"], 2)

        self.assertEqual(
            result["durations_ns"],
            [1_000_000, 2_000_000],
        )

    def test_latency_statistics(self):
        with patch(
            "src.benchmark.perf_counter_ns",
            side_effect=(
                0, 1_000_000,
                2_000_000, 4_000_000,
                5_000_000, 8_000_000,
                9_000_000, 13_000_000,
            ),
        ):
            result = measure_batches(
                lambda batch: None,
                ((1,), (2,), (3,), (4,)),
                warmup=0,
            )

        self.assertAlmostEqual(
            result["mean_latency_ms"], 2.5
        )

        self.assertAlmostEqual(
            result["p50_latency_ms"], 2.5
        )

        self.assertAlmostEqual(
            result["p95_latency_ms"], 3.85
        )

        self.assertAlmostEqual(
            result["p99_latency_ms"], 3.97
        )

        self.assertEqual(result["min_latency_ms"], 1.0)
        self.assertEqual(result["max_latency_ms"], 4.0)

    def test_throughput_calculation(self):
        with patch(
            "src.benchmark.perf_counter_ns",
            side_effect=(
                0, 10_000_000,
                20_000_000, 30_000_000,
            ),
        ):
            result = measure_batches(
                lambda batch: None,
                ((1, 2, 3, 4), (5, 6, 7, 8)),
                warmup=0,
            )

        self.assertEqual(result["total_requests"], 8)

        self.assertAlmostEqual(
            result["total_seconds"], 0.02
        )

        self.assertAlmostEqual(
            result["throughput_requests_per_second"],
            400.0,
        )

    def test_inconsistent_batches(self):
        with self.assertRaises(ValueError):
            measure_batches(
                lambda batch: None,
                ((1,), (2, 3)),
                warmup=0,
            )

    def test_invalid_operation(self):
        with self.assertRaises(ValueError):
            measure_batches(
                None,
                ((1,),),
                warmup=0,
            )

    def test_invalid_warmup(self):
        for value in (-1, 2, True):
            with self.subTest(warmup=value):
                with self.assertRaises(ValueError):
                    measure_batches(
                        lambda batch: None,
                        ((1,), (2,)),
                        warmup=value,
                    )

    def test_invalid_duration(self):
        with patch(
            "src.benchmark.perf_counter_ns",
            side_effect=(100, 100),
        ):
            with self.assertRaises(RuntimeError):
                measure_batches(
                    lambda batch: None,
                    ((1,),),
                    warmup=0,
                )

    def test_operation_error_propagation(self):
        def operation(batch):
            raise RuntimeError("Synthetic failure")

        with self.assertRaisesRegex(
            RuntimeError,
            "Synthetic failure",
        ):
            measure_batches(
                operation,
                ((1,),),
                warmup=0,
            )
