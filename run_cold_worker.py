
import argparse
import json
import os
import subprocess
import sys

from pathlib import Path
from time import perf_counter_ns

import numpy as np

from threadpoolctl import (
    threadpool_info,
    threadpool_limits,
)

from src.artifacts import load_bundle

from src.benchmark import (
    COLD_REPETITIONS,
    THREAD_COUNTS,
)

from src.contracts import (
    CaptureState,
    FieldObservation,
    HttpRequest,
)

from src.memory import memory_statistics


def cold_request() -> HttpRequest:

    # Solicitud sintetica fija para todos los candidatos.
    return HttpRequest(
        method=FieldObservation(
            CaptureState.PRESENT, "GET"
        ),
        path=FieldObservation(
            CaptureState.PRESENT, "/example"
        ),
        query=FieldObservation(
            CaptureState.EMPTY, ""
        ),
        body=FieldObservation(
            CaptureState.ABSENT, None
        ),
    )


def execute_worker(
    directory: Path,
    *,
    manifest_sha256: str,
    threads: int,
) -> dict:

    if threads not in THREAD_COUNTS:
        raise ValueError("Unsupported thread count")

    request = cold_request()

    with threadpool_limits(limits=threads):

        pools = threadpool_info()

        if not pools or any(
            pool["num_threads"] != threads
            for pool in pools
        ):
            raise RuntimeError("Thread limit mismatch")

        # Carga, integridad y deserializacion.
        start = perf_counter_ns()

        bundle = load_bundle(
            directory,
            expected_manifest_sha256=manifest_sha256,
        )

        loaded = perf_counter_ns()

        # Primera inferencia sin calentamiento.
        batch = bundle.vectorizer.transform(
            [request]
        )

        predictions = bundle.estimator.predict(batch)

        finished = perf_counter_ns()

        if len(predictions) != 1:
            raise RuntimeError("Invalid inference output")

        return {
            "experiment_id": bundle.experiment_id,
            "manifest_sha256": manifest_sha256,
            "threads": threads,
            "load_ns": loaded - start,
            "first_inference_ns": finished - loaded,
            "load_and_inference_ns": finished - start,
            "memory": memory_statistics(),
            "threadpools": pools,
        }


def measure_cold_starts(
    directory: Path,
    *,
    manifest_sha256: str,
    threads: int,
) -> dict:

    if type(threads) is not int or threads not in THREAD_COUNTS:
        raise ValueError("Unsupported thread count")

    directory = directory.resolve()

    environment = os.environ.copy()

    for variable in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        environment[variable] = str(threads)

    worker = Path(__file__).resolve()

    measurements = []

    for repetition in range(COLD_REPETITIONS):

        # Cada repeticion utiliza un proceso nuevo.
        command = [
            sys.executable,
            str(worker),
            "--directory", str(directory),
            "--manifest-sha256", manifest_sha256,
            "--threads", str(threads),
        ]

        start = perf_counter_ns()

        process = subprocess.run(
            command,
            cwd=worker.parent,
            env=environment,
            capture_output=True,
            text=True,
            check=True,
            timeout=120,
        )

        elapsed = perf_counter_ns() - start

        result = json.loads(process.stdout)

        if result["manifest_sha256"] != manifest_sha256:
            raise RuntimeError("Manifest identity mismatch")

        if result["threads"] != threads:
            raise RuntimeError("Thread count mismatch")

        result["repetition"] = repetition + 1

        result["process_wall_ns"] = elapsed

        measurements.append(result)

    statistics = {}

    for field in (
        "load_ns",
        "first_inference_ns",
        "load_and_inference_ns",
        "process_wall_ns",
    ):
        values = np.asarray([
            item[field]
            for item in measurements
        ], dtype=np.float64) / 1_000_000

        if not np.all(np.isfinite(values)) or np.any(values <= 0):
            raise RuntimeError("Invalid cold start duration")

        statistics[field.removesuffix("_ns")] = {
            "mean_ms": float(np.mean(values)),
            "p50_ms": float(np.percentile(values, 50)),
            "p95_ms": float(np.percentile(values, 95)),
            "p99_ms": float(np.percentile(values, 99)),
            "min_ms": float(np.min(values)),
            "max_ms": float(np.max(values)),
        }

    memory_values = [
        item["memory"]["peak_rss_mib"]
        for item in measurements
    ]

    return {
        "threads": threads,
        "repetitions": COLD_REPETITIONS,
        "manifest_sha256": manifest_sha256,
        "statistics": statistics,
        "mean_peak_rss_mib": float(
            np.mean(memory_values)
        ),
        "max_peak_rss_mib": max(memory_values),
        "measurements": measurements,
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--directory",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--manifest-sha256",
        required=True,
    )

    parser.add_argument(
        "--threads",
        type=int,
        choices=THREAD_COUNTS,
        required=True,
    )

    arguments = parser.parse_args()

    result = execute_worker(
        arguments.directory,
        manifest_sha256=arguments.manifest_sha256,
        threads=arguments.threads,
    )

    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
