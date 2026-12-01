
from random import Random
from time import perf_counter_ns

import numpy as np


BATCH_SIZES = (1, 32, 128, 512)
THREAD_COUNTS = (1, 12)

WARMUP = 20
REPETITIONS = 100
COLD_REPETITIONS = 20
BENCHMARK_SEED = 20261201


def make_batch_indices(
    population: int,
    batch_size: int,
    *,
    seed: int = BENCHMARK_SEED,
    warmup: int = WARMUP,
    repetitions: int = REPETITIONS,
) -> tuple[tuple[int, ...], ...]:

    # Validar las dimensiones de la carga.
    if type(population) is not int or population <= 0:
        raise ValueError("Invalid population")

    if (
        type(batch_size) is not int
        or not 1 <= batch_size <= population
    ):
        raise ValueError("Invalid batch size")

    if type(warmup) is not int or warmup < 0:
        raise ValueError("Invalid warmup")

    if type(repetitions) is not int or repetitions <= 0:
        raise ValueError("Invalid repetitions")

    if type(seed) is not int:
        raise ValueError("Invalid seed")

    generator = Random(seed)

    # Muestreo sin reemplazo dentro de cada lote.
    return tuple(
        tuple(
            generator.sample(
                range(population),
                batch_size,
            )
        )
        for _ in range(warmup + repetitions)
    )


def measure_batches(
    operation,
    batches,
    *,
    warmup: int = WARMUP,
    prepare=None,
) -> dict:

    if not callable(operation):
        raise ValueError("Invalid benchmark operation")

    if prepare is not None and not callable(prepare):
        raise ValueError("Invalid preparation operation")

    if prepare is None:
        prepare = lambda batch: batch

    batches = tuple(batches)

    if (
        type(warmup) is not int
        or not 0 <= warmup < len(batches)
    ):
        raise ValueError("Invalid warmup")

    batch_size = len(batches[0])

    if batch_size <= 0 or any(
        len(batch) != batch_size
        for batch in batches
    ):
        raise ValueError("Inconsistent batch sizes")

    # Calentamiento excluido de las mediciones.
    for batch in batches[:warmup]:
        prepared = prepare(batch)
        operation(prepared)
        del prepared

    durations_ns = []

    for batch in batches[warmup:]:

        # Preparacion excluida del intervalo medido.
        prepared = prepare(batch)

        start = perf_counter_ns()

        result = operation(prepared)

        elapsed = perf_counter_ns() - start

        if elapsed <= 0:
            raise RuntimeError("Invalid measured duration")

        durations_ns.append(elapsed)

        del result, prepared

    durations_ms = np.asarray(
        durations_ns,
        dtype=np.float64,
    ) / 1_000_000

    total_seconds = sum(durations_ns) / 1_000_000_000

    total_requests = (
        len(durations_ns) * batch_size
    )

    return {
        "batch_size": batch_size,
        "warmup": warmup,
        "repetitions": len(durations_ns),
        "total_requests": total_requests,
        "total_seconds": total_seconds,
        "mean_latency_ms": float(
            np.mean(durations_ms)
        ),
        "p50_latency_ms": float(
            np.percentile(durations_ms, 50)
        ),
        "p95_latency_ms": float(
            np.percentile(durations_ms, 95)
        ),
        "p99_latency_ms": float(
            np.percentile(durations_ms, 99)
        ),
        "min_latency_ms": float(
            np.min(durations_ms)
        ),
        "max_latency_ms": float(
            np.max(durations_ms)
        ),
        "throughput_requests_per_second": (
            total_requests / total_seconds
        ),
        "durations_ns": durations_ns,
    }
