
import argparse
import hashlib
import json
import sys

from pathlib import Path

from threadpoolctl import (
    threadpool_info,
    threadpool_limits,
)

from run_pilot import (
    FIELD_LIMITS,
    MAX_REQUEST_BYTES,
)

from src.artifacts import load_bundle
from src.contracts import HTTP_CONTRACT_VERSION

from src.benchmark import (
    BATCH_SIZES,
    THREAD_COUNTS,
    WARMUP,
    REPETITIONS,
    BENCHMARK_SEED,
    make_batch_indices,
    measure_batches,
)

from src.memory import memory_statistics
from src.validation import decode_json, parse_http_json


WORKLOAD_SIZE = 2048

STAGES = (
    "vectorization",
    "prediction",
    "pipeline",
    "json_validation",
    "json_pipeline",
)

# Margen para la representacion JSON de las solicitudes.
MAX_MESSAGE_BYTES = (
    MAX_REQUEST_BYTES * 6 + 4096
)


def load_workload(
    content: bytes,
    *,
    expected_sha256: str,
) -> tuple:

    actual_hash = hashlib.sha256(
        content
    ).hexdigest()

    if actual_hash != expected_sha256:
        raise ValueError("Workload integrity mismatch")

    envelopes = decode_json(content)

    if (
        not isinstance(envelopes, list)
        or len(envelopes) != WORKLOAD_SIZE
    ):
        raise ValueError("Invalid workload size")

    requests = []

    for envelope in envelopes:

        message = json.dumps(
            envelope,
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")

        request = parse_http_json(
            message,
            max_message_bytes=MAX_MESSAGE_BYTES,
            field_limits=FIELD_LIMITS,
            max_request_bytes=MAX_REQUEST_BYTES,
        )

        requests.append(request)

    return tuple(requests)


def encode_request(request) -> bytes:

    envelope = {
        "contract_version": HTTP_CONTRACT_VERSION,
        "predictors": {
            name: {
                "state": getattr(request, name).state.value,
                "raw": getattr(request, name).raw,
            }
            for name in (
                "method",
                "path",
                "query",
                "body",
            )
        },
    }

    return json.dumps(
        envelope,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def parse_messages(messages):

    return tuple(
        parse_http_json(
            message,
            max_message_bytes=MAX_MESSAGE_BYTES,
            field_limits=FIELD_LIMITS,
            max_request_bytes=MAX_REQUEST_BYTES,
        )
        for message in messages
    )


def execute_worker(
    directory: Path,
    requests,
    *,
    manifest_sha256: str,
    workload_sha256: str,
    threads: int,
    batch_size: int,
    stage: str,
) -> dict:

    if type(threads) is not int or threads not in THREAD_COUNTS:
        raise ValueError("Unsupported thread count")

    if type(batch_size) is not int or batch_size not in BATCH_SIZES:
        raise ValueError("Unsupported batch size")

    if stage not in STAGES:
        raise ValueError("Unsupported benchmark stage")

    if len(requests) != WORKLOAD_SIZE:
        raise ValueError("Invalid workload size")

    indices = make_batch_indices(
        population=len(requests),
        batch_size=batch_size,
        seed=BENCHMARK_SEED,
        warmup=WARMUP,
        repetitions=REPETITIONS,
    )

    with threadpool_limits(limits=threads):

        bundle = load_bundle(
            directory,
            expected_manifest_sha256=manifest_sha256,
        )

        pools = threadpool_info()

        if not pools or any(
            pool["num_threads"] != threads
            for pool in pools
        ):
            raise RuntimeError("Thread limit mismatch")

        def prepare_requests(batch_indices):
            return tuple(
                requests[index]
                for index in batch_indices
            )

        def prepare_matrix(batch_indices):
            return bundle.vectorizer.transform(
                prepare_requests(batch_indices)
            )

        def predict_pipeline(batch_requests):
            matrix = bundle.vectorizer.transform(
                batch_requests
            )

            return bundle.estimator.predict(matrix)

        def prepare_messages(batch_indices):

            return tuple(
                encoded_requests[index]
                for index in batch_indices
            )

        def predict_json_pipeline(messages):

            parsed = parse_messages(messages)

            return predict_pipeline(parsed)

        encoded_requests = ()

        if stage in ("json_validation", "json_pipeline"):

            encoded_requests = tuple(
                encode_request(request)
                for request in requests
            )

        if stage == "vectorization":

            prepare = prepare_requests
            operation = bundle.vectorizer.transform

        elif stage == "prediction":

            prepare = prepare_matrix
            operation = bundle.estimator.predict

        elif stage == "pipeline":

            prepare = prepare_requests
            operation = predict_pipeline

        elif stage == "json_validation":

            prepare = prepare_messages
            operation = parse_messages

        else:

            prepare = prepare_messages
            operation = predict_json_pipeline

        memory_before = memory_statistics()

        measurements = measure_batches(
            operation,
            indices,
            warmup=WARMUP,
            prepare=prepare,
        )

        memory_after = memory_statistics()

        # Confirmar que se conservaron los limites.
        final_pools = threadpool_info()

        if not final_pools or any(
            pool["num_threads"] != threads
            for pool in final_pools
        ):
            raise RuntimeError("Final thread limit mismatch")

        # Excluir rutas locales de las bibliotecas.
        pool_metadata = [
            {
                key: value
                for key, value in pool.items()
                if key != "filepath"
            }
            for pool in final_pools
        ]

        return {
            "experiment_id": bundle.experiment_id,
            "manifest_sha256": manifest_sha256,
            "workload_sha256": workload_sha256,
            "workload_size": len(requests),
            "seed": BENCHMARK_SEED,
            "stage": stage,
            "threads": threads,
            "measurements": measurements,
            "memory_before": memory_before,
            "memory_after": memory_after,
            "threadpools": pool_metadata,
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
        "--workload-sha256",
        required=True,
    )

    parser.add_argument(
        "--threads",
        type=int,
        choices=THREAD_COUNTS,
        required=True,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        choices=BATCH_SIZES,
        required=True,
    )

    parser.add_argument(
        "--stage",
        choices=STAGES,
        required=True,
    )

    arguments = parser.parse_args()

    # Recibir la carga desde el proceso coordinador.
    # No generar archivos con solicitudes individuales.
    requests = load_workload(
        sys.stdin.buffer.read(),
        expected_sha256=arguments.workload_sha256,
    )

    result = execute_worker(
        arguments.directory,
        requests,
        manifest_sha256=arguments.manifest_sha256,
        workload_sha256=arguments.workload_sha256,
        threads=arguments.threads,
        batch_size=arguments.batch_size,
        stage=arguments.stage,
    )

    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
