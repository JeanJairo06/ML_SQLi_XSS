
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys

from datetime import datetime, timezone
from importlib.metadata import version
from itertools import product
from pathlib import Path
from random import Random

from run_pilot import (
    ROOT,
    DATASET_ROOT,
    GROUPS_PATH,
    DATASET_HASHES,
    FIELD_LIMITS,
    MAX_REQUEST_BYTES,
    git,
    file_hash,
    write_json,
)

from run_warm_worker import WORKLOAD_SIZE, STAGES
from run_cold_worker import measure_cold_starts

from src.artifacts import (
    validate_manifest,
    verify_bundle_bytes,
)

from src.contracts import HTTP_CONTRACT_VERSION

from src.dataset import (
    load_dataset,
    load_train_groups,
    development_fold,
)

from src.training import fingerprint_records

from src.validation import decode_json

from src.benchmark import (
    BATCH_SIZES,
    THREAD_COUNTS,
    BENCHMARK_SEED,
    WARMUP,
    REPETITIONS,
    COLD_REPETITIONS,
)


BUNDLE_ROOT = (
    ROOT / "models"
    / "FI06_BUNDLES_20261201T203741_780716Z"
)

CANDIDATE_IDS = ("F01", "F02", "F03")

HTTP_FIELDS = (
    "method",
    "path",
    "query",
    "body",
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest(content):
    return hashlib.sha256(content).hexdigest()


def verify_artifacts(directory, expected_index_hash):

    content = (
        directory / "index.json"
    ).read_bytes()

    require(
        digest(content) == expected_index_hash,
        "Artifact index integrity mismatch",
    )

    entries = decode_json(content)

    expected_ids = {
        f"{candidate}-B{fold}"
        for candidate in CANDIDATE_IDS
        for fold in range(5)
    }

    require(
        isinstance(entries, list)
        and len(entries) == 15
        and {
            entry["artifact_id"]
            for entry in entries
        } == expected_ids,
        "Invalid artifact coverage",
    )

    for entry in entries:

        artifact_id = entry["artifact_id"]

        require(
            artifact_id
            == f'{entry["candidate_id"]}-B{entry["fold"]}',
            "Artifact identity mismatch",
        )

        target = directory / artifact_id

        manifest_content = (
            target / "manifest.json"
        ).read_bytes()

        require(
            digest(manifest_content)
            == entry["manifest_sha256"],
            "Manifest integrity mismatch",
        )

        manifest = decode_json(manifest_content)

        validate_manifest(manifest)

        model_content = (
            target / "model.joblib"
        ).read_bytes()

        verify_bundle_bytes(
            model_content,
            manifest,
        )

        require(
            manifest["artifact"]["sha256"]
            == entry["model_sha256"],
            "Model identity mismatch",
        )

        require(
            manifest["experiment_id"]
            == entry["reference_experiment_id"],
            "Experiment identity mismatch",
        )

        require(
            manifest["representation"]["layout_hash"]
            == entry["layout_hash"],
            "Layout identity mismatch",
        )

        require(
            entry["reference_equivalence"] == "PASS"
            and entry["roundtrip"] == "PASS",
            "Artifact validation not approved",
        )

    return sorted(
        entries,
        key=lambda item: item["artifact_id"],
    )


def request_envelope(request):

    predictors = {}

    for name in HTTP_FIELDS:

        field = getattr(request, name)

        predictors[name] = {
            "state": field.state.value,
            "raw": field.raw,
        }

    return {
        "contract_version": HTTP_CONTRACT_VERSION,
        "predictors": predictors,
    }


def prepare_workloads(
    dataset_path,
    groups_path,
    entries,
):

    records = load_dataset(
        dataset_path,
        expected_sha256=DATASET_HASHES["DS03"],
        expected_rows=126969,
        field_limits=FIELD_LIMITS,
        max_request_bytes=MAX_REQUEST_BYTES,
    )

    groups = load_train_groups(
        groups_path,
        expected_sha256=DATASET_HASHES["P4"],
        expected_rows=126969,
    )

    require(
        {record.sample_id for record in records}
        == set(groups),
        "Group coverage mismatch",
    )

    partitions = {
        fold: []
        for fold in range(5)
    }

    for record in records:

        fold = development_fold(
            groups[record.sample_id]
        )

        partitions[fold].append(record)

    workloads = {}

    for fold in range(5):

        evaluation = partitions[fold]

        evaluation_hash = fingerprint_records(
            evaluation
        )

        references = [
            entry
            for entry in entries
            if entry["fold"] == fold
        ]

        require(
            len(references) == 3
            and all(
                entry["evaluation_ids_sha256"]
                == evaluation_hash
                and entry["evaluation_rows"]
                == len(evaluation)
                for entry in references
            ),
            "Evaluation partition mismatch",
        )

        generator = Random(
            BENCHMARK_SEED + fold
        )

        selected = generator.sample(
            evaluation,
            WORKLOAD_SIZE,
        )

        envelopes = [
            request_envelope(record.request)
            for record in selected
        ]

        content = json.dumps(
            envelopes,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")

        workloads[fold] = {
            "content": content,
            "sha256": digest(content),
            "samples": WORKLOAD_SIZE,
        }

    return workloads


def thread_environment(threads):

    environment = os.environ.copy()

    for variable in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        environment[variable] = str(threads)

    return environment


def run_warm(
    directory,
    entry,
    workload,
    threads,
    batch_size,
    stage,
):

    command = [
        sys.executable,
        str(ROOT / "run_warm_worker.py"),
        "--directory",
        str(directory / entry["artifact_id"]),
        "--manifest-sha256",
        entry["manifest_sha256"],
        "--workload-sha256",
        workload["sha256"],
        "--threads",
        str(threads),
        "--batch-size",
        str(batch_size),
        "--stage",
        stage,
    ]

    process = subprocess.run(
        command,
        cwd=ROOT,
        env=thread_environment(threads),
        input=workload["content"],
        capture_output=True,
        timeout=600,
    )

    require(
        process.returncode == 0,
        f'Warm worker failed: {entry["artifact_id"]}',
    )

    result = decode_json(process.stdout)

    require(
        result["experiment_id"]
        == entry["reference_experiment_id"]
        and result["manifest_sha256"]
        == entry["manifest_sha256"]
        and result["workload_sha256"]
        == workload["sha256"]
        and result["threads"] == threads
        and result["stage"] == stage,
        "Warm worker identity mismatch",
    )

    measurements = result["measurements"]

    require(
        measurements["batch_size"] == batch_size
        and measurements["warmup"] == WARMUP
        and measurements["repetitions"] == REPETITIONS
        and len(measurements["durations_ns"])
        == REPETITIONS
        and measurements["total_requests"]
        == batch_size * REPETITIONS,
        "Invalid warm measurement coverage",
    )

    return result


def run_cold(directory, entry, threads):

    result = measure_cold_starts(
        directory / entry["artifact_id"],
        manifest_sha256=entry["manifest_sha256"],
        threads=threads,
    )

    require(
        len(result["measurements"])
        == COLD_REPETITIONS,
        "Invalid cold measurement coverage",
    )

    for measurement in result["measurements"]:

        require(
            measurement["experiment_id"]
            == entry["reference_experiment_id"],
            "Cold worker identity mismatch",
        )

        require(
            measurement["load_ns"]
            + measurement["first_inference_ns"]
            == measurement["load_and_inference_ns"],
            "Cold duration reconciliation mismatch",
        )

        for pool in measurement["threadpools"]:
            pool.pop("filepath", None)

    return result


def build_conditions(entries, mode):

    conditions = []

    for entry in entries:

        artifact_id = entry["artifact_id"]

        if mode == "smoke":

            if artifact_id != "F01-B0":
                continue

            conditions.extend([
                (artifact_id, "warm", 1, 1, "json_validation"),
                (artifact_id, "warm", 1, 1, "json_pipeline"),
                (artifact_id, "warm", 1, 1, "pipeline"),
                (artifact_id, "cold", 1, 1, "startup"),
            ])

            continue

        for threads, size, stage in product(
            THREAD_COUNTS,
            BATCH_SIZES,
            STAGES,
        ):

            if stage == "json_validation":
                if (
                    entry["candidate_id"] != "F01"
                    or threads != 1
                ):
                    continue

            conditions.append(
                (
                    artifact_id,
                    "warm",
                    threads,
                    size,
                    stage,
                )
            )

        for threads in THREAD_COUNTS:

            conditions.append(
                (
                    artifact_id,
                    "cold",
                    threads,
                    1,
                    "startup",
                )
            )

    Random(BENCHMARK_SEED).shuffle(conditions)

    return conditions


def environment_metadata():

    return {
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "logical_cpus": os.cpu_count(),
        "dependencies": {
            name: version(name)
            for name in (
                "numpy",
                "scipy",
                "scikit-learn",
                "joblib",
                "threadpoolctl",
            )
        },
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=("smoke", "official"),
        required=True,
    )

    parser.add_argument(
        "--bundles",
        type=Path,
        default=BUNDLE_ROOT,
    )

    parser.add_argument(
        "--index-sha256",
        required=True,
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        default=(
            DATASET_ROOT / "Particiones"
            / "entrenamiento_original.jsonl"
        ),
    )

    parser.add_argument(
        "--groups",
        type=Path,
        default=GROUPS_PATH,
    )

    arguments = parser.parse_args()

    require(
        not git("status", "--porcelain").strip(),
        "Working tree must be clean",
    )

    print("Verificando los 15 artefactos...", flush=True)

    entries = verify_artifacts(
        arguments.bundles,
        arguments.index_sha256,
    )

    print("Preparando cargas deterministas...", flush=True)

    workloads = prepare_workloads(
        arguments.dataset,
        arguments.groups,
        entries,
    )

    conditions = build_conditions(
        entries,
        arguments.mode,
    )

    expected_count = (
        4 if arguments.mode == "smoke" else 530
    )

    require(
        len(conditions)
        == len(set(conditions))
        == expected_count,
        "Invalid condition coverage",
    )

    by_id = {
        entry["artifact_id"]: entry
        for entry in entries
    }

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S_%fZ"
    )

    run_id = (
        f"FI06_BENCHMARK_"
        f"{arguments.mode.upper()}_"
        f"{platform.system().upper()}_"
        f"{timestamp}"
    )

    output = ROOT / "reports" / run_id

    output.mkdir(
        parents=True,
        exist_ok=False,
    )

    write_json(
        output / "provenance.json",
        {
            "run_id": run_id,
            "mode": arguments.mode,
            "protocol": "PEI-v1.0",
            "phase": "FI06.04",
            "git_revision": git(
                "rev-parse", "HEAD"
            ).strip(),
            "environment": environment_metadata(),
            "bundle_index_sha256": (
                arguments.index_sha256
            ),
            "dataset_hashes": {
                key: DATASET_HASHES[key]
                for key in ("DS03", "P4")
            },
            "seed": BENCHMARK_SEED,
            "workloads": {
                str(fold): {
                    "sha256": item["sha256"],
                    "samples": item["samples"],
                }
                for fold, item in workloads.items()
            },
            "warmup": WARMUP,
            "repetitions": REPETITIONS,
            "cold_repetitions": COLD_REPETITIONS,
            "execution_order": conditions,
            "expected_conditions": expected_count,
        },
    )

    summary = []

    for artifact_id, mode, threads, size, stage in conditions:

        entry = by_id[artifact_id]

        condition_id = (
            f"{artifact_id}-{mode}-"
            f"T{threads}-N{size}-{stage}"
        )

        print(
            f"Ejecutando {condition_id}...",
            flush=True,
        )

        if mode == "warm":

            result = run_warm(
                arguments.bundles,
                entry,
                workloads[entry["fold"]],
                threads,
                size,
                stage,
            )

        else:

            result = run_cold(
                arguments.bundles,
                entry,
                threads,
            )

        path = output / f"{condition_id}.json"

        write_json(path, result)

        summary.append({
            "condition_id": condition_id,
            "artifact_id": artifact_id,
            "candidate_id": entry["candidate_id"],
            "fold": entry["fold"],
            "mode": mode,
            "threads": threads,
            "batch_size": size,
            "stage": stage,
            "report_sha256": file_hash(path),
            "status": "PASS",
        })

        print(
            f"[{len(summary)}/{expected_count}] "
            f"{condition_id} PASS",
            flush=True,
        )

    # Comprobar que las entradas permanecen intactas.
    for path, key in (
        (arguments.dataset, "DS03"),
        (arguments.groups, "P4"),
    ):

        require(
            file_hash(path).lower()
            == DATASET_HASHES[key].lower(),
            f"Input integrity changed: {key}",
        )

    verify_artifacts(
        arguments.bundles,
        arguments.index_sha256,
    )

    require(
        not git("status", "--porcelain").strip(),
        "Working tree changed",
    )

    write_json(
        output / "summary.json",
        summary,
    )

    print(f"\nResultados: {output}")

    print(
        f"FI06 BENCHMARK {arguments.mode.upper()}: "
        f"{len(summary)}/{expected_count} COMPLETED"
    )


if __name__ == "__main__":
    main()
