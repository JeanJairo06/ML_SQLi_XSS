"""Entrenamiento definitivo FI07.04 (no ejecuta la validacion DS05)."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
import platform
import sys

import numpy as np

from run_pilot import (
    ROOT, DATASET_ROOT, GROUPS_PATH, DATASET_HASHES,
    FIELD_LIMITS, MAX_REQUEST_BYTES, git, write_json, file_hash,
)
from src.dataset import load_dataset, load_train_groups
from src.training import (
    FinalTrainingConfig, validate_final_partition, run_final_training,
    fingerprint_records,
)
from src.artifacts import (
    FINAL_BUNDLE_VERSION, ModelBundle, load_bundle,
    save_bundle_with_manifest,
)

DS04_PATH = (
    DATASET_ROOT / "Particiones" / "entrenamiento_balanceado.jsonl"
)
DATASET_MANIFEST_SHA256 = (
    "e0edd95eadd8e8485032713e9c35e20ab"
    "68fe7030608a8c2914d98134648e91a"
)
EXPECTED_SUPPORT = {
    "benign": {"samples": 29722, "groups": 23716},
    "sqli": {"samples": 29722, "groups": 19252},
    "xss": {"samples": 14861, "groups": 14763},
}


def check_inputs(manifest_path: Path, revision: str) -> None:
    if git("status", "--porcelain") or git("rev-parse", "HEAD") != revision:
        raise RuntimeError("Git revision or working tree changed")
    for path, expected in (
        (manifest_path, DATASET_MANIFEST_SHA256),
        (DS04_PATH, DATASET_HASHES["DS04"]),
        (GROUPS_PATH, DATASET_HASHES["P4"]),
    ):
        if file_hash(path) != expected:
            raise ValueError("Frozen input SHA-256 mismatch")


def verify_roundtrip(bundle, loaded, records):
    # Comprobacion funcional de serializacion, no evaluacion predictiva.
    # Se compara todo DS04 por lotes, sin exportar datos individuales.
    if loaded.config != bundle.config:
        raise ValueError("Final configuration mismatch")

    for start in range(0, len(records), 128):
        requests = [r.request for r in records[start:start + 128]]
        before = bundle.vectorizer.transform(requests)
        after = loaded.vectorizer.transform(requests)
        if (
            before.layout_hash != after.layout_hash
            or before.matrix.shape != after.matrix.shape
            or before.matrix.dtype != after.matrix.dtype
            or not np.array_equal(before.matrix.indptr, after.matrix.indptr)
            or not np.array_equal(before.matrix.indices, after.matrix.indices)
            or not np.array_equal(before.matrix.data, after.matrix.data)
        ):
            raise ValueError("Roundtrip matrix mismatch")
        first = bundle.estimator.predict_with_scores(before)
        second = loaded.estimator.predict_with_scores(after)
        if (
            first.classes != second.classes
            or first.score_kind != second.score_kind
            or first.predictions != second.predictions
            or not np.array_equal(first.scores, second.scores)
        ):
            raise ValueError("Roundtrip prediction or score mismatch")

    return {
        "status": "PASS", "rows": len(records),
        "dataset_role": "DS04", "fit_ids_sha256": fingerprint_records(records),
        "matrix_exact": True, "predictions_exact": True, "scores_exact": True,
        "purpose": "serialization_only",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-manifest", type=Path, required=True)
    parser.add_argument(
        "--execute-fi07-04", action="store_true",
        help="Autorizar explicitamente la corrida real de FI07.04",
    )
    args = parser.parse_args(argv)

    if not args.execute_fi07_04:
        parser.error("FI07.04 requires explicit execution authorization")

    revision = git("rev-parse", "HEAD")
    check_inputs(args.dataset_manifest, revision)
    if platform.python_version() != "3.13.15":
        raise RuntimeError("Unexpected Python version")

    records = load_dataset(
        DS04_PATH, expected_sha256=DATASET_HASHES["DS04"],
        expected_rows=74305, field_limits=FIELD_LIMITS,
        max_request_bytes=MAX_REQUEST_BYTES,
    )
    groups = load_train_groups(
        GROUPS_PATH, expected_sha256=DATASET_HASHES["P4"],
        expected_rows=126969,
    )
    if validate_final_partition(records, groups) != EXPECTED_SUPPORT:
        raise ValueError("Unexpected final class or group support")

    config = FinalTrainingConfig()
    run_id = datetime.now(timezone.utc).strftime(
        "FI07_FINAL_%Y%m%dT%H%M%S_%fZ"
    )
    bundle_dir = ROOT / "models" / run_id
    report_dir = ROOT / "reports" / run_id
    bundle_dir.mkdir(parents=True, exist_ok=False)
    report_dir.mkdir(parents=True, exist_ok=False)
    write_json(report_dir / "provenance.json", {
        "run_id": run_id,
        "phase": "FI07.04",
        "protocol": "PEI-v1.0",
        "git_revision": revision,
        "configuration": asdict(config),
        "dataset_hashes": {
            "DS04": DATASET_HASHES["DS04"],
            "P4": DATASET_HASHES["P4"],
            "manifest": DATASET_MANIFEST_SHA256,
        },
        "environment": {
            "python": platform.python_version(),
            "system": platform.system(),
            "dependencies": {
                name: version(name)
                for name in ("numpy", "scipy", "scikit-learn", "joblib", "threadpoolctl")
            },
        },
        "field_limits": FIELD_LIMITS,
        "max_request_bytes": MAX_REQUEST_BYTES,
        "expected_fit_support": EXPECTED_SUPPORT,
        "artifact_role": "candidate_pending_freeze",
        "evaluation": "NOT_PERFORMED",
    })

    try:
        result = run_final_training(records, groups, config=config)
        bundle = ModelBundle(
            config=config, vectorizer=result.vectorizer,
            estimator=result.estimator, bundle_version=FINAL_BUNDLE_VERSION,
        )
        manifest = save_bundle_with_manifest(bundle, bundle_dir)
        manifest_hash = file_hash(bundle_dir / "manifest.json")
        loaded = load_bundle(bundle_dir, expected_manifest_sha256=manifest_hash)
        roundtrip = verify_roundtrip(bundle, loaded, records)
        check_inputs(args.dataset_manifest, revision)

        write_json(report_dir / "training.json", result.report)
        write_json(report_dir / "roundtrip.json", roundtrip)
        write_json(report_dir / "summary.json", {
            "run_id": run_id,
            "status": "PASS",
            "artifact_role": "candidate_pending_freeze",
            "fit_count": 1,
            "fit_rows": len(records),
            "manifest_sha256": manifest_hash,
            "model_sha256": manifest["artifact"]["sha256"],
            "model_bytes": manifest["artifact"]["bytes"],
            "training_sha256": file_hash(report_dir / "training.json"),
            "roundtrip_sha256": file_hash(report_dir / "roundtrip.json"),
            "provenance_sha256": file_hash(report_dir / "provenance.json"),
            "evaluation": "NOT_PERFORMED",
        })
    except Exception as exc:
        # No publicar contenido HTTP ni detalles de muestras.
        write_json(report_dir / "failure.json", {
            "status": "FAIL", "error_type": type(exc).__name__,
            "artifact_role": "not_accepted",
        })
        raise RuntimeError("Final training failed; no accepted bundle") from None

    print(f"FI07.04 PASS: {run_id}")
    print(f"Manifest SHA-256: {manifest_hash}")
    print("Pending FI07.05 freeze; no evaluation performed.")


if __name__ == "__main__":
    main()
