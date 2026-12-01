
import hashlib
import json
import subprocess
import sys

from datetime import datetime, timezone
from pathlib import Path

from src.dataset import load_dataset, load_train_groups
from src.training import (
    pilot_configs,
    run_experiment,
    save_report,
)
from src.artifacts import (
    ModelBundle,
    save_bundle_with_manifest,
)


ROOT = Path(__file__).resolve().parent

DATASET_ROOT = Path(
    r"G:\Mi unidad\Tesis\02_OE2_Dataset"
    r"\OE2_Dataset_HTTP\02_Candidato_Congelado"
    r"\Datasets_Experimentales"
)

GROUPS_PATH = Path(
    r"D:\workspaceTesis\OE2_Dataset\control\ASIGNACION_P4.csv"
)

DATASET_HASHES = {
    "DS03": (
        "e12a7c2a4f0a1a049a831c42e869626769"
        "5226958f88f95710ab48dac7e977f3"
    ),
    "DS04": (
        "cf03a38378df90d32b0962778a9ea80c75"
        "310c99cb60e2bd1008271c86d84132"
    ),
    "P4": (
        "955c1298ae956cd028e86dbc2701894f7"
        "d4ffa3d642efcd35c68c63c997032d9"
    ),
}

EVALUATION_HASH = (
    "4994f75c21c08ec0675d5636c325bac303"
    "834dfdabd38e553e990c44f0d4cd88"
)

# Limites observados en FI03.01.
FIELD_LIMITS = {
    "method": 7,
    "path": 5131,
    "query": 2120,
    "body": 11033,
}

MAX_REQUEST_BYTES = 11077


def git(*arguments):
    return subprocess.check_output(
        ["git", *arguments],
        cwd=ROOT,
        text=True,
    ).strip()


def write_json(path, content):
    with path.open("x", encoding="utf-8") as file:
        json.dump(
            content,
            file,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        file.write("\n")


def file_hash(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def main():
    if git("status", "--porcelain"):
        raise RuntimeError("Git working tree is not clean")

    revision = git("rev-parse", "HEAD")

    print("Cargando DS03...", flush=True)

    original = load_dataset(
        DATASET_ROOT / "Particiones"
        / "entrenamiento_original.jsonl",
        expected_sha256=DATASET_HASHES["DS03"],
        expected_rows=126969,
        field_limits=FIELD_LIMITS,
        max_request_bytes=MAX_REQUEST_BYTES,
    )

    print("Cargando DS04...", flush=True)

    balanced = load_dataset(
        DATASET_ROOT / "Particiones"
        / "entrenamiento_balanceado.jsonl",
        expected_sha256=DATASET_HASHES["DS04"],
        expected_rows=74305,
        field_limits=FIELD_LIMITS,
        max_request_bytes=MAX_REQUEST_BYTES,
    )

    print("Cargando grupos P4...", flush=True)

    groups = load_train_groups(
        GROUPS_PATH,
        expected_sha256=DATASET_HASHES["P4"],
        expected_rows=126969,
    )

    run_id = datetime.now(timezone.utc).strftime(
        "FI03_%Y%m%dT%H%M%S_%fZ"
    )

    directory = ROOT / "reports" / run_id
    directory.mkdir(parents=True, exist_ok=False)

    write_json(
        directory / "provenance.json",
        {
            "run_id": run_id,
            "protocol": "PEI-v1.0",
            "git_revision": revision,
            "dataset_hashes": DATASET_HASHES,
            "evaluation_ids_sha256": EVALUATION_HASH,
            "field_limits": FIELD_LIMITS,
            "max_request_bytes": MAX_REQUEST_BYTES,
            "dependencies": subprocess.check_output(
                [sys.executable, "-m", "pip", "freeze"],
                text=True,
            ).splitlines(),
        },
    )

    summary = []

    for index, config in enumerate(pilot_configs(), start=1):
        print(
            f"\n[{index}/8] {config.experiment_id}",
            flush=True,
        )

        result = run_experiment(
            original,
            balanced,
            groups,
            config=config,
        )

        if result.evaluation_ids_sha256 != EVALUATION_HASH:
            raise RuntimeError("Unexpected evaluation partition")

        expected_fit = (
            59349 if config.use_balanced else 101534
        )

        if result.matrix_cost["fit"]["rows"] != expected_fit:
            raise RuntimeError("Unexpected training size")

        if result.metrics["total"] != 25435:
            raise RuntimeError("Unexpected evaluation size")

        if result.metrics["macro_f1"] is None:
            raise RuntimeError("Undefined macro F1")

        experiment_directory = (
            directory / config.experiment_id
        )

        experiment_directory.mkdir(exist_ok=False)

        report_path = experiment_directory / "report.json"

        save_report(result, report_path)

        bundle = ModelBundle(
            config=config,
            vectorizer=result.vectorizer,
            estimator=result.estimator,
        )

        save_bundle_with_manifest(
            bundle,
            experiment_directory,
        )

        entry = {
            "experiment_id": config.experiment_id,
            "macro_f1": result.metrics["macro_f1"],
            "accuracy": result.metrics["accuracy"],
            "far": result.metrics["far"],
            "balanced_accuracy": (
                result.metrics["balanced_accuracy"]
            ),
            "recall_sqli": (
                result.metrics["per_class"]["sqli"]["recall"]
            ),
            "recall_xss": (
                result.metrics["per_class"]["xss"]["recall"]
            ),
            "total_seconds": result.timings["total_seconds"],
            "report_sha256": file_hash(report_path),
            "manifest_sha256": file_hash(
                experiment_directory / "manifest.json"
            ),
        }

        write_json(
            experiment_directory / "result.json",
            entry,
        )

        summary.append(entry)

        print(json.dumps(entry, indent=2), flush=True)

        del bundle, result

    write_json(
        directory / "summary.json",
        summary,
    )

    print(f"\nResultados: {directory}")
    print("FI03 PILOT: 8/8 COMPLETED")


if __name__ == "__main__":
    main()
