
import json
import subprocess
import sys

from datetime import datetime, timezone
from statistics import mean, stdev

import numpy as np
import argparse

from src.training import content_configs, manual_configs, hybrid_configs, context_configs, structural_configs

from run_pilot import (
    ROOT,
    DATASET_ROOT,
    GROUPS_PATH,
    DATASET_HASHES,
    EVALUATION_HASH,
    FIELD_LIMITS,
    MAX_REQUEST_BYTES,
    git,
    write_json,
    file_hash,
)
from src.dataset import (
    load_dataset,
    load_train_groups,
    development_fold,
)
from src.training import (
    development_configs,
    fingerprint_records,
    run_experiment,
    save_report,
)
from src.evaluation import calculate_metrics


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scope",
        choices=(
            "text",
            "content",
            "manual",
            "hybrid",
            "context",
            "structural",
        ),
        default="text",
    )
    args = parser.parse_args()
    factories = {
        "text": development_configs,
        "content": content_configs,
        "manual": manual_configs,
        "hybrid": hybrid_configs,
        "context": context_configs,
        "structural": structural_configs,
    }
    configs = factories[args.scope]()
    representations = tuple(dict.fromkeys(
        config.representation_id for config in configs
    ))

    require(
        not git("status", "--porcelain"),
        "Git working tree is not clean",
    )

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

    groups = load_train_groups(
        GROUPS_PATH,
        expected_sha256=DATASET_HASHES["P4"],
        expected_rows=126969,
    )

    # Identificamos los bloques sin modificar P4.
    folds = {
        sample_id: development_fold(group)
        for sample_id, group in groups.items()
    }

    evaluation_hashes = {}
    evaluation_sizes = {}

    for fold in range(5):
        records = [
            record for record in original
            if folds[record.sample_id] == fold
        ]

        evaluation_hashes[fold] = fingerprint_records(records)
        evaluation_sizes[fold] = len(records)

    require(
        evaluation_hashes[0] == EVALUATION_HASH,
        "Pilot evaluation mismatch",
    )

    require(
        sum(evaluation_sizes.values()) == len(original),
        "Incomplete evaluation coverage",
    )

    prefix = {
        "text": "FI04_R0",
        "content": "FI04_R0C",
        "manual": "FI04_R1",
        "hybrid": "FI04_R2",
        "context": "FI04_R3A",
        "structural": "FI04_R3B",
    }[args.scope]

    run_id = datetime.now(timezone.utc).strftime(
        f"{prefix}_%Y%m%dT%H%M%S_%fZ"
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
            "evaluation_hashes": evaluation_hashes,
            "evaluation_sizes": evaluation_sizes,
            "field_limits": FIELD_LIMITS,
            "max_request_bytes": MAX_REQUEST_BYTES,
            "dependencies": subprocess.check_output(
                [sys.executable, "-m", "pip", "freeze"],
                text=True,
            ).splitlines(),
        },
    )

    summary = []
    fit_hashes = {}

    for index, config in enumerate(configs, start=1):
        print(
            f"\n[{index}/{len(configs)}] "
            f"{config.experiment_id}",
            flush=True,
        )

        result = run_experiment(
            original,
            balanced,
            groups,
            config=config,
        )

        fold = config.holdout

        require(
            result.evaluation_ids_sha256
            == evaluation_hashes[fold],
            "Evaluation partition mismatch",
        )

        require(
            result.metrics["total"] == evaluation_sizes[fold],
            "Evaluation size mismatch",
        )

        source = balanced if config.use_balanced else original

        expected_fit = sum(
            folds[record.sample_id] != fold
            for record in source
        )

        require(
            result.matrix_cost["fit"]["rows"] == expected_fit,
            "Training size mismatch",
        )

        fit_key = (config.treatment, fold)

        previous_hash = fit_hashes.setdefault(
            fit_key,
            result.fit_ids_sha256,
        )

        require(
            previous_hash == result.fit_ids_sha256,
            "Training partition mismatch",
        )

        report_path = (
            directory / f"{config.experiment_id}.json"
        )

        save_report(result, report_path)

        entry = {
            "experiment_id": config.experiment_id,
            "model_id": config.model_id,
            "representation_id": config.representation_id,
            "treatment": config.treatment,
            "fold": fold,
            "fit_rows": expected_fit,
            "evaluation_rows": evaluation_sizes[fold],
            "macro_f1": result.metrics["macro_f1"],
            "accuracy": result.metrics["accuracy"],
            "far": result.metrics["far"],
            "recall_sqli": (
                result.metrics["per_class"]["sqli"]["recall"]
            ),
            "recall_xss": (
                result.metrics["per_class"]["xss"]["recall"]
            ),
            "total_seconds": result.timings["total_seconds"],
            "n_features": result.vectorizer.n_features,
            "matrix_bytes": result.matrix_cost["fit"]["bytes"],
            "confusion_matrix": result.confusion_matrix.tolist(),
            "report_sha256": file_hash(report_path),
            "fit_zero_rows": (
                result.matrix_cost["fit"]["zero_rows"]
            ),
            "evaluation_zero_rows": (
                result.matrix_cost["evaluation"]["zero_rows"]
            ),

        }

        summary.append(entry)

        print(
            json.dumps(entry, indent=2),
            flush=True,
        )

        del result

    # Consolidamos cada combinacion de cinco folds.
    consolidated = []

    for representation in representations:
        for treatment in ("original", "balanced"):
            entries = [
                entry for entry in summary
                if entry["representation_id"] == representation
                and entry["treatment"] == treatment
            ]

            require(
                {entry["fold"] for entry in entries}
                == set(range(5)) and len(entries) == 5,
                "Incomplete cross-validation",
            )

            require(
                sum(e["evaluation_rows"] for e in entries)
                == len(original),
                "Incomplete evaluation coverage",
            )

            matrix = np.sum(
                [e["confusion_matrix"] for e in entries],
                axis=0,
                dtype=np.int64,
            )

            metrics = calculate_metrics(matrix)

            scores = [e["macro_f1"] for e in entries]

            complete = all(
                score is not None for score in scores
            )

            consolidated.append({
                "representation_id": representation,
                "treatment": treatment,
                "folds": 5,
                "evaluation_rows": int(matrix.sum()),
                "status": "PASS" if complete else "NR",
                "mean_macro_f1": (
                    mean(scores) if complete else None
                ),
                "std_macro_f1": (
                    stdev(scores) if complete else None
                ),
                "pooled_macro_f1": metrics["macro_f1"],
                "pooled_accuracy": metrics["accuracy"],
                "pooled_far": metrics["far"],
                "pooled_recall_sqli": (
                    metrics["per_class"]["sqli"]["recall"]
                ),
                "pooled_recall_xss": (
                    metrics["per_class"]["xss"]["recall"]
                ),
                "mean_features": mean(
                    e["n_features"] for e in entries
                ),
                "mean_matrix_bytes": mean(
                    e["matrix_bytes"] for e in entries
                ),
                "mean_seconds": mean(
                    e["total_seconds"] for e in entries
                ),
                "confusion_matrix": matrix.tolist(),
                "evaluation_zero_rows": sum(
                    e["evaluation_zero_rows"]
                    for e in entries
                ),
                "evaluation_zero_rate": (
                    sum(
                        e["evaluation_zero_rows"]
                        for e in entries
                    ) / int(matrix.sum())
                ),
            })

    write_json(
        directory / "summary.json",
        summary,
    )

    write_json(
        directory / "consolidated.json",
        consolidated,
    )

    print("\nRESULTADOS CONSOLIDADOS")
    print(json.dumps(consolidated, indent=2))

    print(f"\nResultados: {directory}")
    print(f"FI04 {prefix}: {len(summary)}/{len(configs)} COMPLETED")



if __name__ == "__main__":
    main()

