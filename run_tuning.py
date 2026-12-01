
import json
import subprocess
import sys

from datetime import datetime, timezone
from statistics import mean, stdev

import numpy as np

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
    split_development,
)

from src.training import (
    TUNING_REPRESENTATIONS,
    tuning_configs,
    run_tuning_group,
    fingerprint_records,
    save_report,
)

from src.evaluation import calculate_metrics


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def consolidate(summary):
    consolidated = []

    keys = sorted({
        (
            item["representation_id"],
            item["model_id"],
            item["regularization_c"],
        )
        for item in summary
    })

    require(
        len(keys) == 12,
        "Unexpected number of configurations",
    )

    for representation, model, value in keys:
        entries = [
            item for item in summary
            if (
                item["representation_id"] == representation
                and item["model_id"] == model
                and item["regularization_c"] == value
            )
        ]

        require(
            len(entries) == 5,
            "Incomplete configuration",
        )

        require(
            {item["fold"] for item in entries}
            == set(range(5)),
            "Invalid fold coverage",
        )

        matrix = np.sum(
            [
                np.asarray(
                    item["confusion_matrix"],
                    dtype=np.int64,
                )
                for item in entries
            ],
            axis=0,
        )

        require(
            int(matrix.sum()) == 126969,
            "Invalid consolidated evaluation size",
        )

        metrics = calculate_metrics(matrix)

        scores = [
            item["macro_f1"]
            for item in entries
        ]

        consolidated.append({
            "representation_id": representation,
            "model_id": model,
            "regularization_c": value,
            "treatment": "balanced",
            "folds": len(entries),
            "evaluation_rows": int(matrix.sum()),
            "status": "PASS",
            "mean_macro_f1": mean(scores),
            "std_macro_f1": stdev(scores),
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
                item["n_features"] for item in entries
            ),
            "mean_total_seconds": mean(
                item["total_seconds"] for item in entries
            ),
            "mean_exclusive_seconds": mean(
                item["exclusive_seconds"] for item in entries
            ),
            "mean_amortized_seconds": mean(
                item["amortized_seconds"] for item in entries
            ),
            "confusion_matrix": matrix.tolist(),
        })

    # Orden descriptivo; no sustituye la regla I10.
    consolidated.sort(
        key=lambda item: item["mean_macro_f1"],
        reverse=True,
    )

    return consolidated


def main():
    require(
        not git("status", "--porcelain").strip(),
        "Working tree must be clean",
    )

    configs = tuning_configs()

    require(
        len(configs) == 60,
        "Unexpected experimental budget",
    )

    original_path = (
        DATASET_ROOT
        / "Particiones"
        / "entrenamiento_original.jsonl"
    )

    balanced_path = (
        DATASET_ROOT
        / "Particiones"
        / "entrenamiento_balanceado.jsonl"
    )

    # Cargar exclusivamente las entradas de desarrollo.
    print("Cargando DS03...")

    original = load_dataset(
        original_path,
        expected_sha256=DATASET_HASHES["DS03"],
        expected_rows=126969,
        field_limits=FIELD_LIMITS,
        max_request_bytes=MAX_REQUEST_BYTES,
    )

    print("Cargando DS04...")

    balanced = load_dataset(
        balanced_path,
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

    # Congelar identidades de fit y evaluacion por fold.
    partitions = {}

    for fold in range(5):
        fit_records, evaluation_records = split_development(
            original,
            balanced,
            groups,
            use_balanced=True,
            holdout=fold,
        )

        partitions[str(fold)] = {
            "fit_rows": len(fit_records),
            "evaluation_rows": len(evaluation_records),
            "fit_ids_sha256": fingerprint_records(
                fit_records
            ),
            "evaluation_ids_sha256": fingerprint_records(
                evaluation_records
            ),
        }

    require(
        partitions["0"]["evaluation_ids_sha256"]
        == EVALUATION_HASH,
        "Fold 0 identity mismatch",
    )

    require(
        sum(
            item["evaluation_rows"]
            for item in partitions.values()
        ) == 126969,
        "Invalid evaluation coverage",
    )

    revision = git("rev-parse", "HEAD").strip()

    run_id = datetime.now(timezone.utc).strftime(
        "FI05_%Y%m%dT%H%M%S_%fZ"
    )

    directory = ROOT / "reports" / run_id

    directory.mkdir(
        parents=True,
        exist_ok=False,
    )

    provenance = {
        "run_id": run_id,
        "protocol": "PEI-v1.0",
        "phase": "FI05",
        "git_revision": revision,
        "dataset_hashes": DATASET_HASHES,
        "partitions": partitions,
        "field_limits": FIELD_LIMITS,
        "max_request_bytes": MAX_REQUEST_BYTES,
        "treatment": "balanced",
        "expected_experiments": 60,
        "expected_groups": 10,
        "dependencies": subprocess.check_output(
            [sys.executable, "-m", "pip", "freeze"],
            text=True,
        ).splitlines(),
    }

    write_json(
        directory / "provenance.json",
        provenance,
    )

    summary = []
    completed_ids = set()
    completed_groups = []

    for representation in TUNING_REPRESENTATIONS:
        for fold in range(5):
            group_id = f"{representation}-B{fold}"

            print(
                f"\nGRUPO "
                f"{len(completed_groups) + 1}/10: "
                f"{group_id}"
            )

            results = run_tuning_group(
                original,
                balanced,
                groups,
                representation_id=representation,
                holdout=fold,
            )

            require(
                len(results) == 6,
                "Incomplete tuning group",
            )

            expected = partitions[str(fold)]

            layout_hash = results[0].vectorizer.layout_hash

            for result in results:
                config = result.config

                require(
                    config.experiment_id not in completed_ids,
                    "Duplicate experiment",
                )

                require(
                    result.fit_ids_sha256
                    == expected["fit_ids_sha256"],
                    "Fit identity mismatch",
                )

                require(
                    result.evaluation_ids_sha256
                    == expected["evaluation_ids_sha256"],
                    "Evaluation identity mismatch",
                )

                require(
                    result.metrics["total"]
                    == expected["evaluation_rows"],
                    "Evaluation size mismatch",
                )

                require(
                    result.vectorizer.layout_hash
                    == layout_hash,
                    "Shared layout mismatch",
                )

                require(
                    result.estimator.regularization_c
                    == config.regularization_c,
                    "Regularization mismatch",
                )

                report_path = (
                    directory
                    / f"{config.experiment_id}.json"
                )

                save_report(result, report_path)

                metrics = result.metrics
                timings = result.timings

                entry = {
                    "experiment_id": config.experiment_id,
                    "group_id": group_id,
                    "representation_id": representation,
                    "model_id": config.model_id,
                    "regularization_c": config.regularization_c,
                    "treatment": config.treatment,
                    "fold": fold,
                    "fit_rows": expected["fit_rows"],
                    "evaluation_rows": metrics["total"],
                    "macro_f1": metrics["macro_f1"],
                    "accuracy": metrics["accuracy"],
                    "far": metrics["far"],
                    "recall_sqli": (
                        metrics["per_class"]["sqli"]["recall"]
                    ),
                    "recall_xss": (
                        metrics["per_class"]["xss"]["recall"]
                    ),
                    "n_features": result.vectorizer.n_features,
                    "layout_hash": layout_hash,
                    "matrix_cost": result.matrix_cost,
                    "shared_seconds": timings["shared_seconds"],
                    "exclusive_seconds": timings["exclusive_seconds"],
                    "amortized_seconds": timings["amortized_seconds"],
                    "total_seconds": timings["total_seconds"],
                    "confusion_matrix": (
                        result.confusion_matrix.tolist()
                    ),
                    "report_sha256": file_hash(report_path),
                }

                summary.append(entry)

                completed_ids.add(
                    config.experiment_id
                )

                print(
                    f"[{len(summary)}/60] "
                    f"{config.experiment_id}"
                )

                print(json.dumps(
                    entry,
                    indent=2,
                    allow_nan=False,
                ))

            completed_groups.append({
                "group_id": group_id,
                "experiments": len(results),
                "layout_hash": layout_hash,
                "shared_seconds": (
                    results[0].timings["shared_seconds"]
                ),
            })

            # Liberar los estimadores del grupo.
            del result
            del results

    require(
        completed_ids
        == {config.experiment_id for config in configs},
        "Experimental coverage mismatch",
    )

    require(
        len(completed_groups) == 10,
        "Group coverage mismatch",
    )

    # Comprobar que las entradas no cambiaron.
    for path, key in (
        (original_path, "DS03"),
        (balanced_path, "DS04"),
        (GROUPS_PATH, "P4"),
    ):
        require(
            file_hash(path).lower()
            == DATASET_HASHES[key].lower(),
            f"Input integrity changed: {key}",
        )

    consolidated = consolidate(summary)

    write_json(
        directory / "summary.json",
        summary,
    )

    write_json(
        directory / "groups.json",
        completed_groups,
    )

    write_json(
        directory / "consolidated.json",
        consolidated,
    )

    print("\nRESULTADOS CONSOLIDADOS")

    print(json.dumps(
        consolidated,
        indent=2,
        allow_nan=False,
    ))

    print(f"\nResultados: {directory}")
    print("FI05: 60/60 COMPLETED")


if __name__ == "__main__":
    main()
