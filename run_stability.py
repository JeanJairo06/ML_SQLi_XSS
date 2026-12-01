
import json

from datetime import datetime, timezone

from threadpoolctl import threadpool_info

from run_pilot import (
    ROOT,
    DATASET_ROOT,
    GROUPS_PATH,
    DATASET_HASHES,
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
    TuningConfig,
    run_experiment,
    fingerprint_records,
    build_report,
)

from src.stability import (
    load_source_metadata,
    evaluate_strata,
)


CANDIDATES = (
    ("F01", "R0-A", "M02", 1.0),
    ("F02", "R0-A", "M01", 10.0),
    ("F03", "R0-D", "M02", 1.0),
)

REFERENCE_RUN = (
    ROOT / "reports"
    / "FI05_20261201T194621_561023Z"
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():

    require(
        not git("status", "--porcelain").strip(),
        "Working tree must be clean",
    )

    # Referencias congeladas de FI05.
    reference_provenance = read_json(
        REFERENCE_RUN / "provenance.json"
    )

    reference_summary = read_json(
        REFERENCE_RUN / "summary.json"
    )

    references = {
        item["experiment_id"]: item
        for item in reference_summary
    }

    require(
        len(reference_summary) == len(references) == 60,
        "Invalid FI05 reference coverage",
    )

    original_path = (
        DATASET_ROOT / "Particiones"
        / "entrenamiento_original.jsonl"
    )

    balanced_path = (
        DATASET_ROOT / "Particiones"
        / "entrenamiento_balanceado.jsonl"
    )

    print("Cargando DS03 y DS04...")

    original = load_dataset(
        original_path,
        expected_sha256=DATASET_HASHES["DS03"],
        expected_rows=126969,
        field_limits=FIELD_LIMITS,
        max_request_bytes=MAX_REQUEST_BYTES,
    )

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

    print("Cargando metadatos de evaluacion...")

    source_metadata = load_source_metadata(
        original_path,
        expected_sha256=DATASET_HASHES["DS03"],
        expected_ids=[
            record.sample_id
            for record in original
        ],
    )

    # Verificar referencias antes de entrenar.
    for _, representation, model, value in CANDIDATES:
        for fold in range(5):

            config = TuningConfig(
                representation,
                model,
                value,
                fold,
            )

            reference = references[config.experiment_id]

            path = (
                REFERENCE_RUN
                / f"{config.experiment_id}.json"
            )

            require(
                file_hash(path).lower()
                == reference["report_sha256"].lower(),
                "FI05 report integrity mismatch",
            )

    run_id = datetime.now(timezone.utc).strftime(
        "FI06_STABILITY_%Y%m%dT%H%M%S_%fZ"
    )

    directory = ROOT / "reports" / run_id

    directory.mkdir(
        parents=True,
        exist_ok=False,
    )

    write_json(
        directory / "provenance.json",
        {
            "run_id": run_id,
            "protocol": "PEI-v1.0",
            "phase": "FI06.02",
            "git_revision": git("rev-parse", "HEAD").strip(),
            "reference_run": REFERENCE_RUN.name,
            "reference_summary_sha256": file_hash(
                REFERENCE_RUN / "summary.json"
            ),
            "dataset_hashes": {
                key: DATASET_HASHES[key]
                for key in ("DS03", "DS04", "P4")
            },
            "candidates": CANDIDATES,
            "expected_experiments": 15,
            "threadpools": threadpool_info(),
        },
    )

    summary = []

    for fold in range(5):

        fit_records, evaluation_records = split_development(
            original,
            balanced,
            groups,
            use_balanced=True,
            holdout=fold,
        )

        fit_hash = fingerprint_records(fit_records)

        evaluation_hash = fingerprint_records(
            evaluation_records
        )

        expected = reference_provenance["partitions"][
            str(fold)
        ]

        require(
            fit_hash == expected["fit_ids_sha256"],
            "FI05 fit identity mismatch",
        )

        require(
            evaluation_hash
            == expected["evaluation_ids_sha256"],
            "FI05 evaluation identity mismatch",
        )

        requests = [
            record.request
            for record in evaluation_records
        ]

        for candidate, representation, model, value in CANDIDATES:

            config = TuningConfig(
                representation,
                model,
                value,
                fold,
            )

            experiment_id = f"FI06-{candidate}-B{fold}"

            reference = references[config.experiment_id]

            print(f"\nEvaluando {experiment_id}...")

            result = run_experiment(
                original,
                balanced,
                groups,
                config=config,
            )

            require(
                result.fit_ids_sha256 == fit_hash,
                "Unexpected fit identity",
            )

            require(
                result.evaluation_ids_sha256
                == evaluation_hash,
                "Unexpected evaluation identity",
            )

            require(
                result.vectorizer.layout_hash
                == reference["layout_hash"],
                "FI05 layout mismatch",
            )

            require(
                result.confusion_matrix.tolist()
                == reference["confusion_matrix"],
                "FI05 confusion matrix mismatch",
            )

            # Evaluacion diagnostica, sin modificar solicitudes.
            batch = result.vectorizer.transform(requests)

            predictions = result.estimator.predict(batch)

            strata = evaluate_strata(
                evaluation_records,
                predictions,
                groups,
                source_metadata,
            )

            global_entry = next(
                entry for entry in strata
                if entry["dimension"] == "global"
            )

            require(
                global_entry["confusion_matrix"]
                == reference["confusion_matrix"],
                "Global stratum matrix mismatch",
            )

            require(
                global_entry["metrics"] == result.metrics,
                "Global stratum metrics mismatch",
            )

            report = {
                "experiment_id": experiment_id,
                "candidate_id": candidate,
                "fold": fold,
                "reference_experiment_id": config.experiment_id,
                "reference_report_sha256": (
                    reference["report_sha256"]
                ),
                "reference_equivalence": "PASS",
                "training": build_report(result),
                "strata": strata,
            }

            path = directory / f"{experiment_id}.json"

            write_json(path, report)

            entry = {
                "experiment_id": experiment_id,
                "candidate_id": candidate,
                "representation_id": representation,
                "model_id": model,
                "regularization_c": value,
                "fold": fold,
                "evaluation_rows": len(evaluation_records),
                "strata_count": len(strata),
                "macro_f1": result.metrics["macro_f1"],
                "reference_equivalence": "PASS",
                "report_sha256": file_hash(path),
            }

            summary.append(entry)

            print(
                f"[{len(summary)}/15] "
                f"{experiment_id} PASS"
            )

            print(json.dumps(entry, indent=2))

            del result, batch, predictions, strata, report

    require(
        len(summary) == 15,
        "Incomplete stability evaluation",
    )

    for candidate, _, _, _ in CANDIDATES:

        entries = [
            entry for entry in summary
            if entry["candidate_id"] == candidate
        ]

        require(
            len(entries) == 5
            and {entry["fold"] for entry in entries}
            == set(range(5)),
            "Invalid candidate fold coverage",
        )

        require(
            sum(
                entry["evaluation_rows"]
                for entry in entries
            ) == 126969,
            "Invalid candidate evaluation coverage",
        )

    # Comprobar integridad final de las entradas.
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

    write_json(
        directory / "summary.json",
        summary,
    )

    print(f"\nResultados: {directory}")
    print("FI06 STABILITY: 15/15 COMPLETED")


if __name__ == "__main__":
    main()
