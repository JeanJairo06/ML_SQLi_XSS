
import json

from datetime import datetime, timezone

import numpy as np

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

from run_stability import (
    CANDIDATES,
    REFERENCE_RUN,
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
)

from src.artifacts import (
    ModelBundle,
    TUNING_BUNDLE_VERSION,
    save_bundle_with_manifest,
    load_bundle,
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def main():

    require(
        not git("status", "--porcelain").strip(),
        "Working tree must be clean",
    )

    reference_provenance = read_json(
        REFERENCE_RUN / "provenance.json"
    )

    reference_summary = read_json(
        REFERENCE_RUN / "summary.json"
    )

    references = {
        entry["experiment_id"]: entry
        for entry in reference_summary
    }

    require(
        len(references) == len(reference_summary) == 60,
        "Invalid reference coverage",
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

    run_id = datetime.now(timezone.utc).strftime(
        "FI06_BUNDLES_%Y%m%dT%H%M%S_%fZ"
    )

    directory = ROOT / "models" / run_id

    directory.mkdir(
        parents=True,
        exist_ok=False,
    )

    provenance = {
        "run_id": run_id,
        "protocol": "PEI-v1.0",
        "phase": "FI06.03",
        "git_revision": git("rev-parse", "HEAD").strip(),
        "reference_run": REFERENCE_RUN.name,
        "reference_summary_sha256": file_hash(
            REFERENCE_RUN / "summary.json"
        ),
        "reference_provenance_sha256": file_hash(
            REFERENCE_RUN / "provenance.json"
        ),
        "dataset_hashes": {
            key: DATASET_HASHES[key]
            for key in ("DS03", "DS04", "P4")
        },
        "candidates": CANDIDATES,
        "expected_bundles": 15,
        "artifact_role": "development_benchmark",
    }

    write_json(
        directory / "provenance.json",
        provenance,
    )

    index = []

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

        expected = reference_provenance[
            "partitions"
        ][str(fold)]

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

            artifact_id = f"{candidate}-B{fold}"

            reference = references[
                config.experiment_id
            ]

            reference_path = (
                REFERENCE_RUN
                / f"{config.experiment_id}.json"
            )

            require(
                file_hash(reference_path).lower()
                == reference["report_sha256"].lower(),
                "FI05 report integrity mismatch",
            )

            print(f"\nGenerando {artifact_id}...")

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

            bundle = ModelBundle(
                config=config,
                vectorizer=result.vectorizer,
                estimator=result.estimator,
                bundle_version=TUNING_BUNDLE_VERSION,
            )

            target = directory / artifact_id

            target.mkdir(exist_ok=False)

            manifest = save_bundle_with_manifest(
                bundle, target
            )

            manifest_hash = file_hash(
                target / "manifest.json"
            )

            restored = load_bundle(
                target,
                expected_manifest_sha256=manifest_hash,
            )

            # Verificar la recuperacion sobre todo el fold.
            original_batch = bundle.vectorizer.transform(
                requests
            )

            restored_batch = restored.vectorizer.transform(
                requests
            )

            require(
                original_batch.layout_hash
                == restored_batch.layout_hash,
                "Restored layout mismatch",
            )

            require(
                original_batch.matrix.shape
                == restored_batch.matrix.shape,
                "Restored matrix shape mismatch",
            )

            require(
                (
                    original_batch.matrix
                    != restored_batch.matrix
                ).nnz == 0,
                "Restored representation mismatch",
            )

            original_output = (
                bundle.estimator.predict_with_scores(
                    original_batch
                )
            )

            restored_output = (
                restored.estimator.predict_with_scores(
                    restored_batch
                )
            )

            require(
                original_output.predictions
                == restored_output.predictions,
                "Roundtrip prediction mismatch",
            )

            require(
                np.array_equal(
                    original_output.scores,
                    restored_output.scores,
                ),
                "Roundtrip score mismatch",
            )

            artifact_bytes = manifest["artifact"]["bytes"]

            entry = {
                "artifact_id": artifact_id,
                "candidate_id": candidate,
                "representation_id": representation,
                "model_id": model,
                "regularization_c": value,
                "fold": fold,
                "treatment": "balanced",
                "reference_experiment_id": (
                    config.experiment_id
                ),
                "reference_report_sha256": (
                    reference["report_sha256"]
                ),
                "bundle_version": (
                    manifest["bundle_version"]
                ),
                "manifest_version": (
                    manifest["manifest_version"]
                ),
                "manifest_sha256": manifest_hash,
                "model_sha256": (
                    manifest["artifact"]["sha256"]
                ),
                "model_bytes": artifact_bytes,
                "model_mib": artifact_bytes / (1024 ** 2),
                "n_features": bundle.vectorizer.n_features,
                "layout_hash": bundle.vectorizer.layout_hash,
                "fit_ids_sha256": fit_hash,
                "evaluation_ids_sha256": evaluation_hash,
                "evaluation_rows": len(evaluation_records),
                "reference_equivalence": "PASS",
                "roundtrip": "PASS",
            }

            index.append(entry)

            print(
                f"[{len(index)}/15] {artifact_id} PASS"
            )

            print(json.dumps(
                entry,
                indent=2,
                allow_nan=False,
            ))

            del (
                result,
                bundle,
                restored,
                original_batch,
                restored_batch,
                original_output,
                restored_output,
            )

    expected_ids = {
        f"{candidate}-B{fold}"
        for candidate, _, _, _ in CANDIDATES
        for fold in range(5)
    }

    require(
        len(index) == 15
        and {entry["artifact_id"] for entry in index}
        == expected_ids,
        "Incomplete bundle coverage",
    )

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

    require(
        not git("status", "--porcelain").strip(),
        "Working tree changed during execution",
    )

    write_json(
        directory / "index.json",
        index,
    )

    print(f"\nArtefactos: {directory}")

    print("FI06 BUNDLES: 15/15 COMPLETED")


if __name__ == "__main__":
    main()
