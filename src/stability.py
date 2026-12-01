
import hashlib
import json

from collections import defaultdict
from pathlib import Path

import numpy as np

from src.dataset import class_support
from src.evaluation import (
    build_confusion_matrix,
    calculate_metrics,
)


def load_source_metadata(
    path: Path,
    *,
    expected_sha256: str,
    expected_ids,
) -> dict[str, tuple[str, ...]]:

    # Los metadatos permanecen fuera del modelo.
    expected_ids = set(expected_ids)

    if not expected_ids:
        raise ValueError("Empty expected sample set")

    sources = {}
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for line in stream:
            digest.update(line)

            record = json.loads(line)
            sample_id = record["sample_id"]

            if sample_id in sources:
                raise ValueError("Duplicate sample ID")

            values = record["metadata"]["sources"]

            if (
                not isinstance(values, list)
                or not values
                or any(
                    not isinstance(value, str)
                    or not value.strip()
                    for value in values
                )
            ):
                raise ValueError("Invalid source metadata")

            if len(set(values)) != len(values):
                raise ValueError("Duplicate source membership")

            sources[sample_id] = tuple(sorted(values))

    if digest.hexdigest().lower() != expected_sha256.lower():
        raise ValueError("Metadata dataset hash mismatch")

    if set(sources) != expected_ids:
        raise ValueError("Metadata sample coverage mismatch")

    return sources


def sample_strata(
    record,
    sources: tuple[str, ...],
) -> tuple:

    # Estados observados, sin alterar la solicitud.
    query_state = record.request.query.state.value
    body_state = record.request.body.state.value

    strata = [
        ("global", ("all",)),
        ("source_set", sources),
        ("query_capture", (query_state,)),
        ("body_capture", (body_state,)),
        (
            "joint_capture",
            (query_state, body_state),
        ),
    ]

    # Una muestra puede pertenecer a varias fuentes.
    strata.extend(
        ("source", (source,))
        for source in sources
    )

    return tuple(strata)


EXCLUSIVE_DIMENSIONS = (
    "source_set",
    "query_capture",
    "body_capture",
    "joint_capture",
)


def evaluate_strata(
    records,
    predictions,
    groups,
    source_metadata,
) -> list[dict]:

    records = tuple(records)
    predictions = tuple(predictions)

    if not records:
        raise ValueError("Empty evaluation records")

    if len(records) != len(predictions):
        raise ValueError("Prediction count mismatch")

    sample_ids = [record.sample_id for record in records]

    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError("Duplicate evaluation sample")

    if not set(sample_ids).issubset(source_metadata):
        raise ValueError("Missing source metadata")

    if not set(sample_ids).issubset(groups):
        raise ValueError("Missing group metadata")

    buckets = defaultdict(list)

    # Asignacion de muestras a estratos observados.
    for index, record in enumerate(records):
        sources = source_metadata[record.sample_id]

        if (
            not isinstance(sources, tuple)
            or not sources
            or any(
                not isinstance(source, str)
                or not source.strip()
                for source in sources
            )
            or len(set(sources)) != len(sources)
        ):
            raise ValueError("Invalid source membership")

        sources = tuple(sorted(sources))

        for key in sample_strata(record, sources):
            buckets[key].append(index)

    results = []

    for (dimension, values), indices in sorted(buckets.items()):

        selected = [
            records[index]
            for index in indices
        ]

        targets = [
            record.target
            for record in selected
        ]

        outcomes = [
            predictions[index]
            for index in indices
        ]

        matrix = build_confusion_matrix(
            targets,
            outcomes,
        )

        support = class_support(
            selected,
            groups,
            require_all_classes=False,
        )

        group_count = len({
            groups[record.sample_id]
            for record in selected
        })

        metrics = calculate_metrics(matrix)

        results.append({
            "dimension": dimension,
            "values": list(values),
            "samples": len(selected),
            "strong_components": group_count,
            "class_support": support,
            "confusion_matrix": matrix.tolist(),
            "metrics": metrics,
        })

    validate_strata_reconciliation(
        results,
        expected_rows=len(records),
    )

    return results


def validate_strata_reconciliation(
    results,
    *,
    expected_rows: int,
) -> None:

    global_entries = [
        entry for entry in results
        if entry["dimension"] == "global"
    ]

    if len(global_entries) != 1:
        raise ValueError("Invalid global stratum")

    global_entry = global_entries[0]

    reference = np.asarray(
        global_entry["confusion_matrix"],
        dtype=np.int64,
    )

    if reference.shape != (3, 5):
        raise ValueError("Invalid confusion matrix shape")

    if (
        global_entry["samples"] != expected_rows
        or int(reference.sum()) != expected_rows
    ):
        raise ValueError("Invalid global coverage")

    for entry in results:
        matrix = np.asarray(
            entry["confusion_matrix"],
            dtype=np.int64,
        )

        if (
            matrix.shape != (3, 5)
            or int(matrix.sum()) != entry["samples"]
            or np.any(matrix < 0)
        ):
            raise ValueError("Invalid stratum matrix")

    # Los estratos exclusivos deben reconstruir
    # exactamente la matriz de confusion global.
    for dimension in EXCLUSIVE_DIMENSIONS:

        entries = [
            entry for entry in results
            if entry["dimension"] == dimension
        ]

        if not entries:
            raise ValueError("Missing exclusive dimension")

        combined = np.sum([
            np.asarray(
                entry["confusion_matrix"],
                dtype=np.int64,
            )
            for entry in entries
        ], axis=0)

        if not np.array_equal(combined, reference):
            raise ValueError(
                f"Stratum reconciliation failed: {dimension}"
            )

    # La pertenencia por fuente puede solaparse.
    # Su soporte no tiene que coincidir con el global.
    source_entries = [
        entry for entry in results
        if entry["dimension"] == "source"
    ]

    source_sets = [
        entry for entry in results
        if entry["dimension"] == "source_set"
    ]

    expected_sources = {
        source
        for entry in source_sets
        for source in entry["values"]
    }

    observed_sources = [
        entry["values"][0]
        for entry in source_entries
    ]

    if (
        set(observed_sources) != expected_sources
        or len(observed_sources) != len(expected_sources)
    ):
        raise ValueError("Invalid source coverage")

    for entry in source_entries:
        source = entry["values"][0]

        expected_matrix = np.sum([
            np.asarray(
                item["confusion_matrix"],
                dtype=np.int64,
            )
            for item in source_sets
            if source in item["values"]
        ], axis=0)

        if not np.array_equal(
            expected_matrix,
            np.asarray(entry["confusion_matrix"]),
        ):
            raise ValueError("Source membership mismatch")
