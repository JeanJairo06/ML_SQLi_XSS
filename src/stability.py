
import hashlib
import json

from pathlib import Path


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
