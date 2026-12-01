import hashlib
import json
import re

from dataclasses import dataclass
from pathlib import Path
from collections.abc import Mapping

from .contracts import AttackClass, CaptureState, FieldObservation, HttpRequest
from .validation import HTTP_FIELDS, validate_http


def adapt_row(
    row: Mapping,
    *,
    field_limits: Mapping[str, int],
    max_request_bytes: int,
) -> tuple[HttpRequest, AttackClass]:

    if not isinstance(row, Mapping):
        raise ValueError("Invalid dataset row")

    predictors = row.get("predictors")
    statuses = row.get("capture_status")

    for section in (predictors, statuses):
        if not isinstance(section, Mapping):
            raise ValueError("Invalid dataset structure")

        if set(section) != set(HTTP_FIELDS):
            raise ValueError("Invalid HTTP fields")

    observations = {}

    for name in HTTP_FIELDS:
        try:
            state = CaptureState(statuses[name])
        except (ValueError, TypeError):
            raise ValueError(f"Invalid capture state: {name}") from None

        raw = predictors[name]

        # No trasladamos contenido redactado al modelo.
        if state == CaptureState.REDACTED:
            if raw is not None and not isinstance(raw, str):
                raise ValueError(f"Invalid redacted field: {name}")

            raw = None

        observations[name] = FieldObservation(state, raw)

    request = HttpRequest(**observations)

    validate_http(
        request,
        field_limits=field_limits,
        max_request_bytes=max_request_bytes,
    )

    try:
        target = AttackClass(row.get("target"))
    except (ValueError, TypeError):
        raise ValueError("Invalid target class") from None

    return request, target


@dataclass(frozen=True, slots=True)
class DatasetRecord:
    sample_id: str
    request: HttpRequest
    target: AttackClass


def unique_object(pairs):
    result = {}

    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")

        result[key] = value

    return result


def reject_constant(value):
    raise ValueError("Invalid JSON constant")


def load_dataset(
    path: Path,
    *,
    expected_sha256: str,
    expected_rows: int,
    field_limits: Mapping[str, int],
    max_request_bytes: int,
) -> list[DatasetRecord]:

    records = []
    sample_ids = set()
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for line_number, raw in enumerate(file, 1):
            digest.update(raw)

            try:
                row = json.loads(
                    raw.decode("utf-8"),
                    object_pairs_hook=unique_object,
                    parse_constant=reject_constant,
                )

                request, target = adapt_row(
                    row,
                    field_limits=field_limits,
                    max_request_bytes=max_request_bytes,
                )

                sample_id = row.get("sample_id")

                if not isinstance(sample_id, str):
                    raise ValueError("Invalid sample ID")

                if not re.fullmatch(r"[0-9a-f]{64}", sample_id):
                    raise ValueError("Invalid sample ID")

                if sample_id in sample_ids:
                    raise ValueError("Duplicate sample ID")

                sample_ids.add(sample_id)
                records.append(
                    DatasetRecord(sample_id, request, target)
                )

            except (ValueError, TypeError, RecursionError):
                raise ValueError(
                    f"Invalid record at line {line_number}"
                ) from None

    # Los registros se entregan solo si la integridad coincide.
    if digest.hexdigest() != expected_sha256:
        raise ValueError("Dataset SHA-256 mismatch")

    if len(records) != expected_rows:
        raise ValueError("Unexpected dataset size")

    return records
