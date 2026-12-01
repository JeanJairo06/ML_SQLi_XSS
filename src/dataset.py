import hashlib
import json
import re
import csv
import io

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


FOLD_SEED = "OE3-F04-v1.0|20261201"


def load_train_groups(
    path: Path,
    *,
    expected_sha256: str,
    expected_rows: int,
) -> dict[str, str]:

    content = path.read_bytes()

    if hashlib.sha256(content).hexdigest() != expected_sha256:
        raise ValueError("Group map SHA-256 mismatch")

    groups = {}

    reader = csv.DictReader(
        io.StringIO(content.decode("utf-8-sig"))
    )

    if reader.fieldnames != [
        "sample_id", "strong_component_id", "role"
    ]:
        raise ValueError("Invalid group map header")

    for row in reader:
        if row["role"] != "train":
            continue

        sample_id = row["sample_id"]
        component = row["strong_component_id"]

        if not sample_id or not component:
            raise ValueError("Invalid group assignment")

        if sample_id in groups:
            raise ValueError("Duplicate group assignment")

        groups[sample_id] = component

    if len(groups) != expected_rows:
        raise ValueError("Incomplete training group map")

    return groups


def development_fold(component: str) -> int:
    # Conservamos la asignación original del OE3.
    key = f"{FOLD_SEED}|{component}"
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()

    return int(digest[:16], 16) % 5


def split_development(
    original: list[DatasetRecord],
    balanced: list[DatasetRecord],
    groups: dict[str, str],
    *,
    use_balanced: bool = False,
    holdout: int = 0,
) -> tuple[list[DatasetRecord], list[DatasetRecord]]:

    if type(holdout) is not int or not 0 <= holdout < 5:
        raise ValueError("Invalid holdout fold")

    original_by_id = {r.sample_id: r for r in original}
    balanced_by_id = {r.sample_id: r for r in balanced}

    if len(original_by_id) != len(original):
        raise ValueError("Duplicate original records")

    if len(balanced_by_id) != len(balanced):
        raise ValueError("Duplicate balanced records")

    if original_by_id.keys() != groups.keys():
        raise ValueError("Training group map mismatch")

    for sample_id, record in balanced_by_id.items():
        if original_by_id.get(sample_id) != record:
            raise ValueError("Invalid balanced subset")

    folds = {
        sample_id: development_fold(component)
        for sample_id, component in groups.items()
    }

    source = balanced if use_balanced else original

    fit = [
        r for r in source
        if folds[r.sample_id] != holdout
    ]

    evaluation = [
        r for r in original
        if folds[r.sample_id] == holdout
    ]

    if not fit or not evaluation:
        raise ValueError("Empty development partition")

    return fit, evaluation


    def class_support(
        records: list[DatasetRecord],
        groups: dict[str, str],
        *,
        require_all_classes: bool = False,
    ) -> dict:

        counts = {label: 0 for label in AttackClass}
        components = {label: set() for label in AttackClass}

        for record in records:
            if record.sample_id not in groups:
                raise ValueError("Missing group assignment")

            counts[record.target] += 1
            components[record.target].add(groups[record.sample_id])

        # El entrenamiento requiere representación de las tres clases.
        if require_all_classes and any(n == 0 for n in counts.values()):
            raise ValueError("Missing training class")

        return {
            label.value: {
                "samples": counts[label],
                "groups": len(components[label]),
            }
            for label in AttackClass
        }
