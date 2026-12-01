
from .contracts import HttpRequest
from .extractor_oe3 import extract_record
from .validation import HTTP_FIELDS


FEATURE_IDS = tuple(
    f"FEAT-{index:03d}"
    for index in range(8, 18)
)

MANUAL_FIELDS = ("path", "query", "body")

MANUAL_REPRESENTATIONS = (
    "R1-A",
    "R1-B",
    "R1-C",
    "R1-D",
)


def manual_columns(
    representation_id: str,
) -> tuple[tuple[str, str], ...]:

    if representation_id not in MANUAL_REPRESENTATIONS:
        raise ValueError("Unsupported manual representation")

    columns = []

    for feature in FEATURE_IDS:
        for field in MANUAL_FIELDS:

            if representation_id == "R1-B":
                if field == "path" and feature != "FEAT-017":
                    continue

            if representation_id == "R1-C":
                if field == "body" and feature in (
                    "FEAT-008",
                    "FEAT-009",
                    "FEAT-010",
                ):
                    continue

            if representation_id == "R1-D":
                if field == "path":
                    continue

            columns.append((feature, field))

    return tuple(columns)


def project_manual(
    request: HttpRequest,
    *,
    representation_id: str,
) -> tuple[float | None, ...]:

    columns = manual_columns(representation_id)

    record = {
        "predictors": {
            field: getattr(request, field).raw
            for field in HTTP_FIELDS
        },
        "capture_status": {
            field: getattr(request, field).state.value
            for field in HTTP_FIELDS
        },
    }

    profile = (
        "legacy_scope_v02"
        if representation_id == "R1-B"
        else "fieldwise_path_v03"
    )

    extracted = extract_record(
        record,
        profile=profile,
    )

    features = extracted["features"]
    values = []

    # Conservamos los valores no observados.
    for feature, field in columns:
        value = features[feature]["by_field"][field]

        values.append(
            None if value is None else float(value)
        )

    return tuple(values)
