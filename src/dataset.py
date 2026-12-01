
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
