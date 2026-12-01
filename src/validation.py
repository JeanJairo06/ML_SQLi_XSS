
from collections.abc import Mapping

from .contracts import (
    CaptureState,
    FieldObservation,
    HttpRequest,
    HTTP_CONTRACT_VERSION,
)

HTTP_FIELDS = ("method", "path", "query", "body")


def validate_field(field: FieldObservation, name: str) -> int:
    if not isinstance(field, FieldObservation):
        raise ValueError(f"Invalid field: {name}")

    if not isinstance(field.state, CaptureState):
        raise ValueError(f"Invalid capture state: {name}")

    raw = field.raw

    if field.state == CaptureState.PRESENT:
        if not isinstance(raw, str) or not raw:
            raise ValueError(f"Expected non-empty text: {name}")

    elif field.state == CaptureState.EMPTY:
        if not isinstance(raw, str) or raw != "":
            raise ValueError(f"Expected empty text: {name}")

    elif raw is not None:
        raise ValueError(f"Expected null: {name}")

    if name in ("method", "path"):
        if field.state != CaptureState.PRESENT:
            raise ValueError(f"Required field: {name}")

    if raw is None:
        return 0

    try:
        return len(raw.encode("utf-8", errors="strict"))
    except UnicodeEncodeError:
        raise ValueError(f"Invalid UTF-8: {name}") from None


def validate_http(
    request: HttpRequest,
    *,
    field_limits: Mapping[str, int],
    max_request_bytes: int,
) -> HttpRequest:
    if not isinstance(request, HttpRequest):
        raise ValueError("Invalid HTTP request")

    if set(field_limits) != set(HTTP_FIELDS):
        raise ValueError("Incomplete field limits")

    limits = (*field_limits.values(), max_request_bytes)

    if any(type(limit) is not int or limit <= 0 for limit in limits):
        raise ValueError("Invalid byte limits")

    total_bytes = 0

    # Validamos sin modificar el contenido original.
    for name in HTTP_FIELDS:
        field = getattr(request, name)
        size = validate_field(field, name)

        if size > field_limits[name]:
            raise ValueError(f"Field exceeds byte limit: {name}")

        total_bytes += size

    if total_bytes > max_request_bytes:
        raise ValueError("Request exceeds byte limit")

    return request


def parse_http_envelope(
    payload: Mapping,
    *,
    field_limits: Mapping[str, int],
    max_request_bytes: int,
) -> HttpRequest:

    if not isinstance(payload, Mapping):
        raise ValueError("Invalid HTTP envelope")

    if set(payload) != {"contract_version", "predictors"}:
        raise ValueError("Invalid envelope fields")

    if payload["contract_version"] != HTTP_CONTRACT_VERSION:
        raise ValueError("Unsupported contract version")

    predictors = payload["predictors"]

    if not isinstance(predictors, Mapping):
        raise ValueError("Invalid predictors")

    if set(predictors) != set(HTTP_FIELDS):
        raise ValueError("Invalid HTTP fields")

    observations = {}

    for name in HTTP_FIELDS:
        field = predictors[name]

        if not isinstance(field, Mapping):
            raise ValueError(f"Invalid field: {name}")

        if set(field) != {"state", "raw"}:
            raise ValueError(f"Invalid observation: {name}")

        try:
            state = CaptureState(field["state"])
        except (ValueError, TypeError):
            raise ValueError(f"Invalid capture state: {name}") from None

        observations[name] = FieldObservation(state, field["raw"])

    # Reutilizamos las mismas reglas de validación del entrenamiento.
    return validate_http(
        HttpRequest(**observations),
        field_limits=field_limits,
        max_request_bytes=max_request_bytes,
    )
