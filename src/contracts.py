
from dataclasses import dataclass
from enum import StrEnum

HTTP_CONTRACT_VERSION = "oe4.http.v1"


class CaptureState(StrEnum):
    PRESENT = "present"
    EMPTY = "empty"
    ABSENT = "absent"
    NOT_CAPTURED = "not_captured"
    REDACTED = "redacted"


class AttackClass(StrEnum):
    BENIGN = "benign"
    SQLI = "sqli"
    XSS = "xss"


# Orden canónico de las clases del modelo.
CLASS_ORDER = (
    AttackClass.BENIGN,
    AttackClass.SQLI,
    AttackClass.XSS,
)


@dataclass(frozen=True, slots=True)
class FieldObservation:
    state: CaptureState
    raw: str | None


@dataclass(frozen=True, slots=True)
class HttpRequest:
    method: FieldObservation
    path: FieldObservation
    query: FieldObservation
    body: FieldObservation
