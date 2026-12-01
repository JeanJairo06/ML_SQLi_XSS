#!/usr/bin/env python3
"""OE3: extracción determinista no supervisada de FEAT-008..FEAT-017.

NO entrena modelos, NO utiliza target ni metadata, NO normaliza ni reconstruye
texto ausente, y NO extrae información del dataset OE2 sin que el operador
le proporcione explícitamente una ruta privada. Python >=3.10; solo stdlib.
"""
from __future__ import annotations

import argparse
import os
from collections import Counter
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import string
from typing import Any

VERSION = "0.3.0"
FEATURE_IDS = tuple(f"FEAT-{i:03d}" for i in range(8, 18))
STATES = {"present", "empty", "absent", "not_captured", "redacted"}
OBSERVED_STATES = {"present", "empty"}
FIELDS = ("method", "path", "query", "body")
DEFAULT_PROFILE = "fieldwise_path_v03"
PROFILE_SCOPES = {
    # Mantiene el alcance FEAT-008..016 de V0.2 sin modificar definiciones.
    "legacy_scope_v02": {
        fid: (("path", "query", "body") if fid == "FEAT-017" else ("query", "body"))
        for fid in FEATURE_IDS
    },
    # Extensión EXPLORATORIA del alcance a path para FEAT-008..016.
    # No equivale a relevancia discriminativa ni sustituye resultados V0.2.
    "fieldwise_path_v03": {fid: ("path", "query", "body") for fid in FEATURE_IDS},
}
FEATURE_FIELDS = PROFILE_SCOPES[DEFAULT_PROFILE]
SPECIAL_CHARS = frozenset(string.punctuation)  # ASCII; excluye whitespace y caracteres no ASCII
SQL_KEYWORDS = (
    "select", "union", "insert", "update", "delete", "drop", "alter", "create",
    "where", "from", "exec", "execute", "waitfor", "sleep", "information_schema",
)
SQL_WORD_RX = re.compile(r"(?<![a-z0-9_])(?:" + "|".join(SQL_KEYWORDS) + r")(?![a-z0-9_])", re.IGNORECASE)
# No son pruebas de ataque; son señales sintácticas definidas ex ante.
SQL_OPERATOR_RX = re.compile(
    r"--|/\*|\*/|#|\|\||&&|!=|<>|(?<![a-z0-9_])(?:or|and)\s+\d+\s*=\s*\d+(?![a-z0-9_])",
    re.IGNORECASE,
)
JS_FUNCTION_RX = re.compile(
    r"(?<![a-z0-9_$])(?:alert|eval|confirm|prompt|document\s*\.\s*write|"
    r"string\s*\.\s*fromcharcode|settimeout|function)\s*\(", re.IGNORECASE
)
PERCENT_ENCODING_RX = re.compile(r"%[0-9a-fA-F]{2}")
HTML_ATTRS = frozenset({"src", "href", "action", "formaction", "style", "srcdoc", "data", "codebase"})
JS_EVENTS = frozenset({"onerror", "onload", "onclick", "onmouseover", "onsubmit", "onfocus", "oninput", "onmouseenter", "onanimationstart", "onchange", "onblur", "onkeydown"})
MAX_TEXT_CHARS = 1_000_000


class ContractError(ValueError):
    """Contradicción o ausencia de campos obligatorios del contrato OE2."""


class _TagSignals(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.tags = 0
        self.attrs = 0
        self.events = 0

    def _on_tag(self, attrs: list[tuple[str, str | None]]) -> None:
        self.tags += 1
        for key, _ in attrs:
            key = key.lower()
            self.attrs += key in HTML_ATTRS
            self.events += key in JS_EVENTS

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self._on_tag(attrs)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self._on_tag(attrs)

    def handle_endtag(self, tag: str) -> None:
        self.tags += 1


def validate_record(record: dict[str, Any]) -> dict[str, tuple[str, str | None]]:
    """Contrato estricto: errores por incoherencia estado/valor, sin exponer texto.

    - present -> string no vacío
    - empty -> string vacío exactamente (NO null)
    - absent y not_captured -> null exactamente (NO texto ni vacío)
    - redacted -> null o placeholder string; NUNCA procesar contenido.

    El control estricto es intencionadamente incompatible con entradas incoherentes
    que V0.2 aceptaba. Debe verificarse contra el candidato local antes de usarlo.
    """
    if not isinstance(record, dict):
        raise ContractError("Se requiere un objeto JSON de solicitud")
    predictors, statuses = record.get("predictors"), record.get("capture_status")
    if not isinstance(predictors, dict) or not isinstance(statuses, dict):
        raise ContractError("Se requieren objetos predictors y capture_status")
    contract: dict[str, tuple[str, str | None]] = {}
    for field in FIELDS:
        if field not in predictors or field not in statuses:
            raise ContractError(f"Falta campo del contrato: {field}")
        status = statuses[field]
        if not isinstance(status, str) or status not in STATES:
            raise ContractError(f"Estado inválido para {field}")
        value = predictors[field]
        if value is not None and not isinstance(value, str):
            raise ContractError(f"Tipo inválido para {field}")
        if status == "present" and (not isinstance(value, str) or not value):
            raise ContractError(f"{field}: present exige string no vacío")
        elif status == "empty" and value != "":
            raise ContractError(f"{field}: empty exige string vacío (no null)")
        elif status in {"absent", "not_captured"} and value is not None:
            raise ContractError(f"{field}: {status} exige null")
        if isinstance(value, str) and len(value) > MAX_TEXT_CHARS and status in OBSERVED_STATES:
            raise ContractError(f"{field}: longitud de entrada supera límite")
        # Redacted NO se lee ni se transfiere como texto.
        contract[field] = (status, value if status == "present" else ("" if status == "empty" else None))
    return contract


def _count_special(text: str) -> int:
    return sum(ch in SPECIAL_CHARS for ch in text)


def _digit_ratio(text: str) -> float:
    return sum("0" <= ch <= "9" for ch in text) / len(text) if text else 0.0


def _tag_stats(text: str) -> tuple[int, int, int]:
    parser = _TagSignals()
    try:
        parser.feed(text)
        parser.close()
    except (ValueError, AssertionError):
        # Inconsistencias de parser no deben transformarse en falsos ceros.
        raise ContractError("Texto no analizable por el parser HTML conservador")
    return parser.tags, parser.attrs, parser.events


def _extract_text_features(text: str) -> dict[str, int | float]:
    special = _count_special(text)
    tags, attrs, events = _tag_stats(text)
    return {
        "FEAT-008": special,
        "FEAT-009": special / len(text) if text else 0.0,
        "FEAT-010": _digit_ratio(text),
        "FEAT-011": len(SQL_WORD_RX.findall(text)),
        "FEAT-012": len(SQL_OPERATOR_RX.findall(text)),
        "FEAT-013": tags,
        "FEAT-014": attrs,
        "FEAT-015": events,
        "FEAT-016": len(JS_FUNCTION_RX.findall(text)),
        "FEAT-017": len(PERCENT_ENCODING_RX.findall(text)),
    }


def extract_record(record: dict[str, Any], *, profile: str = DEFAULT_PROFILE) -> dict[str, Any]:
    """Extrae por campo + máscara, conservando semántica de observabilidad.

    observed_aggregate es una estadística del SUBCONJUNTO de campos observados:
    nunca debe tratarse como valor completo si aggregate_scope == "partial".
    No se rellena ningún campo faltante con cero.

    legacy_scope_v02 mantiene el alcance previo para comparación de cobertura;
    fieldwise_path_v03 añade path de forma exploratoria a FEAT-008..016.
    """
    if profile not in PROFILE_SCOPES:
        raise ContractError("Perfil de extracción no reconocido")
    contract = validate_record(record)
    per_field: dict[str, dict[str, int | float]] = {}
    for field in ("path", "query", "body"):
        status, text = contract[field]
        if status in OBSERVED_STATES:
            assert text is not None
            per_field[field] = _extract_text_features(text)
    features: dict[str, Any] = {}
    for fid, applies in PROFILE_SCOPES[profile].items():
        mask = {field: field in per_field for field in applies}
        values = {field: per_field[field][fid] if mask[field] else None for field in applies}
        n_obs = sum(mask.values())
        complete = n_obs == len(applies)
        scope = "complete" if complete else ("partial" if n_obs else "unavailable")
        observed_aggregate: int | float | None = None
        observed_length = sum(len(contract[f][1] or "") for f in applies if mask[f])
        if n_obs:
            if fid in {"FEAT-009", "FEAT-010"}:
                if fid == "FEAT-009":
                    numerator = sum(_count_special(contract[f][1] or "") for f in applies if mask[f])
                else:
                    numerator = sum(sum("0" <= ch <= "9" for ch in (contract[f][1] or "")) for f in applies if mask[f])
                observed_aggregate = numerator / observed_length if observed_length else 0.0
            else:
                observed_aggregate = sum(v for v in values.values() if v is not None)
        features[fid] = {
            "by_field": values,
            "observed_mask": mask,
            "observed_fields": n_obs,
            "required_fields": len(applies),
            "observed_length": observed_length,
            "aggregate_scope": scope,
            "observed_aggregate": observed_aggregate,
            "complete": complete,
            # Campo legado: se conserva, pero NUNCA se usa para filtrar registros triclase.
            "total_if_complete": observed_aggregate if complete else None,
        }
    return {
        "extractor_version": VERSION,
        "profile": profile,
        "capture_states": {field: contract[field][0] for field in FIELDS},
        "observed_mask": {field: contract[field][0] in OBSERVED_STATES for field in FIELDS},
        "features": features,
    }


def audit_stream(path: Path, *, require_synthetic: bool = True,
                 profile: str = DEFAULT_PROFILE) -> dict[str, Any]:
    """Auditoría sintética/privada genérica, solo agregados. No lee etiquetas."""
    counts = {field: Counter() for field in FIELDS}
    available, partial, unusable = Counter(), Counter(), Counter()
    field_observed = Counter()
    by_feat_field = {fid: Counter() for fid in FEATURE_IDS}
    total = 0
    with path.open("r", encoding="utf-8") as source:
        for rowno, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                if require_synthetic and record.get("fixture_type") != "synthetic":
                    raise ContractError("Entrada no sintética: se requiere autorización privada")
                result = extract_record(record, profile=profile)
            except (json.JSONDecodeError, ContractError, TypeError) as exc:
                # El mensaje nunca imprime texto de solicitudes; solo fila y tipo.
                raise ContractError(f"Fila {rowno}: error de contrato/JSON ({type(exc).__name__})") from None
            total += 1
            for field, status in result["capture_states"].items():
                counts[field][status] += 1
                if status in OBSERVED_STATES:
                    field_observed[field] += 1
            for fid, detail in result["features"].items():
                if detail["aggregate_scope"] == "complete": available[fid] += 1
                elif detail["aggregate_scope"] == "partial": partial[fid] += 1
                else: unusable[fid] += 1
                for field, mask in detail["observed_mask"].items():
                    if mask: by_feat_field[fid][field] += 1
    return {
        "extractor_version": VERSION, "profile": profile, "rows_validated": total,
        "states_by_field": {f: dict(s) for f, s in counts.items()},
        "observable_by_field": dict(field_observed),
        "features_complete_by_id": dict(available),
        "features_partial_by_id": dict(partial),
        "features_unavailable_by_id": dict(unusable),
        "feature_field_observed_by_id": {f: dict(c) for f, c in by_feat_field.items()},
        "contains_labels_or_samples": False,
    }


def extract_stream(inp: Path, out: Path, *, require_synthetic: bool = True,
                   profile: str = DEFAULT_PROFILE, allow_private_derived_output: bool = False) -> dict[str, Any]:
    """Exporta vectores derivados a destino NUEVO local, no exporta texto/IDs.

    Los vectores individuales son información derivada sensible; ante un
    candidato real exige autorización expresa separada de la lectura privada.
    """
    if not require_synthetic and not allow_private_derived_output:
        raise PermissionError("La exportación derivada privada requiere --allow-derived-output")
    if inp.resolve() == out.resolve():
        raise ValueError("Entrada y salida deben diferir")
    if out.exists():
        raise FileExistsError("Destino existente: no se sobrescribe")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    total = 0
    try:
        fd = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        with inp.open("r", encoding="utf-8") as src, os.fdopen(fd, "w", encoding="utf-8") as dest:
            for rowno, line in enumerate(src, 1):
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                    if require_synthetic and rec.get("fixture_type") != "synthetic":
                        raise ContractError("Entrada no sintética: se requiere autorización privada")
                    result = extract_record(rec, profile=profile)
                except (json.JSONDecodeError, ContractError, TypeError):
                    raise ContractError(f"Fila {rowno}: error de contrato/JSON") from None
                dest.write(json.dumps(result, sort_keys=True, ensure_ascii=False) + "\n")
                total += 1
        # No overwrite incluso si existiera carrera entre cálculo y final.
        os.link(tmp, out)
    finally:
        if tmp.exists(): tmp.unlink()
    return {"extractor_version": VERSION, "profile": profile,
            "records_written": total, "numeric_feature_families": len(FEATURE_IDS),
            "no_raw_text_or_ids_in_output": True}


def main() -> None:
    parser = argparse.ArgumentParser(description="OE3 V0.3: extracción determinista por campo y máscara")
    sp = parser.add_subparsers(dest="mode", required=True)
    audit = sp.add_parser("audit", help="Solo informe agregado, sin datos por solicitud")
    extract = sp.add_parser("extract", help="Vectores derivados individuales, solo destino local nuevo")
    for sub in (audit, extract):
        sub.add_argument("--input", required=True, type=Path)
        sub.add_argument("--profile", choices=tuple(PROFILE_SCOPES), default=DEFAULT_PROFILE)
        sub.add_argument("--allow-private-input", action="store_true",
                         help="Autorización de lectura privada (no sube datos)")
    extract.add_argument("--output", required=True, type=Path)
    extract.add_argument("--allow-derived-output", action="store_true",
                         help="Autorización adicional para vectores privados derivados")
    args = parser.parse_args()
    if args.mode == "audit":
        result = audit_stream(args.input, require_synthetic=not args.allow_private_input,
                              profile=args.profile)
    else:
        result = extract_stream(args.input, args.output,
                                require_synthetic=not args.allow_private_input,
                                profile=args.profile,
                                allow_private_derived_output=args.allow_derived_output)
    print(json.dumps(result, sort_keys=True, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
