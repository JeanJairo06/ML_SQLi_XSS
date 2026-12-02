"""Evaluacion offline de F03 congelado, exclusivamente transformacion e inferencia."""
import csv
import hashlib
import io
from collections import Counter
from pathlib import Path
import re
import numpy as np
from sklearn.metrics import roc_curve, roc_auc_score, precision_recall_curve, average_precision_score
from .artifacts import FINAL_BUNDLE_VERSION
from .contracts import CLASS_ORDER
from .dataset import DatasetRecord, class_support
from .evaluation import OUTCOME_ORDER, EvaluationOutcome, build_confusion_matrix
from .statistics import extended_metrics, cluster_intervals, BOOTSTRAP_REPS, BOOTSTRAP_SEED
from .training import FinalTrainingConfig
from .stability import evaluate_strata

ROLE_COUNTS = {'train': 126969, 'validation': 27207, 'test': 27207}
EXPECTED_VALIDATION = {'benign': 8954, 'sqli': 15069, 'xss': 3184}
BATCH_SIZE = 128


def load_validation_groups(path: Path, *, expected_sha256: str,
                           expected_counts: dict = ROLE_COUNTS,
                           expected_components: int | None = 131157) -> dict[str, str]:
    """Lee solo el mapa de roles P4, nunca el contenido de DS06."""
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != expected_sha256:
        raise ValueError('P4 integrity mismatch')
    reader = csv.DictReader(io.StringIO(content.decode('utf-8-sig')), strict=True)
    if reader.fieldnames != ['sample_id', 'strong_component_id', 'role']:
        raise ValueError('Invalid P4 header')
    seen = set()
    component_roles = {}
    counts = Counter()
    validation = {}
    for row in reader:
        if None in row or any(value is None for value in row.values()):
            raise ValueError('Invalid P4 row')
        sid, component, role = (row[k] for k in reader.fieldnames)
        if not re.fullmatch(r'[0-9a-f]{64}', sid) or not component or component != component.strip() or role not in expected_counts:
            raise ValueError('Invalid P4 assignment')
        if sid in seen or component_roles.setdefault(component, role) != role:
            raise ValueError('Duplicate ID or cross-role component')
        seen.add(sid)
        counts[role] += 1
        if role == 'validation':
            validation[sid] = component
    if dict(counts) != expected_counts:
        raise ValueError('Unexpected role support')
    if expected_components is not None and len(component_roles) != expected_components:
        raise ValueError('Unexpected strong component count')
    return validation


def validate_partition(records: list[DatasetRecord], groups: dict[str, str], *,
                       expected_support: dict = EXPECTED_VALIDATION) -> dict:
    ids = {r.sample_id for r in records}
    if not records or len(ids) != len(records) or ids != groups.keys():
        raise ValueError('Validation membership mismatch')
    support = class_support(records, groups, require_all_classes=True)
    if {k: v['samples'] for k, v in support.items()} != expected_support:
        raise ValueError('Validation class support mismatch')
    return support


def normalized_rows(matrix: np.ndarray) -> list:
    return [[float(x / row.sum()) if row.sum() else None for x in row] for row in matrix]


def score_curves(targets, scores: np.ndarray) -> dict:
    """Curvas one-vs-rest de margenes, no probabilidades ni umbrales exportados."""
    if scores.shape != (len(targets), 3) or not np.isfinite(scores).all():
        raise ValueError('Invalid score array')
    result = {}
    for i, label in enumerate(CLASS_ORDER):
        y = np.array([x == label for x in targets], dtype=bool)
        if not y.any() or y.all():
            result[label.value] = None
            continue
        fpr, tpr, _ = roc_curve(y, scores[:, i], drop_intermediate=False)
        precision, recall, _ = precision_recall_curve(y, scores[:, i])
        result[label.value] = {'roc_auc': float(roc_auc_score(y, scores[:, i])),
            'average_precision': float(average_precision_score(y, scores[:, i])),
            'roc': {'fpr': fpr.tolist(), 'tpr': tpr.tolist()},
            'pr': {'precision': precision.tolist(), 'recall': recall.tolist()}}
    return {'score_kind': 'margin', 'method': 'one_vs_rest', 'classes': result}


def evaluate_frozen(bundle, records, groups, source_metadata, *, expected_support=EXPECTED_VALIDATION,
                    repetitions=BOOTSTRAP_REPS, seed=BOOTSTRAP_SEED) -> dict:
    support = validate_partition(records, groups, expected_support=expected_support)
    if set(source_metadata) != {r.sample_id for r in records}:
        raise ValueError('Source coverage mismatch')
    for sources in source_metadata.values():
        if (not isinstance(sources, tuple) or not sources
                or any(not isinstance(v, str) or not v.strip() for v in sources)
                or len(set(sources)) != len(sources)):
            raise ValueError('Invalid source membership')
    bundle.validate()
    if bundle.config != FinalTrainingConfig() or bundle.bundle_version != FINAL_BUNDLE_VERSION:
        raise ValueError('Expected final F03 bundle')
    targets = [r.target for r in records]
    outcomes = []
    scores = []
    failed_batches = 0
    zero_rows = 0
    for start in range(0, len(records), BATCH_SIZE):
        chunk = records[start:start + BATCH_SIZE]
        try:
            batch = bundle.vectorizer.transform([r.request for r in chunk])
            prediction = bundle.estimator.predict_with_scores(batch)
            if (prediction.n_rows != len(chunk) or prediction.classes != CLASS_ORDER
                    or prediction.model_id != 'M02' or prediction.score_kind != 'margin'):
                raise ValueError('Prediction contract mismatch')
            zero_rows += int(np.count_nonzero(np.diff(batch.matrix.indptr) == 0))
            outcomes.extend(prediction.predictions)
            scores.append(prediction.scores.copy())
        except Exception:
            # Sin reintentos ni sustitucion por benign. Fallo tecnico del lote.
            failed_batches += 1
            outcomes.extend([EvaluationOutcome.ERROR] * len(chunk))
    matrix = build_confusion_matrix(targets, outcomes)
    gm = {}
    for record, outcome in zip(records, outcomes):
        i, j = CLASS_ORDER.index(record.target), OUTCOME_ORDER.index(outcome)
        component = groups[record.sample_id]
        if component not in gm:
            gm[component] = np.zeros((3, 5), dtype=np.int64)
        gm[component][i, j] += 1
    if not np.array_equal(sum(gm.values()), matrix):
        raise ValueError('Group reconciliation failed')
    strata = evaluate_strata(records, outcomes, groups, source_metadata)
    for entry in strata:
        entry['metrics'] = extended_metrics(np.asarray(entry['confusion_matrix'], dtype=np.int64))
    return {'status': 'FAIL' if failed_batches else 'PASS', 'support': support,
            'matrix': matrix.tolist(), 'row_labels': [x.value for x in CLASS_ORDER],
            'column_labels': [x.value for x in OUTCOME_ORDER],
            'normalized_rows': normalized_rows(matrix),
            'metrics': extended_metrics(matrix), 'failed_batches': failed_batches,
            'zero_rows_transformed': zero_rows,
            'intervals': cluster_intervals(gm, repetitions=repetitions, seed=seed),
            'segments': strata,
            'curves': None if failed_batches else score_curves(targets, np.concatenate(scores))}
