"""Estadistica agregada de validacion interna; sin exportar IDs ni scores."""
from collections.abc import Mapping
import numpy as np
from .evaluation import calculate_metrics, safe_divide

BOOTSTRAP_REPS = 2000
BOOTSTRAP_SEED = 20261201
CONFIDENCE = 0.95


def extended_metrics(matrix: np.ndarray) -> dict:
    result = calculate_metrics(matrix)
    items = list(result['per_class'].values())
    for item in items:
        item['predicted'] = item['tp'] + item['fp']
        item['fpr'] = safe_divide(item['fp'], item['fp'] + item['tn'])
        item['fnr'] = safe_divide(item['fn'], item['support'])
    for metric in ('precision', 'recall'):
        values = [x[metric] for x in items]
        result['macro_' + metric] = (sum(values) / 3
            if all(x['support'] > 0 for x in items) and all(v is not None for v in values) else None)
    result['weighted_f1'] = sum(x['support'] * x['f1'] for x in items
                                if x['support']) / result['total']
    attacks = int(matrix[1:, :].sum())
    strict = int(matrix[1:, 0].sum())
    effective = strict + int(matrix[1:, 3:].sum())
    result.update(attack_support=attacks, false_alarms=int(matrix[0, 1:3].sum()),
                  missed_strict=strict, missed_effective=effective,
                  omission_strict=safe_divide(strict, attacks),
                  omission_effective=safe_divide(effective, attacks))
    return result


def metric_values(matrix: np.ndarray) -> dict:
    metrics = extended_metrics(matrix)
    values = {k: metrics[k] for k in ('accuracy', 'macro_f1', 'macro_precision',
        'macro_recall', 'weighted_f1', 'balanced_accuracy', 'far', 'coverage',
        'omission_strict', 'omission_effective', 'abstention_rate', 'error_rate')}
    for label, item in metrics['per_class'].items():
        for metric in ('precision', 'recall', 'f1', 'fpr', 'fnr'):
            values[f'{label}.{metric}'] = item[metric]
    return values


def cluster_intervals(group_matrices: Mapping[str, np.ndarray], *,
                      repetitions: int = BOOTSTRAP_REPS,
                      seed: int = BOOTSTRAP_SEED) -> dict:
    """Remuestreo de componentes completos, con reemplazo; percentiles 2.5/97.5.

    Si alguna replica no permite definir la metrica, no se publica intervalo
    para ella. No se exportan componentes ni sus matrices individuales.
    """
    if type(repetitions) is not int or repetitions < 1 or not group_matrices:
        raise ValueError('Invalid bootstrap design')
    matrices = []
    for key in sorted(group_matrices):
        m = group_matrices[key]
        calculate_metrics(m)  # valida forma, tipo, conteos y soporte total
        matrices.append(m.reshape(15))
    arr = np.stack(matrices).astype(np.int64, copy=False)
    g = len(arr)
    estimates = metric_values(arr.sum(axis=0).reshape(3, 5))
    draws = {k: [] for k in estimates}
    rng = np.random.default_rng(seed)
    if g >= 2:
        for _ in range(repetitions):
            weights = np.bincount(rng.integers(0, g, size=g), minlength=g)
            values = metric_values((weights @ arr).reshape(3, 5))
            for key, value in values.items():
                if value is not None:
                    draws[key].append(value)
    intervals = {}
    for key, point in estimates.items():
        valid = len(draws[key])
        bounds = (np.quantile(draws[key], [0.025, 0.975], method='linear').tolist()
                  if g >= 2 and point is not None and valid == repetitions else None)
        intervals[key] = {'estimate': point, 'interval_95': bounds,
                          'valid_replicates': valid,
                          'status': 'OK' if bounds is not None else 'N/A'}
    return {'method': 'component_percentile_bootstrap', 'confidence': CONFIDENCE,
            'repetitions': repetitions, 'seed': seed, 'groups': g,
            'interpretation': 'internal conditional uncertainty; not external independence',
            'metrics': intervals}
