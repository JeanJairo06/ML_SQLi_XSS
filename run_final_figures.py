"""FI07.07: reproduce las figuras de validación sin entrenar ni predecir.

Entrada: carpeta de informes de FI07.06.04 o ZIP original de informes.
Salida: siete figuras PNG (600 dpi) y SVG, tabla de IC y manifiesto de generación.
No carga Joblib, DS05 ni DS06.
"""
import argparse
import csv
import hashlib
import json
import pathlib
import platform
import zipfile
from collections import defaultdict

import numpy as np
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

EXPECTED_RUN = 'FI07_VALIDATION_20261202T010421_223227Z'
EXPECTED_REPORT = 'd9e1932116082617644145be4359f10713f800211fa9dcc3018a08716e18269d'
EXPECTED_PROVENANCE = '28aacd0d4ad6f093c46a6917806d15c94bc21853a6a789bb1135a6afd7fb37ad'
EXPECTED_MODEL = '9cd217efc969c059f326d03634ab52432f7fe7ce81aff419115e018983ff243f'
EXPECTED_MANIFEST = 'cb5cec214286628ea0323acba2f8cda0d34c93a77a52f968af12120e1b0afa20'
EXPECTED_DATASET = 'cee790478561f9453bd47502a77083f7ef92bab126ee859b9641aec60094feb5'


def sha(content):
    return hashlib.sha256(content).hexdigest()


def load_reports(source):
    """Lee exclusivamente los tres informes agregados, sin extraer el ZIP."""
    names = ('evaluation', 'summary', 'provenance')
    if source.is_dir():
        return {name: (source / (name + '.json')).read_bytes() for name in names}
    with zipfile.ZipFile(source) as archive:
        if archive.testzip() is not None:
            raise ValueError('ZIP de informes corrupto')
        reports = {}
        for name in names:
            matches = [entry for entry in archive.namelist()
                       if pathlib.PurePosixPath(entry).name == name + '.json']
            if len(matches) != 1:
                raise ValueError(f'Informe ausente o ambiguo: {name}')
            reports[name] = archive.read(matches[0])
        return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--validation-report', type=pathlib.Path, required=True,
                        help='Directorio de la corrida o ZIP de informes')
    parser.add_argument('--output-dir', type=pathlib.Path, required=True,
                        help='Directorio nuevo de figuras; no se sobrescribe')
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('No ejecutar con -O: los controles de auditoría son obligatorios')
    source = args.validation_report.resolve()
    out = args.output_dir.resolve()
    if out.exists():
        raise FileExistsError(f'El directorio de salida ya existe: {out}')
    reports = load_reports(source)
    read = reports.__getitem__
    # Fijar la identidad de los informes y del modelo antes de generar archivos.
    summary = json.loads(read('summary'))
    provenance = json.loads(read('provenance'))
    if not (sha(read('evaluation')) == EXPECTED_REPORT == summary['evaluation_sha256']
            and sha(read('provenance')) == EXPECTED_PROVENANCE == summary['provenance_sha256']
            and summary['run_id'] == provenance['run_id'] == EXPECTED_RUN
            and summary['status'] == 'PASS'
            and summary['manifest_sha256'] == provenance['manifest_sha256'] == EXPECTED_MANIFEST
            and summary['model_sha256'] == provenance['model_sha256'] == EXPECTED_MODEL
            and provenance['dataset_hashes']['DS05'] == EXPECTED_DATASET
            and summary['fit_count'] == provenance['fit_count'] == 0
            and provenance['DS06_access'] is False):
        raise ValueError('Los informes no corresponden a la validación congelada FI07')
    # Controles estadísticos del generador original.
    d = json.loads(read('evaluation'))
    s = json.loads(read('summary'))
    v = json.loads(read('provenance'))
    assert sha(read('evaluation')) == s['evaluation_sha256'] == 'd9e1932116082617644145be4359f10713f800211fa9dcc3018a08716e18269d'
    assert sha(read('provenance')) == s['provenance_sha256']
    M = np.array(d['matrix'])
    m = d['metrics']
    names = ['Benigno', 'SQLi', 'XSS']
    cols = names + ['Abstención', 'Error']
    support = M.sum(axis=1)
    assert list(support) == [8954, 15069, 3184]
    assert M.sum() == 27207
    assert np.trace(M) == 27053
    assert np.allclose(M / support[:, None], d['normalized_rows'])
    F = []
    for i, k in enumerate(d['row_labels']):
        t = M[i, i]
        fp = M[:, i].sum() - t
        fn = support[i] - t
        tn = M.sum() - t - fp - fn
        a = m['per_class'][k]
        expected = dict(tp=t, fp=fp, fn=fn, tn=tn, precision=t / (t + fp), recall=t / (t + fn), f1=2 * t / (2 * t + fp + fn), fpr=fp / (fp + tn), fnr=fn / (fn + t))
        assert all((np.isclose(a[j], val) for j, val in expected.items()))
        F.append(expected['f1'])
    assert np.isclose(np.mean(F), m['macro_f1'])
    assert np.isclose(np.trace(M) / M.sum(), m['accuracy'])
    assert np.isclose(M[0, 1:3].sum() / support[0], m['far'])
    assert np.isclose(M[1:, 0].sum() / support[1:].sum(), m['omission_effective'])
    groups = defaultdict(lambda: np.zeros((3, 5), dtype=int))
    for seg in d['segments']:
        groups[seg['dimension']] += np.array(seg['confusion_matrix'])
    assert all((np.array_equal(x, M) for x in groups.values()))
    for k, a in d['intervals']['metrics'].items():
        e = m['per_class'][k.split('.')[0]][k.split('.')[1]] if '.' in k else m[k]
        assert np.isclose(e, a['estimate'])
        assert a['valid_replicates'] == 2000
        assert 0 <= a['interval_95'][0] <= a['interval_95'][1] <= 1
    for k, c in d['curves']['classes'].items():
        assert np.isclose(np.trapezoid(c['roc']['tpr'], c['roc']['fpr']), c['roc_auc']) if hasattr(np, 'trapz') else np.isclose(np.trapezoid(c['roc']['tpr'], c['roc']['fpr']), c['roc_auc'])
        assert np.isclose(-np.sum(np.diff(c['pr']['recall']) * np.array(c['pr']['precision'])[:-1]), c['average_precision'])
    print('Auditoría de informes: PASS')
    out.mkdir(parents=True, exist_ok=False)
    # Generar las mismas siete figuras del expediente FI07.07.
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.facecolor': 'white', 'svg.fonttype': 'none'})

    def finish(fig, n, caption):
        fig.text(0.5, 0.015, caption, ha='center', fontsize=8, color='#444444')
        fig.tight_layout(rect=[0, 0.045, 1, 1])
        fig.savefig(out / (n + '.png'), dpi=600, bbox_inches='tight', pad_inches=0.13)
        fig.savefig(out / (n + '.svg'), bbox_inches='tight', pad_inches=0.13)
        plt.close(fig)
    cap = 'Fuente: FI07.06.04 · DS05 (n = 27 207) · F03 congelado · Validación interna'
    for norm, n in [(False, 'FIG01_Confusion_absoluta'), (True, 'FIG02_Confusion_normalizada')]:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        A = M / support[:, None] * 100 if norm else M
        im = ax.imshow(A, cmap='Blues', vmin=0, vmax=100 if norm else M.max())
        ax.set_xticks(range(5), cols)
        ax.set_yticks(range(3), names)
        ax.set_xlabel('Resultado predicho')
        ax.set_ylabel('Clase real')
        ax.set_title('Matriz de confusión ' + ('normalizada por clase real' if norm else 'absoluta'), pad=15, fontweight='bold')
        for i in range(3):
            for j in range(5):
                ax.text(j, i, f'{A[i, j]:.2f} %' if norm else f'{M[i, j]:,}'.replace(',', ' '), ha='center', va='center', color='white' if A[i, j] > im.norm.vmax * 0.55 else '#172536', fontweight='bold')
        fig.colorbar(im, ax=ax, shrink=0.8, label='Porcentaje por fila' if norm else 'Solicitudes')
        finish(fig, n, cap)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(3)
    for j, (k, label) in enumerate([('precision', 'Precisión'), ('recall', 'Recall'), ('f1', 'F1-score')]):
        vals = [100 * m['per_class'][c][k] for c in d['row_labels']]
        bars = ax.bar(x + (j - 1) * 0.24, vals, 0.23, label=label)
        ax.bar_label(bars, fmt='%.2f', fontsize=8, padding=2)
    ax.set_xticks(x, names)
    ax.set_ylim(0, 110)
    ax.set_ylabel('Porcentaje (%)')
    ax.set_title('Desempeño predictivo por clase', fontweight='bold')
    ax.legend(ncol=3, loc='lower center')
    ax.grid(axis='y', alpha=0.2)
    finish(fig, 'FIG03_Metricas_por_clase', cap)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    keys = ['accuracy', 'macro_precision', 'macro_recall', 'macro_f1', 'weighted_f1']
    labels = ['Accuracy', 'Macro-Precision', 'Macro-Recall', 'Macro-F1', 'Weighted-F1']
    vals = np.array([100 * m[k] for k in keys])
    iv = np.array([d['intervals']['metrics'][k]['interval_95'] for k in keys]) * 100
    y = np.arange(len(keys))
    ax.errorbar(vals, y, xerr=np.array([vals - iv[:, 0], iv[:, 1] - vals]), fmt='o', capsize=4)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(99.1, 99.9)
    ax.set_xlabel('Porcentaje (%) · escala ampliada')
    ax.grid(axis='x', alpha=0.25)
    ax.set_title('Métricas globales e IC del 95 %', fontweight='bold')
    finish(fig, 'FIG04_Intervalos_confianza', cap + ' · Bootstrap: 2 000 réplicas por componente')
    fig, ax = plt.subplots(figsize=(8, 4.2))
    vals = [100 * m['far'], 100 * m['omission_strict'], 100 * m['omission_effective']]
    bars = ax.barh(['Falsas alarmas (FAR)', 'Omisión estricta', 'Omisión efectiva'], vals)
    ax.invert_yaxis()
    ax.bar_label(bars, fmt='%.4f %%', padding=4)
    ax.set_xlim(0, max(vals) * 1.32)
    ax.set_xlabel('Tasa (%)')
    ax.set_title('Falsas alarmas y omisiones', fontweight='bold')
    ax.grid(axis='x', alpha=0.2)
    finish(fig, 'FIG05_Falsas_alarmas_omisiones', cap + ' · Denominadores: benignos y solicitudes maliciosas, respectivamente')
    for typ, n in [('roc', 'FIG06_ROC'), ('pr', 'FIG07_Precision_Recall')]:
        fig, ax = plt.subplots(figsize=(7, 5.4))
        for i, k in enumerate(d['row_labels']):
            c = d['curves']['classes'][k]
            a = c[typ]
            xx, yy = (a['fpr'], a['tpr']) if typ == 'roc' else (a['recall'], a['precision'])
            val = c['roc_auc' if typ == 'roc' else 'average_precision']
            ax.plot(xx, yy, label=f"{names[i]} · {('AUC' if typ == 'roc' else 'AP')} = {val:.6f}", lw=1.6)
        if typ == 'roc':
            ax.plot([0, 1], [0, 1], '--', color='gray', lw=0.8, label='Referencia aleatoria')
        ax.set(xlim=(0, 1), ylim=(0, 1.015), xlabel='Tasa de falsos positivos' if typ == 'roc' else 'Recall', ylabel='Tasa de verdaderos positivos' if typ == 'roc' else 'Precisión')
        ax.set_title('Curvas ROC · One-vs-Rest' if typ == 'roc' else 'Curvas Precision-Recall · One-vs-Rest', fontweight='bold')
        ax.grid(alpha=0.2)
        ax.legend(loc='lower right', fontsize=9)
        finish(fig, n, cap + ' · Márgenes de decisión, no probabilidades')
    with (out / 'metricas_IC95.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['Indicador', 'Estimación', 'IC95 inferior', 'IC95 superior', 'Réplicas válidas'])
        w.writerows(([k, a['estimate'], *a['interval_95'], a['valid_replicates']] for k, a in d['intervals']['metrics'].items()))
    (out / 'LEEME.txt').write_text('FI07.07 · Figuras predictivas\nPNG 600 dpi y SVG vectorial.\nFuente: ' + s['run_id'] + '\nSHA-256 del informe: ' + s['evaluation_sha256'] + '\nValidación interna; no generalización externa ni SLA. IC reportados: no recalculados sin réplicas. No se reejecutó el modelo ni se abrió DS05/DS06. Figuras computacionales pendientes de benchmark del modelo final/servicio.\n', encoding='utf-8')

    # Registrar el entorno de renderizado y la identidad de los archivos generados.
    manifest = {
        'run_id': EXPECTED_RUN,
        'source_sha256': {name + '.json': sha(content)
                          for name, content in reports.items()},
        'script_sha256': sha(pathlib.Path(__file__).read_bytes()),
        'environment': {'python': platform.python_version(),
                        'platform': platform.platform(),
                        'numpy': np.__version__,
                        'matplotlib': matplotlib.__version__},
        'dpi': 600,
        'render_only': True,
        'files': {path.name: {'bytes': path.stat().st_size,
                              'sha256': sha(path.read_bytes())}
                  for path in sorted(out.iterdir()) if path.is_file()},
    }
    (out / 'figure_manifest.json').write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'FI07.07 PASS: {out}')
    print('7 figuras PNG, 7 SVG, CSV, LEEME y manifiesto; sin nuevas predicciones.')


if __name__ == '__main__':
    main()
