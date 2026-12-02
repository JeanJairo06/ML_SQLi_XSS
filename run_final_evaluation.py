"""FI07.06.04: corrida unica de validacion interna. NO ejecutar durante FI07.06.02/03."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
from importlib.metadata import version
import platform
import sys
from threadpoolctl import threadpool_limits, threadpool_info
from run_pilot import ROOT, DATASET_ROOT, GROUPS_PATH, DATASET_HASHES, FIELD_LIMITS, MAX_REQUEST_BYTES, git, file_hash, write_json
from run_final_training import DATASET_MANIFEST_SHA256, DS04_PATH
from src.artifacts import load_bundle
from src.dataset import load_dataset
from src.stability import load_source_metadata
from src.final_evaluation import load_validation_groups, validate_partition, evaluate_frozen, BATCH_SIZE
from src.statistics import BOOTSTRAP_REPS, BOOTSTRAP_SEED, CONFIDENCE

DS05_PATH = DATASET_ROOT / 'Particiones' / 'validacion.jsonl'
DS05_HASH = 'cee790478561f9453bd47502a77083f7ef92bab126ee859b9641aec60094feb5'
MODEL_HASH = '9cd217efc969c059f326d03634ab52432f7fe7ce81aff419115e018983ff243f'
MANIFEST_HASH = 'cb5cec214286628ea0323acba2f8cda0d34c93a77a52f968af12120e1b0afa20'
BUNDLE_DIR = ROOT / 'models' / 'FI07_FINAL_20261201T234127_960468Z'
BASE_REVISION = '5eda4364d7c18ee112ac23b7cdb5f19b7982e105'
EXPECTED_ENV = {'numpy': '2.5.5', 'scipy': '1.18.1', 'scikit-learn': '1.9.1',
                'joblib': '1.6.0', 'threadpoolctl': '3.8.0'}


def verify_files(paths):
    for path, expected in paths:
        if file_hash(path) != expected:
            raise ValueError('Frozen input SHA-256 mismatch')


def check_repository(revision):
    if git('status', '--porcelain') or git('rev-parse', 'HEAD') != revision:
        raise RuntimeError('Git revision or working tree changed')
    git('merge-base', '--is-ancestor', BASE_REVISION, revision)


def claim_once(lock_path: Path, run_id: str):
    # Creacion exclusiva, no se retira si falla o se interrumpe la corrida.
    write_json(lock_path, {'run_id': run_id, 'phase': 'FI07.06.04',
                           'manifest_sha256': MANIFEST_HASH, 'dataset_sha256': DS05_HASH})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-manifest', type=Path, required=True)
    parser.add_argument('--execute-fi07-06-04', action='store_true')
    parser.add_argument('--acknowledge-protocol-and-documentary-closure', action='store_true')
    args = parser.parse_args(argv)
    if not (args.execute_fi07_06_04 and args.acknowledge_protocol_and_documentary_closure):
        parser.error('Explicit authorization and prior protocol/documentary closure are required')
    lock_path = ROOT / 'reports' / 'FI07_DS05_ONCE.json'
    if lock_path.exists():
        raise RuntimeError('An evaluation attempt already exists; review the record')
    revision = git('rev-parse', 'HEAD')
    check_repository(revision)
    deps = {k: version(k) for k in EXPECTED_ENV}
    if platform.python_version() != '3.13.15' or deps != EXPECTED_ENV:
        raise RuntimeError('Unexpected environment')
    # Solo estos archivos, no buscar ni abrir prueba.jsonl.
    paths = [(args.dataset_manifest, DATASET_MANIFEST_SHA256),
             (DS04_PATH, DATASET_HASHES['DS04']), (GROUPS_PATH, DATASET_HASHES['P4']),
             (BUNDLE_DIR / 'manifest.json', MANIFEST_HASH), (BUNDLE_DIR / 'model.joblib', MODEL_HASH)]
    verify_files(paths)
    groups = load_validation_groups(GROUPS_PATH, expected_sha256=DATASET_HASHES['P4'])
    # La huella confiable esta fijada en el codigo. Solo ejecutar el bundle propio.
    with threadpool_limits(limits=1):
        bundle = load_bundle(BUNDLE_DIR, expected_manifest_sha256=MANIFEST_HASH)
    run_id = datetime.now(timezone.utc).strftime('FI07_VALIDATION_%Y%m%dT%H%M%S_%fZ')
    reports = ROOT / 'reports'
    reports.mkdir(exist_ok=True)
    lock_path = reports / 'FI07_DS05_ONCE.json'
    # No leer ni hashear DS05 antes de reservar la unica ejecucion.
    claim_once(lock_path, run_id)
    directory = reports / run_id
    directory.mkdir(exist_ok=False)
    try:
        paths.append((DS05_PATH, DS05_HASH))
        verify_files(paths)
        write_json(directory / 'provenance.json', {
            'run_id': run_id, 'phase': 'FI07.06.04', 'protocol': 'PEI-v1.0',
            'evaluation_type': 'internal_validation_only', 'git_revision': revision,
            'dataset_hashes': {'manifest': DATASET_MANIFEST_SHA256, 'P4': DATASET_HASHES['P4'],
                               'DS04': DATASET_HASHES['DS04'], 'DS05': DS05_HASH},
            'manifest_sha256': MANIFEST_HASH, 'model_sha256': MODEL_HASH,
            'environment': {'python': platform.python_version(), 'system': platform.system(), 'dependencies': deps},
            'batch_size': BATCH_SIZE, 'threads_requested': 1,
            'bootstrap': {'repetitions': BOOTSTRAP_REPS, 'seed': BOOTSTRAP_SEED, 'confidence': CONFIDENCE},
            'fit_count': 0, 'score_kind': 'margin', 'DS06_access': False,
        })
        records = load_dataset(DS05_PATH, expected_sha256=DS05_HASH, expected_rows=27207,
                               field_limits=FIELD_LIMITS, max_request_bytes=MAX_REQUEST_BYTES)
        validate_partition(records, groups)
        sources = load_source_metadata(DS05_PATH, expected_sha256=DS05_HASH,
                                       expected_ids=groups.keys())
        with threadpool_limits(limits=1):
            pools = threadpool_info()
            if any(pool.get('num_threads') != 1 for pool in pools):
                raise ValueError('Unexpected thread pool size')
            result = evaluate_frozen(bundle, records, groups, sources)
        result['threadpools'] = [{k: pool.get(k) for k in ('user_api','internal_api','num_threads','version')} for pool in pools]
        verify_files(paths)
        check_repository(revision)
        write_json(directory / 'evaluation.json', result)
        write_json(directory / 'summary.json', {'run_id': run_id, 'status': result['status'],
            'evaluated_rows': result['metrics']['total'], 'fit_count': 0,
            'manifest_sha256': MANIFEST_HASH, 'model_sha256': MODEL_HASH,
            'evaluation_sha256': file_hash(directory / 'evaluation.json'),
            'provenance_sha256': file_hash(directory / 'provenance.json'),
            'macro_f1': result['metrics']['macro_f1'], 'accuracy': result['metrics']['accuracy'],
            'coverage': result['metrics']['coverage'], 'errors': result['metrics']['errors']})
    except Exception as exc:
        write_json(directory / 'failure.json', {'run_id': run_id, 'status': 'FAIL',
                    'error_type': type(exc).__name__, 'retry_authorized': False})
        raise RuntimeError('Validation failed; attempt retained; review before any new action') from None
    print(f"FI07.06.04 {result['status']}: {run_id}")
    print(f"Report SHA-256: {file_hash(directory / 'evaluation.json')}")
    print('Internal validation only; no refit, no DS06, no SLA.')
    return 0 if result['status'] == 'PASS' else 1


if __name__ == '__main__':
    sys.exit(main())
