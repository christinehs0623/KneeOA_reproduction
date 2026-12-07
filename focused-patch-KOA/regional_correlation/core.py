"""Strict identity, normalization, provenance and labels. No inference at import."""
import csv
import hashlib
import json
from pathlib import Path

REGIONS = ('OSFL', 'OSFM', 'OSTL', 'OSTM', 'JSN_L', 'JSN_M')
MODELS = ('kl_only', 'kl_oarsi', 'tiulpin')
SUPPORTED_MODELS = (*MODELS, 'densenet')
COLUMNS = dict(zip(REGIONS, ('V00XROSFL', 'V00XROSFM', 'V00XROSTL', 'V00XROSTM', 'V00XRJSL', 'V00XRJSM')))
AUTHORITATIVE_SPLITS_PATH = Path(__file__).resolve().parent.parent / 'splits.json'


def authoritative_splits(path=None):
    """The repository split file links to Joint-KneeOA-Grading/splits.json."""
    source = AUTHORITATIVE_SPLITS_PATH if path is None else Path(path)
    data = json.loads(source.read_text())
    if not isinstance(data, dict) or set(data) != {'train', 'val', 'test'}:
        raise ValueError(f'{source}: expected authoritative train/val/test lists')
    result = {}
    for name, ids in data.items():
        if not isinstance(ids, list) or not ids:
            raise ValueError(f'{source}: {name} must be a nonempty ID list')
        result[name] = unique_ids(ids)
    patients = {name: {knee_identity(k)[0] for k in ids} for name, ids in result.items()}
    for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
        if patients[a] & patients[b]:
            raise ValueError(f'{source}: patient overlap between {a} and {b}')
    return result


def authoritative_test_ids():
    return authoritative_splits()['test']


def authoritative_partitions(available_ids):
    """Use explicit reference IDs for legacy inference; never shrink the test set."""
    reference = authoritative_splits()
    available = set(map(str, available_ids))
    missing = set(reference['test']) - available
    if missing:
        raise ValueError(f'{len(missing)} authoritative test knees unavailable: {sorted(missing)[:10]}')
    return {name: [k for k in ids if k in available and (name == 'test' or k != '9491446_R')]
            for name, ids in reference.items()}


def knee_identity(value):
    patient, sep, side = value.rpartition('_')
    if not patient or not sep or side not in ('L', 'R'):
        raise ValueError(f'Expected explicit patient_L/R knee ID: {value!r}')
    return patient, side


def unique_ids(values):
    values = list(values)
    for value in values:
        knee_identity(value)
    if len(set(values)) != len(values):
        raise ValueError('Duplicate knee IDs')
    return values


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def fingerprint(path, full=False):
    """Large data: size + first/last MiB, explicitly not a full content hash."""
    p = Path(path)
    if full or p.stat().st_size < 2 * 1024 * 1024:
        return {'path': str(p.resolve()), 'sha256': digest(p)}
    h = hashlib.sha256()
    with p.open('rb') as f:
        h.update(f.read(1024 * 1024))
        f.seek(-1024 * 1024, 2)
        h.update(f.read())
    return {'path': str(p.resolve()), 'size': p.stat().st_size,
            'edge_sha256': h.hexdigest(), 'policy': 'size + first/last 1 MiB'}


def normalization(path, channels):
    import numpy as np
    a = np.load(path, allow_pickle=False)
    if a.shape == (2,):
        a = a.reshape(2, 1)
    if a.shape != (2, channels):
        raise ValueError(f'Normalization {a.shape} incompatible with {channels} channels')
    if not np.isfinite(a).all() or (a[1] <= 0).any():
        raise ValueError('Normalization requires finite mean and positive finite std')
    return a[0].tolist(), a[1].tolist()


def load_splits(spec):
    """Accept an immutable shared list of test IDs or a full split dictionary."""
    path = spec.get('split_manifest')
    if not path:
        return spec.get('splits', {})
    if spec.get('splits'):
        raise ValueError('Use either split_manifest or inline splits, not both')
    if digest(path) != spec['split_manifest_sha256']:
        raise ValueError('Split manifest hash mismatch')
    data = json.loads(Path(path).read_text())
    if isinstance(data, list):
        return {'test': unique_ids(data)}
    if not isinstance(data, dict):
        raise ValueError('Split manifest must contain a test-ID list or split dictionary')
    if 'val' in data:
        if 'validation' in data:
            raise ValueError('Split manifest contains both val and validation')
        data['validation'] = data.pop('val')
    if set(data) - {'train', 'validation', 'test'}:
        raise ValueError('Unexpected split names in manifest')
    return {name: unique_ids(ids) for name, ids in data.items()}


def provenance(evaluation_ids, models, confirmatory=False):
    evaluation_ids = unique_ids(evaluation_ids)
    eligible = set(evaluation_ids)
    report = {}
    for model, spec in models.items():
        if model not in SUPPORTED_MODELS:
            raise ValueError(f'Unknown model: {model}')
        splits = load_splits(spec)
        evidence = spec.get('split_evidence')
        association_verified = not isinstance(evidence, dict) or evidence.get('checkpoint_association_verified', True)
        known = bool(evidence and association_verified and all(k in splits for k in ('train', 'validation', 'test')))
        sets = {k: set(unique_ids(v)) for k, v in splits.items()}
        patients = {k: {knee_identity(x)[0] for x in v} for k, v in sets.items()}
        overlaps = {}
        for a, b in (('train', 'validation'), ('train', 'test'), ('validation', 'test')):
            overlaps[a + '/' + b] = sorted(patients.get(a, set()) & patients.get(b, set()))
        exposed = patients.get('train', set()) | patients.get('validation', set())
        contaminated = {x for x in evaluation_ids if knee_identity(x)[0] in exposed}
        held_out = sets.get('test', set()) - contaminated
        eligible &= held_out if known else set()
        report[model] = {
            'status': 'documented' if known else 'unresolved', 'evidence': evidence,
            'splits': {k: {'knees': len(v), 'patients': len(patients[k])} for k, v in sets.items()},
            'patient_overlaps': overlaps, 'contaminated_evaluation_ids': sorted(contaminated),
            'evaluation_not_in_test': sorted(set(evaluation_ids) - sets.get('test', set()))}
        if confirmatory and (not known or contaminated or any(overlaps.values())):
            raise ValueError(f'{model}: confirmatory provenance failed; recover historical split evidence')
    if confirmatory and not eligible:
        raise ValueError('No common verified held-out knees')
    return sorted(eligible), report


def grade(cell):
    import math
    if cell is None or str(cell).strip() == '':
        return None, 'missing_label'
    try:
        n = float(cell)
    except (TypeError, ValueError):
        return None, 'invalid_label'
    if not math.isfinite(n) or n not in (0, 1, 2, 3):
        return None, 'invalid_label'
    return int(n), 'excluded_zero_by_policy' if n == 0 else 'eligible'


class GroundTruth:
    def __init__(self, path, project):
        self.rows = {}
        with open(path, newline='') as f:
            reader = csv.DictReader(f, delimiter='|')
            required = {'ID', 'SIDE', 'READPRJ', *COLUMNS.values()}
            if not required.issubset(reader.fieldnames or []):
                raise ValueError(f'OARSI headers missing: {required - set(reader.fieldnames or [])}')
            for row in reader:
                row = {k: v.strip() for k, v in row.items()}
                if row['READPRJ'] != str(project):
                    continue
                if row['SIDE'] not in ('1', '2'):
                    raise ValueError('SIDE must be 1=R or 2=L')
                key = row['ID'] + '_' + {'1': 'R', '2': 'L'}[row['SIDE']]
                if key in self.rows:
                    raise ValueError(f'Ambiguous reading for {key}, project {project}')
                self.rows[key] = {r: grade(row[c]) for r, c in COLUMNS.items()}

    def get(self, knee_id, region):
        return self.rows.get(knee_id, {}).get(region, (None, 'missing_label'))
