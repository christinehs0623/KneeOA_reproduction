"""Use Joint's patient-grouped folds with a recorded missing-PNG exclusion."""
import copy
import hashlib
import json
from pathlib import Path
import re
import warnings

from ouludeepknee.splits import build_dataset_index, load_splits


FOLDS_PATH = Path(__file__).resolve().parents[1] / 'cv_folds.json'
EXCLUDED_IDS = {'9491446_R'}
# Approved local exclusion: this knee has no baseline PNG in DeepKnee's source.
LOCAL_EXCLUDED_IDS = {'9772977_R'}


def digest(value):
    """Same canonical protocol hash as Joint-KneeOA-Grading/cv_protocol.py."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def load_protocol():
    protocol = json.loads(FOLDS_PATH.read_text())
    reference = load_splits()
    if (protocol.get('version') != 1 or protocol.get('split_seed') != 42
            or protocol.get('n_folds') != 5):
        raise ValueError('Expected version 1, five folds and fixed split seed 42')
    if protocol['reference_sha256'] != digest(reference):
        raise ValueError('The authoritative split changed; review the shared folds')
    if protocol['test_ids'] != reference['test']:
        raise ValueError('Test IDs/order differ from the authoritative split')
    excluded = set(protocol['excluded_ids'])
    if excluded != EXCLUDED_IDS or excluded & set(protocol['test_ids']):
        raise ValueError('The shared source exclusion policy changed')
    expected = (set(reference['train']) | set(reference['val'])) - excluded
    pool = protocol['pool_ids']
    if len(pool) != len(set(pool)) or set(pool) != expected:
        raise ValueError('Fold pool differs from the authoritative non-test cohort')
    rows = protocol['ordered_eligible']
    ids = [knee for knee, _ in rows]
    if len(ids) != len(set(ids)) or set(ids) != expected | set(protocol['test_ids']):
        raise ValueError('Invalid eligible ID/label manifest')
    if any(grade not in range(5) for _, grade in rows):
        raise ValueError('Invalid KL labels')
    if [k for k in ids if k in expected] != pool:
        raise ValueError('Fold pool order differs from the shared source order')
    test_patients = {k.rsplit('_', 1)[0] for k in protocol['test_ids']}
    seen_val = []
    if len(protocol['folds']) != 5:
        raise ValueError('Exactly five folds are required')
    for number, fold in enumerate(protocol['folds']):
        train, val = fold['train'], fold['val']
        if fold['fold'] != number or not train or not val:
            raise ValueError('Invalid fold index or empty fold')
        if len(train) != len(set(train)) or len(val) != len(set(val)):
            raise ValueError('Duplicate IDs inside a fold')
        if set(train) & set(val) or set(train) | set(val) != expected:
            raise ValueError('Fold is not a complete train/validation partition')
        tp = {k.rsplit('_', 1)[0] for k in train}
        vp = {k.rsplit('_', 1)[0] for k in val}
        if tp & vp or (tp | vp) & test_patients:
            raise ValueError('Patient leakage between train, validation or test')
        seen_val.extend(val)
    if len(seen_val) != len(expected) or set(seen_val) != expected:
        raise ValueError('Every non-test knee must be validated exactly once')
    return protocol


def load_training_protocol():
    """Project Joint's folds onto the cohort with the approved local exclusion."""
    source = load_protocol()
    protocol = copy.deepcopy(source)
    excluded = LOCAL_EXCLUDED_IDS & set(source['pool_ids'])
    if LOCAL_EXCLUDED_IDS & set(source['test_ids']):
        raise ValueError('Local exclusions must never remove a shared test knee')
    protocol['source_protocol_sha256'] = digest(source)
    protocol['local_excluded_ids'] = sorted(excluded)
    protocol['label_source'] = 'Joint-KneeOA-Grading/cv_folds.json'
    protocol['pool_ids'] = [k for k in source['pool_ids'] if k not in excluded]
    protocol['ordered_eligible'] = [row for row in source['ordered_eligible'] if row[0] not in excluded]
    for fold in protocol['folds']:
        for partition in ('train', 'val'):
            fold[partition] = [k for k in fold[partition] if k not in excluded]
    return protocol


def make_training_split(data_root, protocol=None):
    """Use Joint's KL labels, ignoring disagreements with PNG folder labels."""
    protocol = load_training_protocol() if protocol is None else protocol
    index = build_dataset_index(data_root)
    labels = dict(protocol['ordered_eligible'])
    missing = labels.keys() - index.keys()
    mismatched = [k for k, grade in labels.items() if k in index and index[k][1] != grade]
    if missing:
        raise FileNotFoundError(
            f'{len(missing)} required cohort knees missing: {sorted(missing)[:10]}')
    if mismatched:
        warnings.warn(
            f'{len(mismatched)} PNG folder KL labels differ from Joint-KneeOA-Grading; '
            'keeping these knees and using Joint manifest labels', UserWarning, stacklevel=2)
    return ([(index[k][0], labels[k]) for k in protocol['pool_ids']],
            [(index[k][0], labels[k]) for k in protocol['test_ids']])


def make_fold_split(pool_items, seed=42, fold=0, n_folds=5, protocol=None):
    """Preserve Joint fold assignments/order after approved local exclusions."""
    protocol = load_training_protocol() if protocol is None else protocol
    if n_folds != protocol['n_folds'] or fold not in range(protocol['n_folds']):
        raise ValueError('The shared comparison requires five folds (indices 0-4)')
    index = {}
    labels = dict(protocol['ordered_eligible'])
    pool_ids = set(protocol['pool_ids'])
    for path, grade in pool_items:
        match = re.fullmatch(r'(\d+)_00_([LR])', Path(path).stem)
        if match is None:
            raise ValueError(f'Invalid baseline knee image filename: {path}')
        knee = f'{match[1]}_{match[2]}'
        if knee in index:
            raise ValueError(f'Duplicate pool knee: {knee}')
        if knee not in pool_ids or labels[knee] != grade:
            raise ValueError(f'Unexpected pool knee or KL label: {knee}')
        index[knee] = (path, grade)
    if set(index) != pool_ids:
        raise ValueError('Training pool differs from the complete shared fold pool')
    selected = protocol['folds'][fold]
    return ([index[k] for k in selected['train']],
            [index[k] for k in selected['val']])
