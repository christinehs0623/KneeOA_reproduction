"""Load Joint's frozen patient assignments without regenerating any splits."""
import hashlib
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd


JOINT_ROOT = Path(__file__).resolve().parents[3] / 'Joint-KneeOA-Grading'
DEFAULT_PROTOCOL = JOINT_ROOT / 'cv_folds.json'
DEFAULT_REFERENCE = JOINT_ROOT / 'splits.json'
TARGETS = ['XRKL', 'XROSTL', 'XROSFL', 'XRJSL', 'XROSTM', 'XROSFM', 'XRJSM']
MISSING_LABEL = -999
LOCAL_EXCLUDED_IDS = frozenset({'9772977_R'})


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def load_protocol(protocol_path=DEFAULT_PROTOCOL, reference_path=DEFAULT_REFERENCE):
    protocol = json.loads(Path(protocol_path).read_text())
    reference = json.loads(Path(reference_path).read_text())
    if (protocol.get('version'), protocol.get('n_folds'), protocol.get('split_seed')) != (1, 5, 42):
        raise ValueError('Expected Joint protocol version 1, five folds and split seed 42')
    if protocol['reference_sha256'] != digest(reference):
        raise ValueError('Joint reference split changed; the shared folds are stale')
    if protocol['test_ids'] != reference['test']:
        raise ValueError('Fixed test IDs/order differ from Joint splits.json')
    excluded = set(protocol['excluded_ids'])
    if excluded != {'9491446_R'} or excluded & set(protocol['test_ids']):
        raise ValueError('Unexpected Joint exclusion policy')
    pool = protocol['pool_ids']
    expected = (set(reference['train']) | set(reference['val'])) - excluded
    if len(pool) != len(set(pool)) or set(pool) != expected:
        raise ValueError('Shared fold pool differs from Joint non-test cohort')
    rows = protocol['ordered_eligible']
    ids = [row[0] for row in rows]
    test = protocol['test_ids']
    if (len(ids) != len(set(ids)) or len(test) != len(set(test))
            or set(ids) != expected | set(test) or expected & set(test)
            or [k for k in ids if k in expected] != pool
            or any(grade not in range(5) for _, grade in rows)):
        raise ValueError('Invalid Joint eligible ID/label manifest')
    test_patients = {k.rsplit('_', 1)[0] for k in test}
    seen_val = []
    if len(protocol['folds']) != 5:
        raise ValueError('Exactly five shared folds are required')
    for number, fold in enumerate(protocol['folds']):
        train, val = fold['train'], fold['val']
        if (fold['fold'] != number or not train or not val
                or len(train) != len(set(train)) or len(val) != len(set(val))
                or set(train) & set(val) or set(train) | set(val) != expected):
            raise ValueError('Invalid shared train/validation partition')
        tp = {k.rsplit('_', 1)[0] for k in train}
        vp = {k.rsplit('_', 1)[0] for k in val}
        if tp & vp or (tp | vp) & test_patients:
            raise ValueError('Patient leakage between train, validation or fixed test set')
        seen_val.extend(val)
    if len(seen_val) != len(expected) or set(seen_val) != expected:
        raise ValueError('Every non-test knee must be validated exactly once')
    return protocol, reference


def build_oai_metadata(label_path, image_root):
    """Keep partial labels and use Joint's READPRJ priority (15, then 37, 42)."""
    labels = pd.read_csv(label_path, sep='|')
    labels = labels[labels.READPRJ.isin([15, 37, 42])].copy()
    labels['_priority'] = labels.READPRJ.map({15: 0, 37: 1, 42: 2})
    labels = labels.sort_values('_priority', kind='stable').drop_duplicates(['ID', 'SIDE'])
    labels = labels[['ID', 'SIDE'] + ['V00' + col for col in TARGETS]]
    labels = labels.rename(columns={'V00' + col: col for col in TARGETS})
    labels[TARGETS] = labels[TARGETS].fillna(MISSING_LABEL)
    labels['knee_id'] = labels.ID.astype(str) + '_' + labels.SIDE.map({1: 'R', 2: 'L'})
    labels['VISIT'] = '00'

    images = []
    for path in sorted(Path(image_root).rglob('*.png')):
        parts = path.stem.split('_')
        if len(parts) == 3 and parts[1] == '00' and parts[2] in ('L', 'R'):
            images.append({'knee_id': parts[0] + '_' + parts[2], 'fname': str(path.resolve()),
                           'filename': path.stem, 'DS': 'OAI'})
    files = pd.DataFrame(images, columns=['knee_id', 'fname', 'filename', 'DS'])
    return labels.merge(files, on='knee_id', validate='one_to_one')


def effective_protocol(protocol):
    """Apply the approved image exception without reassigning any other knee."""
    if LOCAL_EXCLUDED_IDS & set(protocol['test_ids']):
        raise ValueError('The local image exception must not change the fixed test set')
    effective = deepcopy(protocol)
    excluded = LOCAL_EXCLUDED_IDS & set(protocol['pool_ids'])
    effective['source_protocol_sha256'] = digest(protocol)
    effective['local_excluded_ids'] = sorted(excluded)
    effective['excluded_ids'] = sorted(set(protocol['excluded_ids']) | excluded)
    effective['pool_ids'] = [k for k in protocol['pool_ids'] if k not in excluded]
    effective['ordered_eligible'] = [row for row in protocol['ordered_eligible'] if row[0] not in excluded]
    for fold in effective['folds']:
        for partition in ('train', 'val'):
            fold[partition] = [k for k in fold[partition] if k not in excluded]
    return effective


def apply_protocol(meta, protocol):
    """Require cohort coverage except for the explicitly approved image exclusion."""
    protocol = effective_protocol(protocol)
    if meta.knee_id.duplicated().any():
        raise ValueError('Duplicate knee IDs in OAI metadata')
    ordered_ids = protocol['pool_ids'] + protocol['test_ids']
    missing = set(ordered_ids) - set(meta.knee_id)
    if missing:
        test_missing = missing & set(protocol['test_ids'])
        raise ValueError(
            f'Joint cohort is incomplete: {len(missing)} knees lack images or label rows '
            f'({len(test_missing)} in fixed test set). Missing: {", ".join(sorted(missing)[:20])}. '
            'Restore these inputs; shared folds and fixed test IDs will not be changed.')
    by_id = meta.set_index('knee_id', drop=False)
    selected = by_id.loc[ordered_ids]
    expected_kl = dict(protocol['ordered_eligible'])
    if any(row.XRKL != expected_kl[row.knee_id] for row in selected.itertuples()):
        raise ValueError('OAI KL labels differ from Joint protocol')
    for col in TARGETS:
        values = selected[col]
        max_grade = 4 if col == 'XRKL' else 3
        valid = values.eq(MISSING_LABEL) | (values.between(0, max_grade) & values.eq(values.round()))
        if not valid.all():
            raise ValueError(f'Invalid OAI target values for {col}')
    trainval = by_id.loc[protocol['pool_ids']].reset_index(drop=True)
    test = by_id.loc[protocol['test_ids']].reset_index(drop=True)
    lookup = {k: i for i, k in enumerate(protocol['pool_ids'])}
    folds = [(np.array([lookup[k] for k in f['train']]),
              np.array([lookup[k] for k in f['val']])) for f in protocol['folds']]
    return trainval, test, folds


def load_test_metadata(path, protocol_path=None, protocol_sha256=None):
    metadata = pd.read_pickle(path)
    if 'fname' not in metadata:
        raise ValueError("Test metadata must contain image paths in 'fname'")
    if protocol_path is not None:
        protocol = json.loads(Path(protocol_path).read_text())
        if protocol_sha256 is not None and digest(protocol) != protocol_sha256:
            raise ValueError('Saved split protocol differs from the training session')
        ids = metadata.ID.astype(str) + '_' + metadata.SIDE.map({1: 'R', 2: 'L'})
        if ids.tolist() != protocol['test_ids']:
            raise ValueError('Test metadata differs from the fixed Joint test IDs/order')
    return metadata
