"""Shared, frozen patient-grouped folds for the Joint/HCGN comparison."""
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SPLITS_PATH = ROOT / 'splits.json'
FOLDS_PATH = ROOT / 'cv_folds.json'
EXCLUDED_IDS = ('9491446_R',)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def validate_protocol(protocol, reference):
    if protocol.get('version') != 1 or protocol.get('split_seed') != 42 or protocol.get('n_folds') != 5:
        raise ValueError('Expected version 1, five folds and fixed split seed 42')
    if protocol['reference_sha256'] != digest(reference):
        raise ValueError('The authoritative split changed; regenerate and review the shared folds')
    if protocol['test_ids'] != reference['test']:
        raise ValueError('The fixed test IDs/order differ from the authoritative split')
    excluded = set(protocol['excluded_ids'])
    if excluded != set(EXCLUDED_IDS) or excluded & set(protocol['test_ids']):
        raise ValueError('The source exclusion policy changed or removes a test knee')
    pool = protocol['pool_ids']
    expected = (set(reference['train']) | set(reference['val'])) - excluded
    if len(pool) != len(set(pool)) or set(pool) != expected:
        raise ValueError('Fold pool differs from the authoritative non-test cohort')
    rows = protocol['ordered_eligible']
    ids = [row[0] for row in rows]
    if len(ids) != len(set(ids)) or set(ids) != expected | set(protocol['test_ids']):
        raise ValueError('Invalid eligible ID/label manifest')
    if any(grade not in range(5) for _, grade in rows):
        raise ValueError('Invalid KL labels')
    if [k for k in ids if k in expected] != pool:
        raise ValueError('Fold pool order differs from reference HDF5 order')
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


def load_protocol(path=None):
    path = FOLDS_PATH if path is None else Path(path)
    return validate_protocol(json.loads(path.read_text()), json.loads(SPLITS_PATH.read_text()))


def validate_reference_rows(protocol, groups, grades):
    rows = [[str(k), int(g)] for k, g in zip(groups, grades) if k not in EXCLUDED_IDS]
    if rows != protocol['ordered_eligible']:
        raise ValueError('HDF5 eligibility, KL labels or source order changed; shared folds are stale')


def generate_protocol(h5_path, reference_path=None):
    """Use prepare_data's exact HDF5 ordering/filter and Joint's fold algorithm."""
    import h5py
    import numpy as np
    import sklearn
    from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

    reference_path = SPLITS_PATH if reference_path is None else Path(reference_path)
    reference = json.loads(reference_path.read_text())
    rows = []
    with h5py.File(h5_path, 'r') as handle:
        for value in handle['patient_ids_order'][:]:
            patient = value.decode() if isinstance(value, bytes) else str(value)
            for side in ('_L', '_R'):
                knee = patient + side
                if (knee in handle and knee not in EXCLUDED_IDS
                        and handle[knee]['kl_grade'][0] != -999
                        and handle[knee]['patches'].shape[0] > 0):
                    rows.append([knee, int(handle[knee]['kl_grade'][0])])
    wanted = (set(reference['train']) | set(reference['val'])) - set(EXCLUDED_IDS)
    pool = [k for k, _ in rows if k in wanted]
    labels = dict(rows)
    grades = np.array([labels[k] for k in pool])
    patients = np.array([k.rsplit('_', 1)[0] for k in pool])
    if len(wanted) != len(pool):
        raise ValueError('Some authoritative non-test knees have no eligible HDF5 input')
    if np.unique(grades, return_counts=True)[1].min() >= 5:
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    else:
        splitter = GroupKFold(n_splits=5)
    folds = [dict(fold=i, train=[pool[j] for j in train], val=[pool[j] for j in val])
             for i, (train, val) in enumerate(splitter.split(np.array(pool), grades, groups=patients))]
    protocol = dict(version=1, n_folds=5, split_seed=42,
                    algorithm=type(splitter).__name__, sklearn_version=sklearn.__version__,
                    reference=str(reference_path.resolve()), reference_sha256=digest(reference),
                    source_h5=str(Path(h5_path).resolve()), excluded_ids=list(EXCLUDED_IDS),
                    ordered_eligible=rows, pool_ids=pool, test_ids=reference['test'], folds=folds)
    return validate_protocol(protocol, reference)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--h5', required=True)
    parser.add_argument('--output', default=str(FOLDS_PATH))
    args = parser.parse_args()
    destination = Path(args.output)
    if destination.exists():
        parser.error('Choose a fresh output; existing shared folds are never overwritten implicitly')
    protocol = generate_protocol(args.h5)
    destination.write_text(json.dumps(protocol, indent=2) + '\n')
    print(destination, digest(protocol))
