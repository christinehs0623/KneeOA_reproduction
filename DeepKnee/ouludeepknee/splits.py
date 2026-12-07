"""One fixed OAI test cohort for training and evaluation, independent of cwd."""
import json
from pathlib import Path
import re


SPLITS_PATH = Path(__file__).resolve().parents[1] / 'splits.json'


def _read_manifest(path):
    splits = json.loads(Path(path).read_text())
    if not isinstance(splits, dict) or set(splits) != {'train', 'val', 'test'}:
        raise ValueError(f'{path}: expected train, val, test lists')
    patients = {}
    for name, ids in splits.items():
        if (not isinstance(ids, list) or not ids
                or any(not isinstance(k, str) or not re.fullmatch(r'\d+_[LR]', k) for k in ids)
                or len(ids) != len(set(ids))):
            raise ValueError(f'{path}: invalid or duplicate IDs in {name}')
        patients[name] = {k.rsplit('_', 1)[0] for k in ids}
    for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
        if patients[a] & patients[b]:
            raise ValueError(f'{path}: patient overlap between {a} and {b}')
    return splits


def load_splits(filename=None):
    """Read the authoritative linked manifest; reject a different supplied split."""
    splits = _read_manifest(SPLITS_PATH)
    if filename is not None and Path(filename).resolve() != SPLITS_PATH.resolve():
        candidate = _read_manifest(filename)
        if any(set(candidate[name]) != set(splits[name]) for name in splits):
            raise ValueError(f'{filename}: membership differs from the authoritative {SPLITS_PATH}')
    return splits


def load_test_ids():
    return load_splits()['test']


def build_dataset_index(data_root):
    """Index baseline PNGs; duplicate knee IDs must never select an arbitrary file."""
    index = {}
    for label in range(5):
        directory = Path(data_root) / str(label)
        if not directory.is_dir():
            raise FileNotFoundError(f'Missing KL class directory: {directory}')
        for path in sorted(directory.glob('*.png')):
            match = re.fullmatch(r'(\d+)_00_([LR])', path.stem)
            if match is None:
                continue
            knee = f'{match[1]}_{match[2]}'
            if knee in index:
                raise ValueError(f'Duplicate source image for {knee}: {index[knee][0]}, {path}')
            index[knee] = (str(path.resolve()), label)
    return index


def make_test_split(data_root, seed=42, test_frac=0.2):
    """Use the shared IDs only; legacy seed/test_frac cannot change membership.

    Missing test images are fatal. All knees belonging to a test patient are
    excluded from the training/validation pool, including an unlisted other knee.
    """
    splits = load_splits()
    ids = splits['test']
    pool_ids = set(splits['train']) | set(splits['val'])
    index = build_dataset_index(data_root)
    missing = set(ids) - index.keys()
    if missing:
        raise FileNotFoundError(f'{len(missing)} shared test knees missing: {sorted(missing)[:10]}')
    patients = {k.rsplit('_', 1)[0] for k in ids}
    pool = [item for knee, item in index.items() if knee in pool_ids and knee.rsplit('_', 1)[0] not in patients]
    return pool, [index[knee] for knee in ids]
