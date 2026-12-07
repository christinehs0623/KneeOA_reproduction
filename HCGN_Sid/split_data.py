"""Explicit OAI membership; physical image folders never define the test cohort."""
import json
from pathlib import Path
import re


SPLITS_PATH = Path(__file__).resolve().parent / 'splits.json'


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


def knee_id(value):
    match = re.fullmatch(r'(\d+)_?([LR])', Path(value).stem)
    if match is None:
        raise ValueError(f'Invalid knee ID: {value}')
    return f'{match[1]}_{match[2]}'



def image_subset(dataset_paths, included_ids, transform, split_name):
    """Select exact IDs across all original folders, preserving requested order."""
    ids = list(included_ids)
    if len(ids) != len(set(ids)):
        raise ValueError(f'{split_name}: duplicate requested IDs')
    test = set(load_test_ids())
    test_patients = {k.rsplit('_', 1)[0] for k in test}
    if split_name == 'test':
        if set(ids) != test:
            raise ValueError('OAI test evaluation must use the entire shared test set')
    elif any(k.rsplit('_', 1)[0] in test_patients for k in ids):
        raise ValueError(f'{split_name}: shared test patient selected for training/validation')
    found = {}
    seen_paths = set()
    wanted = set(ids)
    for root in dataset_paths:
        for label in range(5):
            directory = Path(root) / str(label)
            for path in sorted(directory.glob('*.png')):
                knee = knee_id(path.name)
                if knee not in wanted:
                    continue
                resolved = str(path.resolve())
                if resolved in seen_paths:
                    continue
                if knee in found:
                    raise ValueError(f'{split_name}: multiple source images for {knee}')
                seen_paths.add(resolved)
                found[knee] = (resolved, label)
    missing = set(ids) - found.keys()
    if missing:
        raise FileNotFoundError(f'{split_name}: {len(missing)} missing knees, e.g. {sorted(missing)[:10]}')

    return ExplicitKneeDataset([found[k] for k in ids], transform)


class ExplicitKneeDataset:
    """Map-style PyTorch dataset, importable by worker processes."""
    def __init__(self, samples, transform):
        self.samples = samples
        self.imgs = self.samples
        self.targets = [label for _, label in self.samples]
        self.classes = [str(i) for i in range(5)]
        self.class_to_idx = {str(i): i for i in range(5)}
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        from torchvision.datasets.folder import default_loader
        path, target = self.samples[index]
        image = default_loader(path)
        return (self.transform(image) if self.transform is not None else image), target
