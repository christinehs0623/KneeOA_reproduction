"""Load image subsets using the explicit knee IDs in splits.json."""

import json
from pathlib import Path
import re



def knee_id(value):
    """Match both 9001695L.png and 9001695_L.png as 9001695_L."""
    stem = Path(value).stem
    match = re.fullmatch(r"(\d+)_?([LR])", stem)
    return f"{match[1]}_{match[2]}" if match else stem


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


def load_split_ids(filename=None):
    return {name: set(ids) for name, ids in load_splits(filename).items()}


def image_subset(dataset_paths, included_ids, transform, split_name):
    """Find exact IDs across source folders, regardless of their original split."""
    from torch.utils.data import ConcatDataset, Subset
    from torchvision.datasets import ImageFolder

    included_ids = set(included_ids)
    test_ids = set(load_test_ids())
    if split_name == 'test':
        if included_ids != test_ids:
            raise ValueError('OAI test evaluation must use the entire authoritative test set')
    elif {k.rsplit('_', 1)[0] for k in included_ids} & {k.rsplit('_', 1)[0] for k in test_ids}:
        raise ValueError(f'{split_name}: test patients selected for training/validation')
    subsets = []
    found = set()
    class_to_idx = None
    for path in dataset_paths:
        dataset = ImageFolder(path, transform=transform, allow_empty=True)
        if class_to_idx is None:
            class_to_idx = dataset.class_to_idx
        elif dataset.class_to_idx != class_to_idx:
            raise ValueError(f"Inconsistent class labels in {path}")

        indices = []
        for index, (filepath, _) in enumerate(dataset.samples):
            image_id = knee_id(filepath)
            if image_id not in included_ids:
                continue
            if image_id in found:
                raise ValueError(f"Multiple source images for {image_id} in '{split_name}'")
            found.add(image_id)
            indices.append(index)
        subsets.append(Subset(dataset, indices))

    missing = included_ids - found
    if missing:
        examples = ", ".join(sorted(missing)[:5])
        raise ValueError(f"{split_name}: {len(missing)} split IDs have no image (e.g. {examples})")
    if not found:
        raise ValueError(f"{split_name}: no images selected")
    print(f"{split_name}: loaded {len(found)} images from splits.json")
    return ConcatDataset(subsets)
