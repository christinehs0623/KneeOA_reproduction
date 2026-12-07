"""Keep patch dataset identity attached to training and OAI evaluation."""
import json
from pathlib import Path

import h5py


def dataset_manifest(h5_path):
    with h5py.File(h5_path, "r") as handle:
        raw = handle.attrs.get("patch_experiment")
        if raw is None:
            return {"kind": "landmark"}
        manifest = json.loads(raw)
        if manifest.get("kind") != "random" or manifest.get("version") != 1:
            raise ValueError("Unsupported patch experiment metadata")
        if not handle.attrs.get("extraction_complete", False):
            raise ValueError("Random patch dataset is incomplete; export the full cohort before training/evaluation")
        manifest["content_sha256"] = str(handle.attrs["content_sha256"])
        return manifest


def register_training_dataset(h5_path, checkpoint_dir):
    manifest = dataset_manifest(h5_path)
    directory = Path(checkpoint_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "patch_experiment.json"
    if path.exists():
        if json.loads(path.read_text()) != manifest:
            raise ValueError("Checkpoint directory belongs to a different patch dataset; use a fresh directory")
    else:
        # Do not mix random patches with old checkpoints or cached normalization.
        if manifest["kind"] == "random" and (list(directory.glob("*.pth")) or list(directory.glob("mean_std*.npy"))):
            raise ValueError("Random patch training requires a fresh checkpoint directory")
        path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def validate_evaluation_dataset(h5_path, model_dir):
    manifest = dataset_manifest(h5_path)
    path = Path(model_dir) / "patch_experiment.json"
    if not path.exists():
        if manifest["kind"] == "random":
            raise ValueError("Checkpoint has no random patch provenance; select the random-trained checkpoint directory")
    elif json.loads(path.read_text()) != manifest:
        raise ValueError("Evaluation patches differ from training patches; use the same HDF5 dataset")
