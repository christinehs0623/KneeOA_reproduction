#!/usr/bin/env python
# coding: utf-8

"""
Quantus CAM Evaluation - KL, KL+OARSI, Tiulpin 2018 and DenseNet-161.

Conditional patch evaluation: vary one patch while keeping the rest of the knee
fixed, then average across patches, matched knees, and five checkpoint folds.
DenseNet uses GradCAM on the full knee image (one input per knee).
Four methods across 4 metrics:
Complexity (Sparseness), Faithfulness (FaithfulnessCorrelation),
Robustness (AvgSensitivity), Randomisation (RandomLogit).

Run `python quantus_cam_eval.py` for all four methods and folds 1-5.
`quantus_cam_scores_mean_std.csv` reports mean ± sample SD across fold means;
`quantus_cam_summary.csv` includes numeric means, SDs and valid-fold counts.
"""
import os
os.environ["TQDM_DISABLE"] = "1"
import time
import threading
from contextlib import contextmanager
import argparse
import json
import functools
import warnings
from importlib.metadata import version
from pathlib import Path as FilePath
from PIL import Image
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import quantus
import random
import re
from torchvision import transforms
from custom_models import densenet161_model

np.random.seed(42)
random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)
    
sns.set_theme()

from quant_utils import (KneeNet, load_our_sample, find_tiulpin_image, find_common_samples, get_pair, TIULPIN_DATA_ROOT, OURS_H5_FILE)
from model import CompleteMILModel, CompleteMILModel_MultiTask_imedslab

OURS_MODEL_PATTERN = "models/ours_KL/best_model_avg_kappa_fold{fold}.pth"
OURS_OARSI_MODEL_PATTERN = "models/ours_KL_OARSI/best_model_avg_kappa_fold{fold}.pth"
TIULPIN_MODEL_PATTERN = "models/tiulpin/fold_{fold}_best.pth"
DENSENET_MODEL_PATTERN = "models/densenet/best_model_fold{fold}.ckpt"
DENSENET_DATA_ROOT = "/data/net/datasets/OAI_Extracted/images/xray/V00_sorted"
DENSENET_IMG_SIZE = 224
# Fixed RGB normalization used by the DenseNet training/validation transforms.
DENSENET_STATS = ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
# Training statistics from the source runs matching all five saved checkpoints.
OURS_STATS_PATH = "/usagers3/sigha/Joint-KneeOA-Grading/original_data/V00/train_KL_only/mean_std_train_patches.npy"
OURS_OARSI_STATS_PATH = "/usagers3/sigha/Joint-KneeOA-Grading/original_data/V00/train_KL_OARSI/mean_std_train_patches.npy"
TIULPIN_STATS_PATH = "/usagers3/sigha/DeepKnee/ouludeepknee/snapshots_knee_grading/mean_std.npy"

# Constants
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
NR_CHANNELS = 1
NUM_CLASSES = 5
DEFAULT_MAX_PIXEL_VALUE = 65535.0
MAX_SAMPLES = 100  # limit to first N common samples to keep runtime manageable

# Ours image size (patches are 16x16)
OURS_IMG_SIZE = 16
# Tiulpin image size (patches are 128x128)
TIULPIN_IMG_SIZE = 128


@contextmanager
def _progress_stage(label):
    """Report long operations even when a CAM library disables its own bars."""
    started = time.perf_counter()
    stopped = threading.Event()

    def heartbeat():
        while not stopped.wait(30):
            print(f"    {label}: still running ({time.perf_counter() - started:.0f}s)", flush=True)

    print(f"    {label} ...", flush=True)
    worker = threading.Thread(target=heartbeat, daemon=True)
    worker.start()
    status = "done"
    try:
        yield
    except BaseException:
        status = "interrupted/failed"
        raise
    finally:
        stopped.set()
        worker.join()
        print(f"    {label}: {status} in {time.perf_counter() - started:.1f}s", flush=True)


# Explicit callbacks avoid changing Quantus globally on import.
QUANTUS_VERSION = version("quantus")


def _checked_perturbation(perturb_func, arr, **kwargs):
    # Keep a copy so in-place perturbations are checked correctly too.
    original = np.array(arr, copy=True)
    result = perturb_func(arr=arr, **kwargs)
    if np.array_equal(original, result):
        warnings.warn("Perturbation left the input unchanged.", RuntimeWarning)
    return result


class _LegacyPerturbationWarnings:
    """Correct Quantus 0.3.5's inverted warning without patching the library."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if QUANTUS_VERSION == "0.3.5":
            self.perturb_func = functools.partial(_checked_perturbation, self.perturb_func)

    def __call__(self, *args, **kwargs):
        with warnings.catch_warnings():
            if QUANTUS_VERSION == "0.3.5":
                # The wrapper above reports actual unchanged perturbations.
                warnings.filterwarnings(
                    "ignore", message="The settings for perturbing input .*didn't cause change.*",
                    category=UserWarning, module=r"quantus\.helpers\.warn",
                )
            return super().__call__(*args, **kwargs)


def _class_prediction(model, x, y):
    prediction = np.asarray(model.predict(model.shape_input(x, x.shape, channel_first=True)))
    if prediction.ndim != 2 or prediction.shape[0] != 1:
        raise ValueError(f"Expected one prediction of shape (1, classes), got {prediction.shape}")
    target = np.asarray(y).item()
    # Index a scalar, never float(array): NumPy 2.4+ rejects that conversion.
    return prediction[0, int(target)].item()


class CompatibleFaithfulnessCorrelation(_LegacyPerturbationWarnings, quantus.FaithfulnessCorrelation):
    """Fix the legacy instance API; newer Quantus keeps its native batch path."""

    def evaluate_instance(self, model, x, y, a, s=None, **kwargs):
        a = np.asarray(a).flatten()
        original_score = _class_prediction(model, x, y)
        deltas, attribution_sums = [], []
        for _ in range(self.nr_runs):
            indices = np.random.choice(a.size, self.subset_size, replace=False)
            perturbed = self.perturb_func(
                arr=x, indices=indices, indexed_axes=self.a_axes,
                **dict(getattr(self, "perturb_func_kwargs", None) or {}),
            )
            deltas.append(original_score - _class_prediction(model, perturbed, y))
            attribution_sums.append(a[indices].sum())
        return self.similarity_func(a=attribution_sums, b=deltas)


class CompatibleAvgSensitivity(_LegacyPerturbationWarnings, quantus.AvgSensitivity):
    pass


def _safe_pearson(a, b, batched=False, **kwargs):
    import scipy.stats
    a, b = np.asarray(a), np.asarray(b)
    if batched:
        return np.asarray([_safe_pearson(x, y) for x, y in zip(a, b)])
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        return np.nan
    if a.size < 2 or b.size < 2 or a.std() == 0 or b.std() == 0:
        return np.nan  # Undefined correlation is not evidence of zero faithfulness.
    return float(scipy.stats.pearsonr(a, b)[0])


def _patched_ssim(a, b, batched=False, **kwargs):
    import skimage.metrics
    if batched:
        return np.asarray([_patched_ssim(x, y) for x, y in zip(a, b)])
    # Quantus flattens maps for RandomLogit. Restore the square patch geometry.
    a, b = np.asarray(a).squeeze(), np.asarray(b).squeeze()
    if a.ndim == 1:
        side = int(np.sqrt(a.size))
        if side * side != a.size:
            raise ValueError("SSIM requires a square patch map")
        a, b = a.reshape(side, side), b.reshape(side, side)
    return skimage.metrics.structural_similarity(a, b, data_range=1.0)


class NormalisedPatchModel(torch.nn.Module):
    """Perturb pixels in [0,1]; apply training normalization inside the model."""
    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(mean).float().reshape(1, -1, 1, 1))
        self.register_buffer("std", torch.as_tensor(std).float().reshape(1, -1, 1, 1))

    def normalise(self, x):
        return (x - self.mean) / self.std


class ContextMILWrapper(NormalisedPatchModel):
    """Replace one patch in a fixed bag, retaining the trained MIL aggregator.

    Cached context embeddings are valid in eval mode. Only the active patch
    passes through the feature extractor, so CAM hooks fire once per forward.
    """
    def __init__(self, mil_model, patches, patch_index, mean, std):
        super().__init__(mean, std)
        self.mil_model = mil_model.eval()
        self.patch_index = patch_index
        self.to(patches.device)
        with torch.no_grad():
            context = mil_model.patch_feature_extractor(self.normalise(patches))
        self.register_buffer("context", context.detach())
        self.eval()

    def forward(self, x):
        active = self.mil_model.patch_feature_extractor(self.normalise(x))
        pooled = []
        for embedding in active:
            bag = torch.cat((self.context[:self.patch_index], embedding[None],
                             self.context[self.patch_index + 1:]), dim=0)
            _, features = self.mil_model.aggregator(bag)
            pooled.append(features)
        head = (self.mil_model.classifier if hasattr(self.mil_model, "classifier")
                else self.mil_model.oai_heads.head_0)
        return head(torch.cat(pooled, dim=0))


class ContextTiulpinWrapper(NormalisedPatchModel):
    """Vary one branch's patch while holding the other branch fixed."""
    def __init__(self, kneenet, patches, patch_index, mean, std):
        super().__init__(mean, std)
        if patches.shape[0] != 2 or patch_index not in (0, 1):
            raise ValueError("Tiulpin requires a medial/lateral pair")
        self.kneenet = kneenet.eval()
        self.patch_index = patch_index
        self.to(patches.device)
        with torch.no_grad():
            context = kneenet.branch(self.normalise(patches[1-patch_index:2-patch_index]))
        self.register_buffer("context", context.detach())
        self.eval()

    def forward(self, x):
        active = self.kneenet.branch(self.normalise(x))
        other = self.context.expand(active.shape[0], -1)
        pair = (active, other) if self.patch_index == 0 else (other, active)
        return self.kneenet.final(torch.cat(pair, dim=1))


class DenseNetWrapper(NormalisedPatchModel):
    """Evaluate a full RGB knee, normalizing perturbed pixels inside the model."""
    def __init__(self, densenet, patches, patch_index, mean, std):
        super().__init__(mean, std)
        if patches.shape[0] != 1 or patch_index != 0:
            raise ValueError("DenseNet requires one full knee image")
        self.densenet = densenet.eval()
        self.to(patches.device)
        self.eval()

    def forward(self, x):
        return self.densenet(self.normalise(x))


def _load_densenet_model(path):
    model = densenet161_model(num_class=NUM_CLASSES, use_pretrained=False)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return model.to(device).eval()


def _densenet_image_index(data_root):
    """Index exact patient/side IDs across the original ImageFolder splits."""
    root = FilePath(data_root).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"DenseNet image directory does not exist: {root}")
    roots = [root / split for split in ("train", "val", "test") if (root / split).is_dir()]
    images = {}
    for folder in roots or [root]:
        for path in sorted(folder.glob("*/*")):
            if not path.is_file() or path.suffix.lower() not in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"):
                continue
            match = re.fullmatch(r"(\d+)_?([LR])", path.stem, re.IGNORECASE)
            if match is None:
                continue
            key = f"{match[1]}_{match[2].upper()}"
            if key in images:
                raise ValueError(f"Multiple DenseNet images for {key}: {images[key]}, {path}")
            images[key] = str(path)
    return images


def _load_densenet_pixels(path):
    # Match ImageFolder's RGB loader and the source validation Resize/ToTensor.
    transform = transforms.Compose([
        transforms.Resize((DENSENET_IMG_SIZE, DENSENET_IMG_SIZE)), transforms.ToTensor(),
    ])
    with Image.open(path) as image:
        return transform(image.convert("RGB")).unsqueeze(0).numpy()


def _required_path(path):
    path = FilePath(path).expanduser()
    if not path.is_absolute():
        path = FilePath(__file__).resolve().parent / path
    if not path.is_file():
        raise FileNotFoundError(f"Required input does not exist: {path}")
    return str(path)


def _load_stats(path):
    stats = np.asarray(np.load(_required_path(path), allow_pickle=False), dtype=np.float32)
    if stats.size != 2 or not np.isfinite(stats).all():
        raise ValueError(f"Expected finite grayscale mean/std in {path}")
    mean, std = stats.reshape(2)
    if std <= 0:
        raise ValueError(f"Standard deviation must be positive: {path}")
    return mean, std


def _load_mil_model(path):
    """Load the actual KL-only or multitask architecture, with strict keys."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if "classifier.weight" in state:
        model = CompleteMILModel(128, NUM_CLASSES, "attention")
    else:
        tasks = {"kl": 5, "jsnm": 4, "jsnl": 4, "osfm": 4,
                 "ostm": 4, "ostl": 4, "osfl": 4}
        model = CompleteMILModel_MultiTask_imedslab(128, tasks, "attention")
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def _fold_checkpoint(pattern, fold, filename):
    """Accept a model directory, a {fold} template, or a single-fold file."""
    path = FilePath(pattern.format(fold=fold)).expanduser()
    if not path.is_absolute():
        path = FilePath(__file__).resolve().parent / path
    if path.is_dir():
        path = path / filename.format(fold=fold)
    return _required_path(path)


def _paired_aggregate(accum):
    methods = list(accum)
    results = {m: {} for m in methods}
    counts = {}
    for metric in METRIC_NAMES:
        values = np.asarray([accum[m][metric] for m in methods], dtype=float)
        matched = np.isfinite(values).all(axis=0)
        counts[metric] = int(matched.sum())
        for i, method in enumerate(methods):
            results[method][metric] = float(values[i, matched].mean()) if matched.any() else np.nan
    return results, counts


# EXPLAIN FUNCTIONS FOR QUANTUS

# Ours: ensemble CAM via process_CAM logic 

def _find_last_conv_layer(model):
    """Return the last Conv2d layer name in a sequential/recursive model."""
    last_conv_name = None
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Conv2d):
            last_conv_name = name
    if last_conv_name is None:
        raise ValueError("No Conv2d layer found in model.")
    return last_conv_name


def _get_layer_by_name(model, layer_name):
    """Retrieve a sub-module by dotted name (handles integer indices for Sequential)."""
    parts = layer_name.split(".")
    current = model
    for p in parts:
        if p.isdigit():
            current = current[int(p)]
        else:
            current = getattr(current, p)
    return current


def ours_cam_explainer(model, inputs, targets, **kwargs) -> np.ndarray:
    """
    Quantus explain_func for our MIL model using ensemble CAM
    (average of GradCAM, GradCAM++, ScoreCAM, AblationCAM, LayerCAM).

    Returns explanation as np.ndarray of shape (B, H, W).
    """
    from pytorch_grad_cam import ( GradCAM, GradCAMPlusPlus, ScoreCAM, AblationCAM, LayerCAM,)
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    device_obj = kwargs.get("device", device)
    model = model.to(device_obj)
    model.eval()

    inputs = torch.as_tensor(inputs, dtype=torch.float32, device=device_obj)
    if not isinstance(targets, torch.Tensor):
        targets = torch.as_tensor(targets, dtype=torch.long, device=device_obj)

    if inputs.ndim == 3:
        inputs = inputs.unsqueeze(1)

    internal = getattr(model, "mil_model", model)
    feature_extractor = internal.patch_feature_extractor
    target_layer_name = _find_last_conv_layer(feature_extractor)

    if hasattr(model, "mil_model"):
        full_target_path = f"mil_model.patch_feature_extractor.{target_layer_name}"
    else:
        full_target_path = f"patch_feature_extractor.{target_layer_name}"

    target_layer = [_get_layer_by_name(model, full_target_path)]
    cam_targets = [ClassifierOutputTarget(int(t.item())) for t in targets]

    cam_classes = [GradCAM, GradCAMPlusPlus, ScoreCAM, AblationCAM, LayerCAM]
    cam_maps = []

    for cam_cls in cam_classes:
        # Explicit release also runs on exceptions; never change the ensemble.
        original_hooks = set(target_layer[0]._forward_hooks)
        cam = cam_cls(model=model, target_layers=target_layer)
        try:
            with torch.enable_grad():
                result = cam(input_tensor=inputs, targets=cam_targets).astype(np.float64)
            if not np.isfinite(result).all():
                raise ValueError(f"{cam_cls.__name__} produced nonfinite maps")
            cam_maps.append(result)
        finally:
            cam.activations_and_grads.release()
            # AblationCAM swaps the convolution; restore it even if a forward fails.
            parent_path, child = full_target_path.rsplit(".", 1)
            _get_layer_by_name(model, parent_path)._modules[child] = target_layer[0]
            for key in set(target_layer[0]._forward_hooks) - original_hooks:
                del target_layer[0]._forward_hooks[key]
            del cam
    ensemble_result = np.mean(np.stack(cam_maps, axis=0), axis=0)

    return ensemble_result


# Tiulpin 2018: GradCAM on the Branch net

def tiulpin_gradcam_explainer(model, inputs, targets, **kwargs) -> np.ndarray:
    """
    Quantus explain_func for Tiulpin KneeNet using pytorch_grad_cam.GradCAM
    on the last Conv layer of the shared Branch sub-network.

    Returns explanation as np.ndarray of shape (B, H, W).
    """
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    device_obj = kwargs.get("device", device)
    model = model.to(device_obj)
    model.eval()

    inputs = torch.as_tensor(inputs, dtype=torch.float32, device=device_obj)
    if not isinstance(targets, torch.Tensor):
        targets = torch.as_tensor(targets, dtype=torch.long, device=device_obj)

    if inputs.ndim == 3:
        inputs = inputs.unsqueeze(1)

    # Find target layer within kneenet.branch, but pass the full model to
    # GradCAM so backprop through the final FC layer produces valid gradients.
    kneenet = getattr(model, "kneenet", model)
    target_layer_name = _find_last_conv_layer(kneenet.branch)

    if hasattr(model, "kneenet"):
        full_target_path = f"kneenet.branch.{target_layer_name}"
    else:
        full_target_path = f"branch.{target_layer_name}"

    target_layer = [_get_layer_by_name(model, full_target_path)]

    cam = GradCAM(model=model, target_layers=target_layer)
    cam_targets = [ClassifierOutputTarget(int(t.item())) for t in targets]

    try:
        with torch.enable_grad():
            result = cam(input_tensor=inputs, targets=cam_targets).astype(np.float64)
        if not np.isfinite(result).all():
            raise ValueError("GradCAM produced nonfinite maps")
    finally:
        cam.activations_and_grads.release()
    return result


def densenet_gradcam_explainer(model, inputs, targets, **kwargs):
    """GradCAM on the final normalized DenseNet feature map."""
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    device_obj = kwargs.get("device", device)
    model = model.to(device_obj).eval()
    inputs = torch.as_tensor(inputs, dtype=torch.float32, device=device_obj)
    cam_targets = [ClassifierOutputTarget(int(t)) for t in targets]
    with GradCAM(model=model, target_layers=[model.densenet.features.norm5]) as cam:
        with torch.enable_grad():
            result = cam(input_tensor=inputs, targets=cam_targets).astype(np.float64)
    if not np.isfinite(result).all():
        raise ValueError("DenseNet GradCAM produced nonfinite maps")
    return result


# RADAR CHART

def _rank_metric_scores(scores):
    """Rank finite scores so better methods plot farther from the centre.

    Missing scores retain NaN until plotting. RandomLogit uses SSIM, so lower
    similarity to an off-class explanation is better, as is lower sensitivity.
    """
    scores = scores.replace([np.inf, -np.inf], np.nan)
    ranks = scores.copy()
    for metric_name in scores.columns:
        ranks[metric_name] = scores[metric_name].rank(
            ascending=metric_name not in ("Randomisation", "Robustness")
        )
    return ranks

from matplotlib.patches import Circle, RegularPolygon
from matplotlib.path import Path
from matplotlib.projections.polar import PolarAxes
from matplotlib.projections import register_projection
from matplotlib.spines import Spine
from matplotlib.transforms import Affine2D


def radar_factory(num_vars, frame="circle"):
    theta = np.linspace(0, 2 * np.pi, num_vars, endpoint=False)

    class RadarAxes(PolarAxes):
        name = "radar"

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.set_theta_zero_location("N")

        def fill(self, *args, closed=True, **kwargs):
            return super().fill(closed=closed, *args, **kwargs)

        def plot(self, *args, **kwargs):
            lines = super().plot(*args, **kwargs)
            for line in lines:
                self._close_line(line)

        def _close_line(self, line):
            x, y = line.get_data()
            if x[0] != x[-1]:
                x = np.concatenate((x, [x[0]]))
                y = np.concatenate((y, [y[0]]))
                line.set_data(x, y)

        def set_varlabels(self, labels, angles=None):
            self.set_thetagrids(angles=np.degrees(theta), labels=labels)

        def _gen_axes_patch(self):
            if frame == "circle":
                return Circle((0.5, 0.5), 0.5)
            elif frame == "polygon":
                return RegularPolygon((0.5, 0.5), num_vars, radius=0.5, edgecolor="k")
            else:
                raise ValueError("unknown value for 'frame': %s" % frame)

        def draw(self, renderer):
            if frame == "polygon":
                gridlines = self.yaxis.get_gridlines()
                for gl in gridlines:
                    gl.get_path()._interpolation_steps = num_vars
            super().draw(renderer)

        def _gen_axes_spines(self):
            if frame == "circle":
                return super()._gen_axes_spines()
            elif frame == "polygon":
                spine = Spine(axes=self, spine_type="circle",
                              path=Path.unit_regular_polygon(num_vars))
                spine.set_transform(Affine2D().scale(0.5).translate(0.5, 0.5)
                                    + self.transAxes)
                return {"polar": spine}
            else:
                raise ValueError("unknown value for 'frame': %s" % frame)

    register_projection(RadarAxes)
    return theta

# MAIN

def _build_metrics(img_size=None, perturb_fraction=0.10):
    """Create fresh Quantus metric instances (re-created per sample for safety).
    
    Parameters
    ----------
    img_size : int or None
        Spatial dimension of the square input images (e.g. 16 for Ours, 128 for Tiulpin).
        If None, the returned dict is only suitable for key iteration, not evaluation.
    perturb_fraction : float
        Fraction of pixels to perturb for FaithfulnessCorrelation.
    """
    if img_size is not None:
        subset_size = max(2, int(perturb_fraction * img_size * img_size))
    else:
        subset_size = 1  # placeholder – never actually used for evaluation
    
    return {
        "Complexity": quantus.Sparseness(
            abs=True,
            normalise=False,
            aggregate_func=np.mean,
            return_aggregate=True,
            disable_warnings=True,
        ),
        "Faithfulness": CompatibleFaithfulnessCorrelation(
            nr_runs=10,
            subset_size=subset_size,
            perturb_baseline=1.0,
            similarity_func=_safe_pearson,
            abs=False,
            normalise=False,
            aggregate_func=np.mean,
            return_aggregate=True,
            disable_warnings=True,
        ),
        "Robustness": CompatibleAvgSensitivity(
            nr_samples=10,
            lower_bound=0.2,
            norm_numerator=quantus.norm_func.fro_norm,
            norm_denominator=quantus.norm_func.fro_norm,
            similarity_func=quantus.similarity_func.difference,
            abs=False,
            normalise=False,
            aggregate_func=np.mean,
            return_aggregate=True,
            disable_warnings=True,
        ),
        "Randomisation": quantus.RandomLogit(
            num_classes=NUM_CLASSES,
            similarity_func=_patched_ssim,
            abs=True,
            normalise=False,
            aggregate_func=np.mean,
            return_aggregate=True,
            disable_warnings=True,
        ),
    }


METRIC_NAMES = ("Complexity", "Faithfulness", "Robustness", "Randomisation")
METHOD_NAMES = ("Ours (CAM, KL)", "Ours (CAM, KL+OARSI)", "Tiulpin 2018 (GradCAM)",
                "DenseNet-161 (GradCAM)")


def _average_fold_scores(fold_scores):
    """Equal weight per fold; never silently omit a fold with missing scores."""
    averages = {method: {} for method in METHOD_NAMES}
    valid_folds = {}
    for metric in METRIC_NAMES:
        values = np.asarray([[scores[method][metric] for method in METHOD_NAMES]
                             for scores in fold_scores.values()], dtype=float)
        valid_folds[metric] = int(np.isfinite(values).all(axis=1).sum())
        for index, method in enumerate(METHOD_NAMES):
            column = values[:, index]
            averages[method][metric] = float(column.mean()) if np.isfinite(column).all() else np.nan
    return averages, valid_folds


def _load_saved_fold_scores(output_dir, folds):
    """Read completed fold scores without loading models or evaluating images."""
    fold_scores = {}
    for fold in folds:
        path = output_dir / f"fold_{fold}" / "quantus_cam_scores.csv"
        scores = pd.read_csv(path, index_col=0)
        if (scores.index.has_duplicates or set(scores.index) != set(METHOD_NAMES)
                or not set(METRIC_NAMES).issubset(scores.columns)):
            raise ValueError(f"Invalid method/metric table in {path}")
        scores = scores.loc[list(METHOD_NAMES), list(METRIC_NAMES)].apply(pd.to_numeric, errors="raise")
        fold_scores[fold] = scores.T.to_dict()
    return fold_scores


def _save_fold_summary(fold_scores, output_dir):
    """Report mean +/- sample SD across fold means (ddof=1), retaining all folds."""
    averages, _ = _average_fold_scores(fold_scores)
    formatted = pd.DataFrame(index=METHOD_NAMES, columns=METRIC_NAMES)
    rows = []
    for method in METHOD_NAMES:
        for metric in METRIC_NAMES:
            values = np.asarray([scores[method][metric] for scores in fold_scores.values()], dtype=float)
            mean = averages[method][metric]
            std = float(values.std(ddof=1)) if len(values) > 1 and np.isfinite(values).all() else np.nan
            rows.append(dict(method=method, metric=metric, mean=mean, std=std,
                             n_folds=int(np.isfinite(values).sum()), total_folds=len(values), std_ddof=1))
            formatted.loc[method, metric] = (
                f"{mean:.6f} ± {std:.6f}" if np.isfinite(mean) and np.isfinite(std)
                else f"{mean:.6f} ± N/A" if np.isfinite(mean) else "NaN"
            )
    pd.DataFrame(rows).to_csv(output_dir / "quantus_cam_summary.csv", index=False)
    formatted.to_csv(output_dir / "quantus_cam_scores_mean_std.csv")
    print(f"\nMean ± sample standard deviation across {len(fold_scores)} folds (ddof=1):")
    print(formatted.to_string())
    return formatted


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Conditional patch CAM evaluation, averaged over five folds")
    parser.add_argument("--ours-stats", default=OURS_STATS_PATH,
                        help="KL training mean/std .npy; accepts {fold}; defaults to the matching training run")
    parser.add_argument("--oarsi-stats", default=OURS_OARSI_STATS_PATH,
                        help="KL+OARSI training mean/std .npy; accepts {fold}; defaults to the matching training run")
    parser.add_argument("--tiulpin-stats", default=TIULPIN_STATS_PATH,
                        help="Tiulpin training mean/std .npy; accepts {fold}; defaults to the matching training run")
    parser.add_argument("--ours-model", default=OURS_MODEL_PATTERN, help="Model directory or {fold} checkpoint template")
    parser.add_argument("--oarsi-model", default=OURS_OARSI_MODEL_PATTERN, help="Model directory or {fold} checkpoint template")
    parser.add_argument("--tiulpin-model", default=TIULPIN_MODEL_PATTERN, help="Model directory or {fold} checkpoint template")
    parser.add_argument("--densenet-model", default=DENSENET_MODEL_PATTERN, help="Model directory or {fold} checkpoint template")
    parser.add_argument("--densenet-data-root", default=DENSENET_DATA_ROOT,
                        help="DenseNet RGB image root with train/val/test class folders, or one split's class folders")
    parser.add_argument("--folds", nargs="+", type=int, choices=range(1, 6), default=list(range(1, 6)),
                        help="Folds to evaluate (default: 1 2 3 4 5); use one fold for a single checkpoint")
    parser.add_argument("--h5-file", default=OURS_H5_FILE)
    parser.add_argument("--tiulpin-data-root", default=TIULPIN_DATA_ROOT)
    parser.add_argument("--max-samples", type=int, default=MAX_SAMPLES)
    parser.add_argument("--output-dir", default=str(FilePath(__file__).resolve().parent))
    parser.add_argument("--summarize-only", action="store_true",
                        help="Calculate mean ± sample SD from saved fold scores; skip evaluation")
    args = parser.parse_args(argv)
    if args.max_samples < 1:
        parser.error("--max-samples must be positive")
    if len(set(args.folds)) != len(args.folds):
        parser.error("--folds must not contain duplicates")
    return args


def main(argv=None):
    args = _parse_args(argv)
    if args.summarize_only:
        output_dir = FilePath(args.output_dir)
        return _save_fold_summary(_load_saved_fold_scores(output_dir, args.folds), output_dir)
    print(f"Quantus {QUANTUS_VERSION}; NumPy {np.__version__}")
    # Validate every requested fold before starting an expensive evaluation.
    model_specs = ((args.ours_model, "best_model_avg_kappa_fold{fold}.pth"),
                   (args.oarsi_model, "best_model_avg_kappa_fold{fold}.pth"),
                   (args.tiulpin_model, "fold_{fold}_best.pth"),
                   (args.densenet_model, "best_model_fold{fold}.ckpt"))
    fold_paths = {fold: [_fold_checkpoint(pattern, fold, filename)
                         for pattern, filename in model_specs] for fold in args.folds}
    for index, method in enumerate(METHOD_NAMES):
        resolved = [FilePath(fold_paths[fold][index]).resolve() for fold in args.folds]
        if len(set(resolved)) != len(args.folds):
            raise ValueError(f"{method}: each fold must use a distinct checkpoint; "
                             "supply a model directory or a {fold} template")
    stats_patterns = (args.ours_stats, args.oarsi_stats, args.tiulpin_stats)
    fold_stats_paths = {fold: [_required_path(p.format(fold=fold)) for p in stats_patterns]
                        for fold in args.folds}
    fold_stats = {fold: [_load_stats(p) for p in paths]
                  for fold, paths in fold_stats_paths.items()}
    for fold in args.folds:
        fold_stats_paths[fold].append(None)  # DenseNet uses fixed RGB constants.
        fold_stats[fold].append(DENSENET_STATS)
    h5_file = _required_path(args.h5_file)
    # Keep the same sample order and limit across all checkpoints and folds.
    densenet_images = _densenet_image_index(args.densenet_data_root)
    samples = [sample for sample in find_common_samples(h5_file, args.tiulpin_data_root)
               if sample[2] in densenet_images][:args.max_samples]
    if not samples:
        raise ValueError("No common knees found across MIL patches, Tiulpin and DenseNet images")
    output_dir = FilePath(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = dict(
        arguments=vars(args),
        folds=[dict(fold=fold, checkpoints=dict(zip(METHOD_NAMES, fold_paths[fold])),
                    normalization={method: dict(path=p, mean=np.asarray(m).tolist(), std=np.asarray(s).tolist())
                                   for method, p, (m, s) in zip(
                                       METHOD_NAMES, fold_stats_paths[fold], fold_stats[fold])})
               for fold in args.folds],
        sample_keys=[key for _, _, key in samples],
        densenet_images={key: densenet_images[key] for _, _, key in samples},
        versions={name: version(name) for name in ("torch", "quantus", "grad-cam")},
        protocol=("Conditional patch CAM: fixed knee context; mean over all patches; "
                  "DenseNet GradCAM on one full 224x224 RGB knee; "
                  "matched knees per metric within each fold; same samples across folds; "
                  "equal arithmetic mean of fold scores, requiring every requested fold; "
                  "sample standard deviation across fold means (ddof=1)"),
    )
    (output_dir / "quantus_cam_run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    patch_columns = ["fold", "sample", "method", "patch", "target", "metric", "score", "error"]
    scores_path = output_dir / "quantus_cam_patch_scores.csv"
    pd.DataFrame(columns=patch_columns).to_csv(scores_path, index=False)
    accum_by_fold, scores_by_fold, counts_by_fold = {}, {}, {}
    fold_score_rows, fold_count_rows = [], []
    for fold_index, fold in enumerate(args.folds, start=1):
        print(f"\nFold {fold} ({fold_index}/{len(args.folds)})", flush=True)
        fold_dir = output_dir / f"fold_{fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        accum, scores, counts = _evaluate_fold(
            args, fold_paths[fold], fold_stats[fold], h5_file, samples, fold_dir, densenet_images)
        accum_by_fold[fold], scores_by_fold[fold], counts_by_fold[fold] = accum, scores, counts
        patch_rows = pd.read_csv(fold_dir / "quantus_cam_patch_scores.csv")
        patch_rows.insert(0, "fold", fold)
        patch_rows.to_csv(scores_path, mode="a", header=False, index=False)
        fold_score_rows.extend(dict(fold=fold, method=method, **scores[method]) for method in METHOD_NAMES)
        fold_count_rows.extend(dict(fold=fold, metric=metric, matched_samples=count,
                                    total_samples=len(samples)) for metric, count in counts.items())
        pd.DataFrame(fold_score_rows).to_csv(output_dir / "quantus_cam_fold_scores.csv", index=False)
        pd.DataFrame(fold_count_rows).to_csv(output_dir / "quantus_cam_fold_counts.csv", index=False)
    results_agg, valid_folds = _average_fold_scores(scores_by_fold)
    pd.DataFrame(results_agg).T.to_csv(output_dir / "quantus_cam_scores.csv")
    pd.DataFrame([dict(metric=metric, matched_folds=valid_folds[metric], total_folds=len(args.folds),
                       matched_sample_evaluations=sum(c[metric] for c in counts_by_fold.values()),
                       total_sample_evaluations=len(samples) * len(args.folds))
                  for metric in METRIC_NAMES]).to_csv(output_dir / "quantus_cam_counts.csv", index=False)
    _save_fold_summary(scores_by_fold, output_dir)
    missing = [metric for metric, count in valid_folds.items() if count != len(args.folds)]
    if missing:
        print("No complete fold average for: " + ", ".join(missing) +
              "; scores are NaN. See quantus_cam_fold_counts.csv and per-fold patch errors.", flush=True)
    if not any(count == len(args.folds) for count in valid_folds.values()):
        raise RuntimeError("No metric has finite scores in every requested fold; see per-fold outputs")
    _plot_results(results_agg, output_dir,
                  f"Conditional patch CAM — mean of {len(args.folds)} folds")
    print("\nDone.")
    return accum_by_fold


def _evaluate_fold(args, paths, stats, h5_file, samples, output_dir, densenet_images):
    models = [_load_mil_model(paths[0]), _load_mil_model(paths[1])]
    kneenet = KneeNet(bw=32, drop=0.2).to(device)
    kneenet.load_state_dict(torch.load(paths[2], map_location=device, weights_only=True))
    models.append(kneenet.eval())
    models.append(_load_densenet_model(paths[3]))
    method_names = METHOD_NAMES
    accum = {m: {metric: [] for metric in METRIC_NAMES} for m in method_names}
    records = []
    scores_path = output_dir / "quantus_cam_patch_scores.csv"
    pd.DataFrame(columns=["sample", "method", "patch", "target", "metric", "score", "error"]).to_csv(
        scores_path, index=False
    )
    for s_idx, (sample_id, sample_side, sample_key) in enumerate(samples):
        sample_started = time.perf_counter()
        print(f"Sample {s_idx + 1}/{len(samples)}: {sample_key}", flush=True)
        patches, _ = load_our_sample(h5_file, sample_key)
        if (patches.ndim != 4 or patches.shape[0] == 0
                or patches.shape[1:] != (OURS_IMG_SIZE, OURS_IMG_SIZE, NR_CHANNELS)
                or not np.isfinite(patches).all()):
            raise ValueError(f"Invalid MIL patch bag for {sample_key}")
        ours = np.transpose(np.clip(patches / DEFAULT_MAX_PIXEL_VALUE, 0, 1), (0, 3, 1, 2))
        # Match ToPILImage -> ToTensor in the MIL validation transform.
        ours = (ours * 255).astype(np.uint8).astype(np.float32) / 255.0
        image_path = find_tiulpin_image(args.tiulpin_data_root, sample_id, sample_side)
        if image_path is None:
            raise FileNotFoundError(f"Missing Tiulpin image for {sample_key}")
        with Image.open(image_path) as img:
            pair = get_pair(img.convert("L"))
            tiulpin = np.stack([np.asarray(p, dtype=np.float32) / 255.0 for p in pair])[:, None]
        densenet = _load_densenet_pixels(densenet_images[sample_key])
        wrappers = (ContextMILWrapper, ContextMILWrapper, ContextTiulpinWrapper, DenseNetWrapper)
        explainers = (ours_cam_explainer, ours_cam_explainer, tiulpin_gradcam_explainer,
                      densenet_gradcam_explainer)
        for method, base, pixels, normalisation, wrapper, explain in zip(
                method_names, models, (ours, ours, tiulpin, densenet), stats, wrappers, explainers):
            if pixels.shape[0] == 0 or not np.isfinite(pixels).all():
                raise ValueError(f"Invalid patches for {sample_key}: {method}")
            tensor = torch.as_tensor(pixels, device=device)
            patch_scores = {name: [] for name in METRIC_NAMES}
            for patch_index in range(len(pixels)):
                patch_started = time.perf_counter()
                print(f"  {method}: patch {patch_index + 1}/{len(pixels)}", flush=True)
                model = wrapper(base, tensor, patch_index, *normalisation)
                x = pixels[patch_index:patch_index + 1]
                with torch.no_grad():
                    y = model(tensor[patch_index:patch_index + 1]).argmax(dim=1).cpu().numpy()
                try:
                    with _progress_stage("Initial CAM"):
                        attribution = explain(model, x, y, device=device)
                    explanation_error = ""
                except Exception as exc:
                    attribution = None
                    explanation_error = f"{type(exc).__name__}: {exc}"
                for metric_name, metric in _build_metrics(img_size=x.shape[-1]).items():
                    error = explanation_error
                    val = np.nan
                    if not error:
                        try:
                            # Same random draws for every checkpoint and fold.
                            seed = 42 + s_idx * 10000 + patch_index
                            if metric_name == "Randomisation":
                                metric.seed = seed
                            np.random.seed(seed)
                            random.seed(seed)
                            torch.manual_seed(seed)
                            with _progress_stage(metric_name):
                                scores = metric(model=model, x_batch=x, y_batch=y,
                                                a_batch=attribution.copy(), device=device,
                                                channel_first=True, softmax=True,
                                                explain_func=explain, explain_func_kwargs={"device": device})
                            flat = np.asarray(scores, dtype=float).reshape(-1)
                            if flat.size == 0 or not np.isfinite(flat).all():
                                raise ValueError("Undefined/nonfinite metric result")
                            val = float(flat.mean())
                        except Exception as exc:
                            error = f"{type(exc).__name__}: {exc}"
                    if error:
                        print(f"  FAILED {method} / patch {patch_index} / {metric_name}: {error}")
                    patch_scores[metric_name].append(val)
                    records.append(dict(sample=sample_key, method=method, patch=patch_index,
                                        target=int(y[0]), metric=metric_name, score=val, error=error))
                # Persist completed patches even if a later operation is interrupted.
                pd.DataFrame(records[-len(METRIC_NAMES):]).to_csv(scores_path, mode="a", header=False, index=False)
                print(f"  Patch saved ({time.perf_counter() - patch_started:.1f}s)", flush=True)
            for metric_name, values in patch_scores.items():
                # A knee is valid only when every patch was evaluated successfully.
                accum[method][metric_name].append(float(np.mean(values)) if np.isfinite(values).all() else np.nan)
        print(f"Sample finished in {time.perf_counter() - sample_started:.1f}s", flush=True)
    results_agg, counts = _paired_aggregate(accum)
    print("Matched valid knees per metric:", counts)
    pd.DataFrame([dict(metric=m, matched_samples=n, total_samples=len(samples))
                  for m, n in counts.items()]).to_csv(output_dir / "quantus_cam_counts.csv", index=False)
    pd.DataFrame(results_agg).T.to_csv(output_dir / "quantus_cam_scores.csv")
    return accum, results_agg, counts


def _plot_results(results_agg, output_dir, title):
    method_names = METHOD_NAMES
    df = pd.DataFrame.from_dict(results_agg)
    df = df.T

    metric_order = ["Faithfulness", "Complexity", "Randomisation", "Robustness"]
    df = df[metric_order]

    # 4. Rank scores directly, preserving signs and valid zero sensitivity.
    df_rank = _rank_metric_scores(df)
    print("\nMetric ranks (higher is better; missing scores plot at 0):")
    print(df_rank)

    sns.set_theme(font_scale=1.8)
    plt.style.use("seaborn-v0_8-white")

    # teal = Ours (single-task KL), purple = Ours (multi-task KL+OARSI),
    # red = Tiulpin 2018, blue = DenseNet-161
    colours_order = ["#008080", "#9467bd", "#d62728", "#1f77b4"]

    # Plot unavailable scores at the centre, below every valid rank (>= 1).
    df_safe_rank = df_rank.fillna(0.0)

    data = [df_safe_rank.columns.values, (df_safe_rank.to_numpy())]
    theta = radar_factory(len(data[0]), frame="polygon")
    spoke_labels = data.pop(0)

    fig, ax = plt.subplots(figsize=(11, 11), subplot_kw=dict(projection="radar"))
    fig.subplots_adjust(top=0.85, bottom=0.05)

    for i, (d, method) in enumerate(zip(data[0], method_names)):
        ax.plot(theta, d, label=method, color=colours_order[i], linewidth=5.0)
        ax.fill(theta, d, alpha=0.15, color=colours_order[i])

    ax.set_varlabels(
        labels=["Faithfulness", "\nComplexity", "\nRandomisation", "Robustness"]
    )
    ax.tick_params(axis="x", pad=25, labelsize=18)

    # Manually push out the horizontal-axis labels (Complexity, Robustness)
    # further than the vertical-axis ones
    for label, angle in zip(ax.get_xticklabels(), theta):
        x, y = label.get_position()
        if np.isclose(np.cos(angle), 0, atol=0.1):
            continue
        else:
            label.set_position((x, y))
            label.set_x(x + (0.08 if np.cos(angle) > 0 else -0.08))
            label.set_y(y - 0.06)

    rmax = np.nanmax(df_safe_rank.values) if np.isfinite(df_safe_rank.values).any() else 2
    ax.set_ylim(0, rmax + 1)
    ax.set_rgrids(np.arange(0, rmax + 0.5), labels=[])

    ax.set_title(
        title,
        position=(0.5, 1.1),
        ha="center",
        fontsize=15,
    )

    ax.legend(
        loc="upper left",
        bbox_to_anchor=(0.95, 0.98),
        fontsize=11,
        handlelength=1.5,
        handletextpad=0.5,
        labelspacing=0.4,
        borderpad=0.6,
        frameon=False,
    )

    plt.tight_layout(rect=[0, 0, 0.95, 1])

    save_path = output_dir / "quantus_cam_radar.png"
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"\nRadar chart saved to: {os.path.abspath(save_path)}")
    plt.close(fig)


if __name__ == "__main__":
    results = main()
