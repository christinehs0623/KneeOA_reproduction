#!/usr/bin/env python
# coding: utf-8

# In[5]:


# # Knee KL-Grade Quantification with Quantus
# 
# This script shows some different types of analysis that can be conducted with Quantus,
# going from qualitative analysis to quantitative analysis and sensitivity analysis.
#
# Originally this notebook used a pre-trained PyTorch MobileNet V3 model and the ImageNet
# dataset (see Tutorial_ImageNet_Quantification_with_Quantus.ipynb). It has been adapted
# here to use OUR MIL-based KL-grading model and OUR knee-patch HDF5 dataset instead.
# See `quant_test.py` for the model/dataset loading helpers that are reused below.
#
# - Make sure to have GPUs enabled to speed up computation.


# In[6]:


import inspect, sys, quantus

print("python:", sys.executable)
print("quantus.__file__:", quantus.__file__)
print("quantus version (attr):", getattr(quantus, "__version__", "<missing>"))

from quantus.metrics.robustness import avg_sensitivity
src_path = inspect.getsourcefile(avg_sensitivity.AvgSensitivity)
print("avg_sensitivity.py:", src_path)

# Show the call inside evaluate_batch
src = inspect.getsource(avg_sensitivity.AvgSensitivity.evaluate_batch)
for i, line in enumerate(src.split("\n"), 1):
    if "perturb_func" in line or "perturb_batch" in line or "make_perturb_func" in line:
        print(f"  L{i}: {line.strip()}")


# In[7]:


import pathlib
import random
import copy
import gc
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from captum.attr import *
sns.set_theme()
import quantus
# ─── Monkey-patch FaithfulnessCorrelation.evaluate_instance ──────────────────────
# Bug: older Quantus computes
#   y_pred = float(model.predict(x_input)[:, y])
# and
#   x_perturbed = self.perturb_func(arr, indices, indexed_axes)
# Both blow up: the first because [:, y] on (1, C) returns (1,) which
# float() rejects, the second because some installs leave perturb_baseline
# unbound on the partial. Fixed in upstream PR #351. Until shipped, this
# drop-in replaces both buggy lines.
import numpy as np
import functools
from quantus.metrics.faithfulness.faithfulness_correlation import (
    FaithfulnessCorrelation,
)
from quantus.helpers import warn as _fc_warn  # same module the metric uses


def _class_pred_scalar(predict_fn, x_input, y):
    """predict[..., y] as a Python float; collapses leading batch dim 1.
    Handles (1, C), (B, C), (C,), and 0-D outputs."""
    preds = np.asarray(predict_fn(x_input))
    if preds.ndim == 0:
        return float(preds)
    while preds.ndim > 1 and preds.shape[0] == 1:
        preds = preds[0]
    if preds.ndim == 1:
        return float(preds[y])
    raise ValueError(f"Unexpected prediction shape: {preds.shape}")


def _patched_evaluate_instance(self, model, x, y, a, **kwargs):
    """Drop-in for the upstream method. Two fixes:
       1) replace float(model.predict(x_input)[:, y]) with shape-safe extractor
       2) replace self.perturb_func(arr, idx, axes) with explicit-args call
    """
    a = a.flatten()

    # (1) Predict on input — handle the float() bug for batch_size=1.
    x_input = model.shape_input(x, x.shape, channel_first=True)
    y_pred = _class_pred_scalar(model.predict, x_input, y)

    # (2) Pull perturb_baseline robustly. Older Quantus doesn't always
    # store it as self.perturb_baseline, so fall back to "black" default.
    perturb_baseline = getattr(self, "perturb_baseline", "black")

    pred_deltas, att_sums = [], []
    for _ in range(self.nr_runs):
        a_ix = np.random.choice(a.shape[0], self.subset_size, replace=False)

        # Robust perturb_func invocation:
        #   - If it's a partial, merge in perturb_baseline if not already bound.
        #   - If it's a bare function, retry with explicit perturb_baseline on
        #     TypeError (some Quantus versions dropped the kwarg silently).
        pf = self.perturb_func
        if isinstance(pf, functools.partial):
            bound = dict(pf.keywords or {})
            if "perturb_baseline" not in bound:
                bound["perturb_baseline"] = perturb_baseline
            x_perturbed = pf(arr=x, indices=a_ix,
                             indexed_axes=self.a_axes, **bound)
        else:
            try:
                x_perturbed = pf(arr=x, indices=a_ix,
                                 indexed_axes=self.a_axes)
            except TypeError:
                x_perturbed = pf(arr=x, indices=a_ix,
                                 indexed_axes=self.a_axes,
                                 perturb_baseline=perturb_baseline)

        _fc_warn.warn_perturbation_caused_no_change(x=x, x_perturbed=x_perturbed)

        # Predict on perturbed input — same shape-safe extractor.
        x_input = model.shape_input(x_perturbed, x.shape, channel_first=True)
        y_pred_perturb = _class_pred_scalar(model.predict, x_input, y)
        pred_deltas.append(float(y_pred - y_pred_perturb))
        att_sums.append(np.sum(a[a_ix]))

    return self.similarity_func(a=att_sums, b=pred_deltas)


FaithfulnessCorrelation.evaluate_instance = _patched_evaluate_instance
# ─── End monkey-patch ───────────────────────────────────────────────────────────

# ─── Monkey-patch quantus.similarity_func.ssim ──────────────────────────────────
# Bug: newer scikit-image refuses structural_similarity() on floating-point
# arrays unless `data_range` is supplied. Quantus' wrapper used to compute it
# internally from (max, min) of the inputs, but if you're on a Quantus version
# predating that fix you hit:
#   "Since image dtype is floating point, you must specify the data_range."
# We compute data_range from the inputs here and pass it through, mirroring
# what newer Quantus releases do.
import numpy as np
import skimage.metrics

def _patched_ssim(a, b, **kwargs):
    """Drop-in for quantus.similarity_func.ssim that always sets data_range."""
    a_arr = np.asarray(a)
    b_arr = np.asarray(b)
    combined = np.concatenate([a_arr.ravel(), b_arr.ravel()]) if a_arr.size and b_arr.size else np.array([0.0])
    data_range = float(combined.max() - combined.min())
    if data_range == 0.0:
        data_range = 1.0  # avoid degenerate range
    user_range = kwargs.pop("data_range", None)
    if user_range is not None:
        data_range = user_range
    win_size = kwargs.pop("win_size", None)
    return skimage.metrics.structural_similarity(
        im1=a_arr, im2=b_arr, win_size=win_size, data_range=data_range, **kwargs
    )

import quantus  # ensure module is imported first
quantus.similarity_func.ssim = _patched_ssim
# Also rebind the names that Quantus re-exports internally, if they exist:
try:
    quantus.functions.similarity_func.ssim = _patched_ssim  # type: ignore[attr-defined]
except AttributeError:
    pass
# ─── End ssim patch ─────────────────────────────────────────────────────────────

# ─── Quantus 0.3.5 patch set (confirmed via diagnostics) ─────────────────────────
# Two real bugs, two fixes — anything else can stay as-is in 0.3.5.

# (1) FaithfulnessCorrelation.evaluate_instance float() bug.
#     evaluate_instance does  y_pred = float(model.predict(x_input)[:, y])
#     For batch_size=1, [:, y] returns shape (1,) which float() refuses.
#     Additionally, the signature in 0.3.5 accepts (model, x, y, a, s)
#     so we accept **kwargs to swallow the s batch.
import numpy as np
from quantus.metrics.faithfulness.faithfulness_correlation import FaithfulnessCorrelation
from quantus.helpers import warn as _fc_warn


def _class_pred_scalar(predict_fn, x_input, y):
    """predict[..., y] as Python float; collapses leading singleton batch dim.
    Handles (1, C), (B, C), (C,), and 0-D outputs."""
    preds = np.asarray(predict_fn(x_input))
    if preds.ndim == 0:
        return float(preds)
    while preds.ndim > 1 and preds.shape[0] == 1:
        preds = preds[0]
    if preds.ndim == 1:
        return float(preds[y])
    raise ValueError(f"Unexpected prediction shape: {preds.shape}")


def _patched_evaluate_instance(self, model, x, y, a, s=None, **kwargs):
    """Drop-in for the upstream method in 0.3.5. Only the float() lines differ."""
    a = a.flatten()
    x_input = model.shape_input(x, x.shape, channel_first=True)
    y_pred = _class_pred_scalar(model.predict, x_input, y)

    pred_deltas, att_sums = [], []
    for _ in range(self.nr_runs):
        a_ix = np.random.choice(a.shape[0], self.subset_size, replace=False)
        # In 0.3.5, perturb_func_kwargs is a dict already containing perturb_baseline.
        x_perturbed = self.perturb_func(
            arr=x, indices=a_ix, indexed_axes=self.a_axes,
            **self.perturb_func_kwargs,
        )
        _fc_warn.warn_perturbation_caused_no_change(x=x, x_perturbed=x_perturbed)

        x_input = model.shape_input(x_perturbed, x.shape, channel_first=True)
        y_pred_perturb = _class_pred_scalar(model.predict, x_input, y)
        pred_deltas.append(float(y_pred - y_pred_perturb))
        att_sums.append(np.sum(a[a_ix]))

    return self.similarity_func(a=att_sums, b=pred_deltas)


FaithfulnessCorrelation.evaluate_instance = _patched_evaluate_instance


# (2) ssim in 0.3.5 doesn't pass data_range; modern scikit-image refuses
#     floating-point inputs without it.
def _patched_ssim(a, b, **kwargs):
    a_arr = np.asarray(a); b_arr = np.asarray(b)
    pts = np.concatenate([a_arr.ravel(), b_arr.ravel()]) \
        if a_arr.size and b_arr.size else np.array([0.0])
    data_range = float(pts.max() - pts.min())
    if data_range == 0.0:
        data_range = 1.0
    win_size = kwargs.pop("win_size", None)
    user_range = kwargs.pop("data_range", None)
    if user_range is not None:
        data_range = user_range
    import skimage.metrics
    return skimage.metrics.structural_similarity(
        im1=a_arr, im2=b_arr, win_size=win_size, data_range=data_range, **kwargs
    )


import quantus  # ensure module is imported
quantus.similarity_func.ssim = _patched_ssim
# 0.3.5 may not re-export the ssim from `quantus.functions` — be safe:
try:
    quantus.functions.similarity_func.ssim = _patched_ssim  # type: ignore[attr-defined]
except AttributeError:
    pass
# ─── End patches ─────────────────────────────────────────────────────────────────


# Enable GPU.
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# ──────────────────────────────────────────────────────────────────────────────
# Import OUR model + dataset helpers (reused from quant_test.py).
# ──────────────────────────────────────────────────────────────────────────────
# sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from quant_utils import (
    KneeNet,
    TiulpinWrapper,
    find_tiulpin_image,
    get_pair,
    load_tiulpin_batch,
    TIULPIN_DATA_ROOT,
    TIULPIN_MODEL_PATH,
    SAMPLE_ID,
    SAMPLE_SIDE,
    SAMPLE_KEY,
)

# Patch geometry / normalisation constants for Tiulpin dataset.
NR_CHANNELS = 1
IMG_SIZE = 128
NUM_CLASSES = 5


def safe_normalise_by_negative(a, normalise_axes=None):
    """
    Drop-in, crash-safe replacement for `quantus.normalise_func.normalise_by_negative`.

    The original quantus implementation internally does
    `warnings.filterwarnings("error")` and then calls `np.divide(..., where=...)`
    without `out=`, which raises a `UserWarning` ("'where' used without 'out'")
    on newer numpy versions. Quantus only catches `RuntimeWarning`, so that
    UserWarning propagates and crashes the script. This local helper reproduces
    the same normalisation semantics (positive values scaled by max, negative
    values scaled by |min|) without triggering that warning.
    """
    a = np.asarray(a, dtype=np.float64)
    a_max = a.max()
    a_min = a.min()
    out = np.zeros_like(a)
    if a_max > 0:
        pos_mask = a > 0
        out[pos_mask] = a[pos_mask] / a_max
    if a_min < 0:
        neg_mask = a < 0
        out[neg_mask] = a[neg_mask] / abs(a_min)
    return out



# ## 1) Preliminaries

# ### 1.1 Load datasets
#
# We load one patient/side sample (a "bag" of 16x16 grayscale patches) from our HDF5
# dataset. Each patch in the bag is treated as an independent sample for pixel-level XAI
# evaluation (mirrors the `MILWrapper` / `run_quantus_for_model` approach in quant_test.py).
#
# NOTE: our data has no segmentation masks, so `s_batch` (used for the "Localisation"
# metric in the original ImageNet example) is not available and that metric is dropped
# below.


# In[8]:


x_batch = load_tiulpin_batch(TIULPIN_DATA_ROOT, SAMPLE_ID, SAMPLE_SIDE)
x_batch = torch.from_numpy(x_batch).float().to(device)  # (2, 1, 128, 128)

print(f"Tiulpin patches loaded for sample '{SAMPLE_KEY}' (2 patches: lateral + medial, 128x128).")

# In[9]:


# Plot some inputs!
nr_images = min(5, len(x_batch))
fig, axes = plt.subplots(nrows=1, ncols=nr_images, figsize=(nr_images*3, int(nr_images*2/3)))
for i in range(nr_images):
    ax = axes[i] if nr_images > 1 else axes
    ax.imshow(x_batch[i, 0].cpu().numpy(), vmin=0.0, vmax=1.0, cmap="gray")
    ax.title.set_text(f"KL grade - {kl_true}")
    ax.axis("off")
plt.show()


# ### 1.2 Load our pre-trained MIL model
#
# In this example we load OUR pre-trained MIL KL-grading model (instead of MobileNet V3),
# wrapped with `MILWrapper` so it exposes a standard `forward(x) -> (B, num_classes)`
# classifier contract expected by Captum/Quantus (each patch becomes its own one-patch bag).


# In[10]:


def evaluate_model(model, data, device):
    """Evaluate accuracy of torch model."""
    model.eval()
    logits = torch.Tensor().to(device)
    targets = torch.LongTensor().to(device)

    with torch.no_grad():
        for images, _, labels in data:
            images, labels = images.to(device), labels.to(device)
            logits = torch.cat([logits, model(images)])
            targets = torch.cat([targets, labels])

    return np.mean(np.argmax(logits.cpu().numpy(), axis=1) == targets.cpu().numpy())

# Load our pre-trained Tiulpin KneeNet model, wrapped as a per-patch classifier.
kneenet = KneeNet(bw=32, drop=0.2).to(device)
if os.path.isfile(TIULPIN_MODEL_PATH):
    kneenet.load_state_dict(torch.load(TIULPIN_MODEL_PATH, map_location=device))
    print(f"[Tiulpin] Loaded weights from {TIULPIN_MODEL_PATH}")
else:
    print(f"[Tiulpin] WARNING: model file not found at '{TIULPIN_MODEL_PATH}'. "
          "Running with random weights (placeholder).")

model = TiulpinWrapper(kneenet)
model = model.to(device)
model.eval()

# Use the model's own predictions (per patch) as targets for the explanation methods,
# same convention as `run_quantus_for_model` in quant_test.py.
with torch.no_grad():
    y_batch = model(x_batch).argmax(dim=1)


# ### 1.3 Write own explainer functions to use with Quantus
#
# There exist multiple ways to generate explanations for neural network models e.g., using `captum` or `innvestigate` libraries. In this example, we rely completely customised explainer functions. All necessary source code is pasted below.


# In[11]:


def explainer_wrapper(**kwargs):
    """Wrapper for explainer functions."""
    if kwargs["method"] == "Saliency":
        return saliency_explainer(**kwargs)
    elif kwargs["method"] == "IntegratedGradients":
        return intgrad_explainer(**kwargs)
    elif kwargs["method"] == "FusionGrad":
        return fusiongrad_explainer(**kwargs)
    elif kwargs["method"] == "GradientShap":
        return gradshap_explainer(**kwargs)
    else:
        raise ValueError("Pick an explaination function that exists.")


def saliency_explainer(
    model, inputs, targets, abs=False, normalise=False, *args, **kwargs
) -> np.array:
    """Wrapper aorund captum's Saliency implementation."""

    gc.collect()
    torch.cuda.empty_cache()

    # Set model in evaluate mode.
    model.to(kwargs.get("device", None))
    model.eval()

    if not isinstance(inputs, torch.Tensor):
        inputs = (
            torch.Tensor(inputs)
            .reshape(
                -1,
                kwargs.get("nr_channels", NR_CHANNELS),
                kwargs.get("img_size", IMG_SIZE),
                kwargs.get("img_size", IMG_SIZE),
            )
            .to(kwargs.get("device", None))
        )
    if not isinstance(targets, torch.Tensor):
        targets = (
            torch.as_tensor(targets).long().to(kwargs.get("device", None))
        )  # inputs = inputs.reshape(-1, nr_channels, img_size, img_size)

    assert (
        len(np.shape(inputs)) == 4
    ), "Inputs should be shaped (nr_samples, nr_channels, img_size, img_size) e.g., (1, 1, 16, 16)."

    explanation = (
        Saliency(model)
        .attribute(inputs, targets, abs=abs)
        .sum(axis=1)
        .reshape(-1, kwargs.get("img_size", IMG_SIZE), kwargs.get("img_size", IMG_SIZE))
        .cpu()
        .data
    )

    gc.collect()
    torch.cuda.empty_cache()

    if normalise:
        explanation = safe_normalise_by_negative(explanation)

    if isinstance(explanation, torch.Tensor):
        if explanation.requires_grad:
            return explanation.cpu().detach().numpy()
        return explanation.cpu().numpy()

    return explanation


def intgrad_explainer(
    model, inputs, targets, abs=False, normalise=False, *args, **kwargs
) -> np.array:

    """Wrapper aorund captum's Integrated Gradients implementation."""

    gc.collect()
    torch.cuda.empty_cache()

    # Set model in evaluate mode.
    model.to(kwargs.get("device", None))
    model.eval()

    if not isinstance(inputs, torch.Tensor):
        inputs = (
            torch.Tensor(inputs)
            .reshape(
                -1,
                kwargs.get("nr_channels", NR_CHANNELS),
                kwargs.get("img_size", IMG_SIZE),
                kwargs.get("img_size", IMG_SIZE),
            )
            .to(kwargs.get("device", None))
        )
    if not isinstance(targets, torch.Tensor):
        targets = torch.as_tensor(targets).long().to(kwargs.get("device", None))

    assert (
        len(np.shape(inputs)) == 4
    ), "Inputs should be shaped (nr_samples, nr_channels, img_size, img_size) e.g., (1, 1, 16, 16)."

    explanation = (
        IntegratedGradients(model)
        .attribute(
            inputs=inputs,
            target=targets,
            baselines=torch.zeros_like(inputs),
            n_steps=10,
            method="riemann_trapezoid",
        )
        .sum(axis=1)
        .reshape(-1, kwargs.get("img_size", IMG_SIZE), kwargs.get("img_size", IMG_SIZE))
        .cpu()
        .data
    )

    gc.collect()
    torch.cuda.empty_cache()

    if normalise:
        explanation = safe_normalise_by_negative(explanation)

    if isinstance(explanation, torch.Tensor):
        if explanation.requires_grad:
            return explanation.cpu().detach().numpy()
        return explanation.cpu().numpy()

    return explanation


def gradshap_explainer(

    model, inputs, targets, abs=False, normalise=False, *args, **kwargs
) -> np.array:
    """Wrapper aorund captum's GradShap implementation."""

    gc.collect()
    torch.cuda.empty_cache()

    # Set model in evaluate mode.
    model.to(kwargs.get("device", None))
    model.eval()

    if not isinstance(inputs, torch.Tensor):
        inputs = (
            torch.Tensor(inputs)
            .reshape(
                -1,
                kwargs.get("nr_channels", NR_CHANNELS),
                kwargs.get("img_size", IMG_SIZE),
                kwargs.get("img_size", IMG_SIZE),
            )
            .to(kwargs.get("device", None))
        )

    if not isinstance(targets, torch.Tensor):
        targets = torch.as_tensor(targets).long().to(kwargs.get("device", None))

    assert (
        len(np.shape(inputs)) == 4
    ), "Inputs should be shaped (nr_samples, nr_channels, img_size, img_size) e.g., (1, 1, 16, 16)."

    baselines = torch.zeros_like(inputs).to(kwargs.get("device", None))
    explanation = (
        GradientShap(model)
        .attribute(inputs=inputs, target=targets, baselines=baselines)
        .sum(axis=1)
        .reshape(-1, kwargs.get("img_size", IMG_SIZE), kwargs.get("img_size", IMG_SIZE))
        .cpu()
        .data
    )

    gc.collect()
    torch.cuda.empty_cache()

    if normalise:
        explanation = safe_normalise_by_negative(explanation)

    if isinstance(explanation, torch.Tensor):
        if explanation.requires_grad:
            return explanation.cpu().detach().numpy()
        return explanation.cpu().numpy()

    return explanation

def fusiongrad_explainer(

    model, inputs, targets, abs=False, normalise=False, *args, **kwargs
) -> np.array:
    """Wrapper aorund captum's FusionGrad implementation."""

    std = kwargs.get("std", 0.5)
    mean = kwargs.get("mean", 1.0)
    n = kwargs.get("n", 10)
    m = kwargs.get("m", 10)
    sg_std = kwargs.get("sg_std", 0.5)
    sg_mean = kwargs.get("sg_mean", 0.0)
    posterior_mean = kwargs.get("posterior_mean", None)
    noise_type = kwargs.get("noise_type", "multiplicative")
    clip = kwargs.get("clip", False)

    def _sample(model, posterior_mean, std, distribution=None, noise_type="multiplicative"):
        """Implmentation to sample a model."""

        # Load model params.
        model.load_state_dict(posterior_mean)

        # If std is not zero, loop over each layer and add Gaussian noise.
        if not std == 0.0:
            with torch.no_grad():
                for layer in model.parameters():
                    if noise_type == "additive":
                        layer.add_(distribution.sample(layer.size()).to(layer.device))
                    elif noise_type == "multiplicative":
                        layer.mul_(distribution.sample(layer.size()).to(layer.device))
                    else:
                        print(
                            "Set NoiseGrad attribute 'noise_type' to either 'additive' or 'multiplicative' (str)."
                        )

        return model


    # Creates a normal (also called Gaussian) distribution.
    distribution = torch.distributions.normal.Normal(
        loc=torch.as_tensor(mean, dtype=torch.float),
        scale=torch.as_tensor(std, dtype=torch.float),
    )

    # Set model in evaluate mode.
    model.to(kwargs.get("device", None))
    model.eval()

    if not isinstance(inputs, torch.Tensor):
        inputs = (
            torch.Tensor(inputs)
            .reshape(
                -1,
                kwargs.get("nr_channels", NR_CHANNELS),
                kwargs.get("img_size", IMG_SIZE),
                kwargs.get("img_size", IMG_SIZE),
            )
            .to(kwargs.get("device", None))
        )
    if not isinstance(targets, torch.Tensor):
        targets = torch.as_tensor(targets).long().to(kwargs.get("device", None))

    assert (
        len(np.shape(inputs)) == 4
    ), "Inputs should be shaped (nr_samples, nr_channels, img_size, img_size) e.g., (1, 1, 16, 16)."

    if inputs.shape[0] > 1:
        explanation = torch.zeros(
            (
                n,
                m,
                inputs.shape[0],
                kwargs.get("img_size", IMG_SIZE),
                kwargs.get("img_size", IMG_SIZE),
            )
        )
    else:
        explanation = torch.zeros(
            (n, m, kwargs.get("img_size", IMG_SIZE), kwargs.get("img_size", IMG_SIZE))
        )

    for i in range(n):
        model = _sample(
            model=model,
            posterior_mean=posterior_mean,
            std=std,
            distribution=distribution,
            noise_type=noise_type,
        )
        for j in range(m):
            inputs_noisy = inputs + torch.randn_like(inputs) * sg_std + sg_mean
            if clip:
                inputs_noisy = torch.clip(inputs_noisy, min=0.0, max=1.0)

            explanation[i][j] = (
                Saliency(model)
                .attribute(inputs_noisy, targets, abs=abs)
                .sum(axis=1)
                .reshape(-1, kwargs.get("img_size", IMG_SIZE), kwargs.get("img_size", IMG_SIZE))
                .cpu()
                .data
            )

    explanation = explanation.mean(axis=(0, 1))

    gc.collect()
    torch.cuda.empty_cache()

    if normalise:
        explanation = safe_normalise_by_negative(explanation)

    if isinstance(explanation, torch.Tensor):
        if explanation.requires_grad:
            return explanation.cpu().detach().numpy()
        return explanation.cpu().numpy()

    return explanation


# ### 1.4 Generate explanations


# In[12]:


# Produce explanations and empty cache to to survive memory-wise.

# Saliency.
gc.collect()
torch.cuda.empty_cache()
a_batch_saliency = saliency_explainer(model=model.cpu(),
                                    inputs=x_batch,
                                    targets=y_batch,
                                    **{"device": device},
                                    )
# GradShap.
gc.collect()
torch.cuda.empty_cache()
a_batch_gradshap = gradshap_explainer(model=model.cpu(),
                                    inputs=x_batch,
                                    targets=y_batch,
                                    **{"device": device},
                                    )
# Integrated Gradients.
gc.collect()
torch.cuda.empty_cache()
a_batch_intgrad = intgrad_explainer(model=model.cpu(),
                                    inputs=x_batch,
                                    targets=y_batch,
                                    **{"device": device},
                                    )

# FusionGrad
gc.collect()
torch.cuda.empty_cache()
posterior_kneenet = KneeNet(bw=32, drop=0.2).to(device)
if os.path.isfile(TIULPIN_MODEL_PATH):
    posterior_kneenet.load_state_dict(torch.load(TIULPIN_MODEL_PATH, map_location=device))
posterior_model = TiulpinWrapper(posterior_kneenet).to(device)
posterior_mean = copy.deepcopy(posterior_model.state_dict())
a_batch_fusiongrad = fusiongrad_explainer(model=TiulpinWrapper(KneeNet(bw=32, drop=0.2)).to(device),
                                        inputs=x_batch,
                                        targets=y_batch,
                                        **{"posterior_mean": posterior_mean, "mean": 1.0, "std": 0.5,
                                            "sg_mean": 0.0, "sg_std": 0.5, "n": 25, "m": 25,
                                            "noise_type": "multiplicative", "device": device})

# Save explanations to file.
explanations = {
    "Saliency": a_batch_saliency,
    "GradientShap": a_batch_gradshap,
    "IntegratedGradients": a_batch_intgrad,
    "FusionGrad": a_batch_fusiongrad
}


# Visulise attributions given model and pairs of input-output.


# In[ ]:


index = min(10, len(x_batch) - 1)
fig, axes = plt.subplots(nrows=1, ncols=1+len(explanations), figsize=(15, 8))
axes[0].imshow(x_batch[index, 0].cpu().numpy(), cmap="gray", vmin=0.0, vmax=1.0)
axes[0].title.set_text(f"KL grade {y_batch[index].item()}")
axes[0].axis("off")
for i, (k, v) in enumerate(explanations.items()):
    axes[i+1].imshow(safe_normalise_by_negative(explanations[k][index].reshape(IMG_SIZE, IMG_SIZE)), cmap="seismic", vmin=-1.0, vmax=1.0)
    axes[i+1].title.set_text(f"{k}")
    axes[i+1].axis("off")



# ## 2) Quantification with Quantus
#
# In the following sections, we analyse the set of explanations under different perspectives:
#
# - Qualitative
# - Quantitative
# - Sensitivity


# In[14]:


# Plotting configs.
colours_order = ["#008080", "#FFA500", "#124E78", "#d62728"]
methods_order = ["Saliency (SA)", "Integrated\nGradients (IG)", "GradientShap (GS)", "FusionGrad (FG)"]

plt.rcParams['ytick.left'] = False
plt.rcParams['ytick.labelleft'] = False
plt.rcParams['xtick.bottom'] = False
plt.rcParams['xtick.labelbottom'] = False
include_titles = True


# ### 2.2 Qualitative analysis


# In[ ]:


# Plot explanations!
index = min(1, len(x_batch) - 1)
ncols = 1 + len(explanations)

fig, axes = plt.subplots(nrows=1, ncols=ncols, figsize=(15, int(ncols)*3))

for i in range(ncols):

    if i == 0:
        axes[0].imshow(x_batch[index, 0].cpu().numpy(), cmap="gray", vmin=0.0, vmax=1.0)
        if include_titles:
            axes[0].set_title(f"KL grade {y_batch[index].item()}", fontsize=14)
            axes[0].axis("off")

    else:

        xai = methods_order[i-1].split("(")[0].replace(" ", "").replace("\n", "")

        axes[i].imshow(safe_normalise_by_negative(explanations[xai][index].reshape(IMG_SIZE, IMG_SIZE)), cmap="seismic", vmin=-1.0, vmax=1.0)

        if include_titles:
            axes[i].set_title(f"{methods_order[i-1]}", fontsize=14)

        # Frame configs.
        axes[i].xaxis.set_visible([])
        axes[i].yaxis.set_visible([])
        axes[i].spines["top"].set_color(colours_order[i-1])
        axes[i].spines["bottom"].set_color(colours_order[i-1])
        axes[i].spines["left"].set_color(colours_order[i-1])
        axes[i].spines["right"].set_color(colours_order[i-1])
        axes[i].spines["top"].set_linewidth(5)
        axes[i].spines["bottom"].set_linewidth(5)
        axes[i].spines["left"].set_linewidth(5)
        axes[i].spines["right"].set_linewidth(5)

plt.show()


# From this visualisation, it is hard a decipher which explanation method may be preferred or most helpful in the task of explaining the KL grade.

# ### 2.2 Quantiative analysis
#
# Second, we use Quantus to be able to quantiatively assess the different explanation methods on various evaluation criteria.
#
# NOTE: the "Localisation" metric (RelevanceRankAccuracy) from the original ImageNet
# example required a segmentation mask (`s_batch`), which is not available for our
# dataset, so it has been dropped below.


# In[16]:


# Plotting specifics.
from matplotlib.patches import Circle, RegularPolygon
from matplotlib.path import Path
from matplotlib.projections.polar import PolarAxes
from matplotlib.projections import register_projection
from matplotlib.spines import Spine
from matplotlib.transforms import Affine2D


# In[17]:


# Source code: https://matplotlib.org/stable/gallery/specialty_plots/radar_chart.html.

def radar_factory(num_vars, frame='circle'):
    """Create a radar chart with `num_vars` axes.

    This function creates a RadarAxes projection and registers it.

    Parameters
    ----------
    num_vars : int
        Number of variables for radar chart.
    frame : {'circle' | 'polygon'}
        Shape of frame surrounding axes.
    """
    # calculate evenly-spaced axis angles
    theta = np.linspace(0, 2*np.pi, num_vars, endpoint=False)

    class RadarAxes(PolarAxes):

        name = 'radar'

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            # rotate plot such that the first axis is at the top
            self.set_theta_zero_location('N')

        def fill(self, *args, closed=True, **kwargs):
            """Override fill so that line is closed by default."""
            return super().fill(closed=closed, *args, **kwargs)

        def plot(self, *args, **kwargs):
            """Override plot so that line is closed by default."""
            lines = super().plot(*args, **kwargs)
            for line in lines:
                self._close_line(line)

        def _close_line(self, line):
            x, y = line.get_data()
            # FIXME: markers at x[0], y[0] get doubled-up
            if x[0] != x[-1]:
                x = np.concatenate((x, [x[0]]))
                y = np.concatenate((y, [y[0]]))
                line.set_data(x, y)

        def set_varlabels(self, labels, angles=None):
            self.set_thetagrids(angles=np.degrees(theta), labels=labels)

        def _gen_axes_patch(self):
            # The Axes patch must be centered at (0.5, 0.5) and of radius 0.5
            # in axes coordinates.
            if frame == 'circle':
                return Circle((0.5, 0.5), 0.5)
            elif frame == 'polygon':
                return RegularPolygon((0.5, 0.5), num_vars,
                                      radius=.5, edgecolor="k")
            else:
                raise ValueError("unknown value for 'frame': %s" % frame)

        def draw(self, renderer):
            """ Draw. If frame is polygon, make gridlines polygon-shaped."""
            if frame == 'polygon':
                gridlines = self.yaxis.get_gridlines()
                for gl in gridlines:
                    gl.get_path()._interpolation_steps = num_vars
            super().draw(renderer)


        def _gen_axes_spines(self):
            if frame == 'circle':
                return super()._gen_axes_spines()
            elif frame == 'polygon':
                # spine_type must be 'left'/'right'/'top'/'bottom'/'circle'.
                spine = Spine(axes=self,
                              spine_type='circle',
                              path=Path.unit_regular_polygon(num_vars))
                # unit_regular_polygon gives a polygon of radius 1 centered at
                # (0, 0) but we want a polygon of radius 0.5 centered at (0.5,
                # 0.5) in axes coordinates.
                spine.set_transform(Affine2D().scale(.5).translate(.5, .5)
                                    + self.transAxes)

                return {'polar': spine}
            else:
                raise ValueError("unknown value for 'frame': %s" % frame)

    register_projection(RadarAxes)
    return theta


# In[18]:


# Define XAI methods and metrics.
xai_methods = list(explanations.keys())
metrics = {
    "Robustness": quantus.AvgSensitivity(
        nr_samples=10,
        lower_bound=0.2,
        norm_numerator=quantus.norm_func.fro_norm,
        norm_denominator=quantus.norm_func.fro_norm,
        perturb_func=quantus.perturb_func.uniform_noise,  # ← ADD THIS LINE
        similarity_func=quantus.similarity_func.difference,
        abs=False,
        normalise=False,
        aggregate_func=np.mean,
        return_aggregate=True,
        disable_warnings=True,
        ),
        "Faithfulness": quantus.FaithfulnessCorrelation(
        nr_runs=10,
        subset_size=min(64, IMG_SIZE * IMG_SIZE),
        perturb_baseline="black",
        perturb_func=quantus.perturb_func.baseline_replacement_by_indices,
        similarity_func=quantus.similarity_func.correlation_pearson,
        abs=False,
        normalise=False,
        aggregate_func=np.mean,
        return_aggregate=True,
        disable_warnings=True,
    ),
    "Complexity": quantus.Sparseness(
        abs=True,
        normalise=False,
        aggregate_func=np.mean,
        return_aggregate=True,
        disable_warnings=True,
    ),
    "Randomisation": quantus.RandomLogit(
        num_classes=NUM_CLASSES,
        similarity_func=quantus.similarity_func.ssim,
        abs=True,
        normalise=False,
        aggregate_func=np.mean,
        return_aggregate=True,
        disable_warnings=True,
    ),
}


# In[19]:


# Run quantification analysis!
results = {method : {} for method in xai_methods}

for method in xai_methods:
    for metric, metric_func in metrics.items():

        print(f"Evaluating {metric} of {method} method.")
        gc.collect()
        torch.cuda.empty_cache()

        # Get scores and append results.
        scores = metric_func(
            model=TiulpinWrapper(KneeNet(bw=32, drop=0.2).to(device)).to(device),
            x_batch=x_batch.cpu().numpy(),   # ← numpy array — FIX
            y_batch=y_batch.cpu().numpy(),   # ← numpy array — FIX
            a_batch=None,
            device=device,
            explain_func=explainer_wrapper,
            explain_func_kwargs={
                "method": method,
                "posterior_mean": copy.deepcopy(
                    TiulpinWrapper(KneeNet(bw=32, drop=0.2).to(device))
                    .to(device)
                    .state_dict()
                ),
                "mean": 1.0,
                "std": 0.5,
                "sg_mean": 0.0,
                "sg_std": 0.5,
                "n": 25,
                "m": 25,
                "noise_type": "multiplicative",
                "device": device,
                "nr_channels": NR_CHANNELS,
                "img_size": IMG_SIZE,
            },
        )
        results[method][metric] = scores

        # Empty cache.
        gc.collect()
        torch.cuda.empty_cache()


# In[20]:


# Postprocessing of scores: to get how the different explanation methods rank across criteria.
results_agg = {}
for method in xai_methods:
    results_agg[method] = {}
    for metric, metric_func in metrics.items():
        results_agg[method][metric] = np.mean(results[method][metric])

df = pd.DataFrame.from_dict(results_agg)
df = df.T.abs()

# Take inverse ranking for Robustness, since lower is better.
df_normalised = df.loc[:, df.columns != 'Robustness'].apply(lambda x: x / x.max())
df_normalised["Robustness"] = df["Robustness"].min()/df["Robustness"].values
df_normalised_rank = df_normalised.rank()
df_normalised_rank


# In[21]:


# Plotting configs.
sns.set_theme(font_scale=1.8)
plt.style.use('seaborn-v0_8-white')
plt.rcParams['ytick.labelleft'] = True
plt.rcParams['xtick.labelbottom'] = True

include_titles = True
include_legend = True


# In[22]:


import seaborn as sns
sns.set_theme()


# In[23]:


# Make spyder graph!
data = [df_normalised_rank.columns.values, (df_normalised_rank.to_numpy())]
theta = radar_factory(len(data[0]), frame='polygon')
spoke_labels = data.pop(0)

fig, ax = plt.subplots(figsize=(11, 11), subplot_kw=dict(projection='radar'))
fig.subplots_adjust(top=0.85, bottom=0.05)
for i, (d, method) in enumerate(zip(data[0], xai_methods)):
    line = ax.plot(theta, d, label=method, color=colours_order[i], linewidth=5.0)
    ax.fill(theta, d, alpha=0.15)

# Set lables.
if include_titles:
    ax.set_varlabels(labels=['Faithfulness', '\nComplexity', '\nRandomisation', 'Robustness'])
else:
    ax.set_varlabels(labels=[])

ax.set_rgrids(np.arange(0, df_normalised_rank.values.max() + 0.5), labels=[])

# Set a title.
ax.set_title("Quantus: Summary of Explainer Quantification",  position=(0.5, 1.1), ha='center', fontsize=15)

# Put a legend to the right of the current axis.
if include_legend:
    ax.legend(loc='upper left', bbox_to_anchor=(1, 0.5))

plt.tight_layout()


# ### 2.3 Sensitivity analysis
#
# Third, we will investigate how much different parameters influence the evaluation outcome, i.e., how different explanations methods rank.
#
# We use Faithfulness Correlation by Bhatt et al., 2020 for this example.


# In[24]:


# Let's list the default parameters of the metric.
quantus.FaithfulnessCorrelation().get_params


# In[25]:


# Define some parameter settings to evaluate.
# NOTE: subset sizes are scaled down from the original ImageNet example (224x224 images)
# to fit our 16x16 patches (256 pixels total).
baseline_strategies = ["mean", "uniform"]
subset_sizes = np.array([4, 32, 128])
sim_funcs = {"pearson": quantus.similarity_func.correlation_pearson, "spearman": quantus.similarity_func.correlation_spearman}

result = {
    "Faithfulness score": [],
    "Method": [],
    "Similarity function": [],
    "Baseline strategy": [],
    "Subset size": [],
}


# In[26]:


# Score explanations!
for b in baseline_strategies:
    for s in subset_sizes:
        for method, attr in explanations.items():
            for sim, sim_func in sim_funcs.items():
                metric = quantus.FaithfulnessCorrelation(abs=True,
                                                         normalise=True,
                                                         return_aggregate=True,
                                                         disable_warnings=True,
                                                         aggregate_func=np.mean,
                                                         normalise_func=safe_normalise_by_negative,
                                                         nr_runs=10,

                                                         perturb_baseline=b,
                                                         perturb_func=quantus.perturb_func.baseline_replacement_by_indices,
                                                         similarity_func=sim_func,
                                                         subset_size=int(s))
                score = metric(model=model.to(device), x_batch=x_batch.cpu().numpy(), y_batch=y_batch.cpu().numpy(), a_batch=attr, device=device)
                result["Method"].append(method)
                result["Baseline strategy"].append(b.capitalize())
                result["Subset size"].append(s)
                result["Faithfulness score"].append(score[0])
                result["Similarity function"].append(sim)

df = pd.DataFrame(result)
df.head()


# In[27]:


# Group by the ranking.
df["Rank"] = df.groupby(['Baseline strategy', 'Subset size', 'Similarity function'])["Faithfulness score"].rank()

# Smaller adjustments.
df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
df.columns = map(lambda x: str(x).capitalize(), df.columns)
df.head()


# In[28]:


# Group by rank.
df_view = df.groupby(["Method"])["Rank"].value_counts(normalize=True).mul(100).reset_index(name='Percentage').round(2)

df_view = pd.concat(
    [df_view, pd.DataFrame([{'Method': 'Method A', 'Rank': 1.0, 'Percentage': 100}])],
    ignore_index=True,
)
df_view = pd.concat(
    [df_view, pd.DataFrame([{'Method': 'Method B', 'Rank': 2.0, 'Percentage': 100}])],
    ignore_index=True,
)
df_view = pd.concat(
    [df_view, pd.DataFrame([{'Method': 'Method C', 'Rank': 3.0, 'Percentage': 100}])],
    ignore_index=True,
)
df_view = pd.concat(
    [df_view, pd.DataFrame([{'Method': 'Method D', 'Rank': 4.0, 'Percentage': 100}])],
    ignore_index=True,
)

# Reorder the methods for plotting purporses.
df_view_ordered = pd.DataFrame(columns=["Method", "Rank", "Percentage"])

df_view_ordered = pd.concat(
    [df_view_ordered, pd.DataFrame([{'Method': 'Method A', 'Rank': 1.0, 'Percentage': 100}])],
    ignore_index=True,
)
df_view_ordered = pd.concat(
    [df_view_ordered, pd.DataFrame([{'Method': 'Method B', 'Rank': 2.0, 'Percentage': 100}])],
    ignore_index=True,
)
df_view_ordered = pd.concat(
    [df_view_ordered, pd.DataFrame([{'Method': 'Method C', 'Rank': 3.0, 'Percentage': 100}])],
    ignore_index=True,
)
df_view_ordered = pd.concat(
    [df_view_ordered, pd.DataFrame([{'Method': 'Method D', 'Rank': 4.0, 'Percentage': 100}])],
    ignore_index=True,
)
df_view_ordered = pd.concat([df_view_ordered, df_view.loc[df_view["Method"] == 'Saliency']], ignore_index=True)
df_view_ordered = pd.concat([df_view_ordered, df_view.loc[df_view["Method"] == 'GradientShap']], ignore_index=True)
df_view_ordered = pd.concat([df_view_ordered, df_view.loc[df_view["Method"] == 'IntegratedGradients']], ignore_index=True)
df_view_ordered = pd.concat([df_view_ordered, df_view.loc[df_view["Method"] == 'FusionGrad']], ignore_index=True)

df_view_ordered


# In[29]:


# Plot results!
fig, ax = plt.subplots(figsize=(6.5, 5))

ax = sns.histplot(x='Method', hue='Rank', weights='Percentage',
                  multiple='stack', data=df_view_ordered,
                  shrink=0.6, palette="colorblind", legend=False)

ax.spines["right"].set_visible(False)
ax.spines['top'].set_visible(False)
ax.tick_params(axis='both', which='major', labelsize=16)
ax.set_ylabel('Frequency of rank', fontsize=15)
ax.set_xlabel('')

xticklabels = ["A", "B", "C", "D", "SAL", "GS", "IG", "FG"]
ax.set_xticks(range(len(xticklabels)))
ax.set_xticklabels(xticklabels)

import matplotlib.patches as mpatches
rank_labels = ['1st', '2nd', '3rd', '4th']
colors = sns.color_palette("colorblind", n_colors=4)
handles = [mpatches.Patch(color=colors[i], label=rank_labels[i])
           for i in range(len(rank_labels))]
ax.legend(handles=handles, loc='upper center',
          bbox_to_anchor=(0.5, 1.1), ncol=4,
          fancybox=True, shadow=False)

plt.axvline(x=3.5, ymax=0.95, color='black', linestyle='-')
plt.tight_layout()
plt.show()


# Contrary to intution where ranking is consistent over different metric parameterisations, the ranking significantly differ in the different experimental settings.


# ## 2.4 Saliency / Attention overlay on the FULL knee DICOM
#
# The Tiulpin 2018 model uses a Siamese architecture with two 128×128
# patches (lateral and medial) cropped from the single-knee region of
# the full bilateral X-ray. We paste the two saliency maps back onto
# the original DICOM at the correct crop positions from get_pair().

# In[30]:


import pathlib
import pydicom
from PIL import Image

DICOM_DIR = "sample_data/OAI"
LANDMARKS_NPZ = "./id_shapes_LR_V00.npz"


def process_xray_image(img, cut_min=5, cut_max=99, multiplier=255):
    """
    Global contrast normalisation (Tiulpin et al. 2018 style).
    Clips to [cut_min, cut_max] percentiles, then rescales to [0, multiplier].
    """
    img = img.copy().astype(np.float64)
    lim1, lim2 = np.percentile(img, [cut_min, cut_max])
    img[img < lim1] = lim1
    img[img > lim2] = lim2
    img -= lim1
    denom = img.max()
    if denom > 0:
        img /= denom
    img *= multiplier
    return img


def load_dicom_image(patient_id, dicom_dir=DICOM_DIR):
    """
    Load and contrast-normalise the full bilateral DICOM for *patient_id*.
    Returns a 2D float array, or a blank placeholder image if not found.
    """
    fpath = os.path.join(dicom_dir, f"{patient_id}.dcm")
    if not os.path.isfile(fpath):
        print(f"[Saliency] WARNING: DICOM not found at '{fpath}'. "
              "Using a blank 4320x3560 placeholder image.")
        return np.zeros((4320, 3560), dtype=np.float64)

    dicom_data = pydicom.dcmread(fpath)
    image = dicom_data.pixel_array.astype(np.float64)
    image = process_xray_image(image, 5, 99, 65535)
    image = image.reshape((dicom_data.Rows, dicom_data.Columns))
    return image


def load_landmarks_local(patient_id, npz_path=LANDMARKS_NPZ):
    """
    Returns (shapes_L, shapes_R) landmark arrays (each (N_pts, 2)) for
    *patient_id*, or (None, None) if the landmarks file/patient is missing.
    """
    if not os.path.isfile(npz_path):
        print(f"[Saliency] WARNING: landmarks file not found at '{npz_path}'.")
        return None, None

    data = np.load(npz_path)
    patient_ids = np.asarray(data["id"])
    matches = np.where(patient_ids == patient_id)[0]
    if matches.size == 0:
        print(f"[Saliency] WARNING: patient '{patient_id}' not found in landmarks file.")
        return None, None

    idx = matches.item()
    return data["shapes_L"][idx], data["shapes_R"][idx]


def create_reds_alpha_cmap():
    """Reds colormap where low values are fully transparent (for overlays)."""
    from matplotlib.colors import LinearSegmentedColormap
    ncolors = 256
    base = plt.get_cmap("Reds")(np.arange(ncolors))
    v = np.arange(ncolors) / (ncolors - 1)
    alpha = np.where(v >= 0.5, 1.0, 2 * v)
    base[:, -1] = alpha
    return LinearSegmentedColormap.from_list("Reds_alpha", base)


def _resize_map(arr, size_hw):
    """Resize a 2D array to (H, W) = size_hw, using cv2 if available else PIL."""
    h, w = size_hw
    if h <= 0 or w <= 0:
        return None
    try:
        import cv2
        return cv2.resize(arr.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    except ImportError:
        img = Image.fromarray(arr.astype(np.float32), mode="F")
        img = img.resize((w, h), Image.BILINEAR)
        return np.array(img)


def _smooth(canvas, sigma):
    try:
        from scipy.ndimage import gaussian_filter
        return gaussian_filter(canvas, sigma=sigma)
    except ImportError:
        return canvas


def _to_2d_map(sal_map):
    """Collapse a (C,H,W) or (H,W) attribution map to a single 2D array via abs."""
    sal_map = np.asarray(sal_map)
    if sal_map.ndim == 3:
        return np.mean(np.abs(sal_map), axis=0)
    return np.abs(sal_map)


def _save_overlay(base_img, canvas, cmap, alpha, save_path, title, bbox=None):
    """Blend `canvas` (already min-max normalised) over `base_img` and save to disk."""
    fig, ax = plt.subplots(figsize=(12, 14))
    ax.imshow(base_img, cmap="gray")
    if canvas is not None:
        ax.imshow(canvas, cmap=cmap, alpha=alpha)
    if bbox is not None:
        (x0, y0), (x1, y1) = bbox
        ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0,
                                    edgecolor="cyan", facecolor="none", linewidth=2))
    ax.axis("off")
    ax.set_title(title, fontsize=14)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saliency] Saved: {os.path.abspath(save_path)}")


def visualize_saliency_tiulpin_on_dicom(patient_id, side, saliency_l, saliency_m,
                                         save_path, title):
    """
    Paste the Tiulpin medial/lateral 128x128 Saliency maps back onto the
    original bilateral DICOM.

    The region Tiulpin "sees" is obtained by first cropping the full DICOM to
    the target knee side using the landmark bounding box (with padding), then
    reproducing get_pair()'s geometry on that crop.

    Parameters
    ----------
    saliency_l : np.ndarray (H,W) – Saliency map for the lateral patch.
    saliency_m : np.ndarray (H,W) – Saliency map for the medial patch,
                 as produced directly by the model on the flipped patch; this
                 function un-flips it back before pasting.
    """
    base_img = load_dicom_image(patient_id)
    shapes_L, shapes_R = load_landmarks_local(patient_id)

    if shapes_L is None:
        print("[Saliency] Landmarks unavailable; saving raw DICOM only.")
        _save_overlay(base_img, None, None, 0, save_path,
                      f"{title} – {patient_id}_{side} (no landmarks)")
        return

    shapes = shapes_L if side.upper() == "L" else shapes_R

    # ---- 1. Crop to the target knee side using the landmark bounding box ----
    padding = 200  # ~2 patch-widths of context
    min_xy = shapes.min(axis=0)
    max_xy = shapes.max(axis=0)
    cx0 = max(0, int(min_xy[0] - padding))
    cy0 = max(0, int(min_xy[1] - padding))
    cx1 = min(base_img.shape[1], int(max_xy[0] + padding))
    cy1 = min(base_img.shape[0], int(max_xy[1] + padding))

    crop = base_img[cy0:cy1, cx0:cx1]
    if crop.shape[0] == 0 or crop.shape[1] == 0:
        print("[Saliency] WARNING: empty crop region; saving raw DICOM only.")
        _save_overlay(base_img, None, None, 0, save_path,
                      f"{title} – {patient_id}_{side} (empty crop)")
        return

    # ---- 2. Reproduce get_pair() geometry on the crop ----
    s = crop.shape[1]              # crop width
    pad = int(np.floor(s / 3))
    ps = 128
    l_box = (0, pad, ps, pad + ps)            # lateral patch box within crop
    m_box = (s - ps, pad, s, pad + ps)        # medial patch box within crop (pre-flip)

    canvas = np.zeros_like(base_img, dtype=np.float64)

    def _paste(sal_map, box, flip):
        sal_map = _to_2d_map(sal_map)
        if flip:
            sal_map = np.fliplr(sal_map)
        x0b, y0b, x1b, y1b = box
        ax0, ay0 = cx0 + x0b, cy0 + y0b
        ax1, ay1 = cx0 + x1b, cy0 + y1b
        ax0c, ax1c = max(0, ax0), min(base_img.shape[1], ax1)
        ay0c, ay1c = max(0, ay0), min(base_img.shape[0], ay1)
        if ax1c <= ax0c or ay1c <= ay0c:
            return
        resized = _resize_map(sal_map, (ay1 - ay0, ax1 - ax0))
        if resized is None:
            return
        h_slice = resized[(ay0c - ay0):(ay1c - ay0), (ax0c - ax0):(ax1c - ax0)]
        canvas[ay0c:ay1c, ax0c:ax1c] += h_slice

    _paste(saliency_l, l_box, flip=False)
    _paste(saliency_m, m_box, flip=True)   # medial patch was flipped by get_pair()

    c_min, c_max = canvas.min(), canvas.max()
    canvas_norm = (canvas - c_min) / (c_max - c_min) if c_max > c_min else canvas
    canvas_norm = _smooth(canvas_norm, sigma=8)

    cmap = create_reds_alpha_cmap()
    bbox = ((cx0, cy0), (cx1, cy1))
    _save_overlay(base_img, canvas_norm, cmap, 0.8, save_path,
                  f"{title} – {patient_id}_{side}", bbox=bbox)


# In[31]:


# Generate full-knee DICOM overlays for every XAI method using Tiulpin-style
# pasting (2 patches: lateral + medial 128x128).
patient_id_val = str.split(SAMPLE_KEY, "_")[0]
patient_side   = str.split(SAMPLE_KEY, "_")[1]

saliency_overlay_dir = pathlib.Path("saliency_overlays_tiulpin")
saliency_overlay_dir.mkdir(exist_ok=True)

for method_name, attr_maps in explanations.items():
    # attr_maps shape: (2, 128, 128) — lateral at index 0, medial at index 1
    out_path = str(saliency_overlay_dir / f"saliency_on_dicom_tiulpin_{method_name}.png")
    print(f"\n[Saliency Overlay Tiulpin] Generating full-knee overlay for: {method_name} ...")
    try:
        visualize_saliency_tiulpin_on_dicom(
            patient_id  = patient_id_val,
            side        = patient_side,
            saliency_l  = attr_maps[0],   # lateral patch saliency (128, 128)
            saliency_m  = attr_maps[1],   # medial patch saliency (128, 128)
            save_path   = out_path,
            title       = f"Tiulpin {method_name} Saliency",
        )
    except Exception as e:
        print(f"[Saliency Overlay Tiulpin] WARNING: '{method_name}' overlay failed: {e}")

print(f"\n[Done] Tiulpin saliency overlays saved to: {os.path.abspath(str(saliency_overlay_dir))}")

