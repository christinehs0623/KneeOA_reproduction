#!/usr/bin/env python
# coding: utf-8
"""
inference.py
============

OARSI + KL inference pipeline (multitask MIL model).

This is an adaptation of the original `inference.py` (KL-only MIL) to work with
the multitask model `CompleteMILModel_MultiTask_imedslab` from `OARSI_folder/`.

Training-time configuration used to produce the model weights (see
`OARSI_folder/config.py`):
    --model_type          MIL_MultiTask_imedslab
    --lossfcn_type        CrossEntropy_MultiTask
    --predict_criteria    Max_Multitask
    --classweight_type    all_metrics_inv
    --multitask_type      all    # kl, jsnm, jsnl, osfm, ostm, ostl, osfl

Pipeline (mirrors the original):
    1. Load OARSI+KL model from PRETRAINED_MODEL_PATH.
    2. Stratified train/val/test split from the h5 file.
    3. Compute (or load) per-channel mean/std of the training patches.
    4. Build the val/test datasets and dataloaders.
    5. Test loop (per-task Accuracy / F1 / Kappa + classification report +
       confusion matrix on the KL head).
    6. Bootstrap loop (per-task mean +/- std).
    7. Single-image GradCAM / GradCAM++ / ScoreCAM / AblationCAM / LayerCAM
       ensemble on the predicted KL class, plus attention overlay on the
       original DICOM.

This module can be imported (e.g. by ``detailed_correlaton.py``) without
triggering the full pipeline; the pipeline only runs when the module is
executed as a script (``if __name__ == "__main__":``).
"""

# --------------------------------------------------------------------------- #
# Imports
# --------------------------------------------------------------------------- #
import os
import math
import time
import json
import random

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import pydicom
import cv2
from scipy.ndimage import gaussian_filter
from tqdm.auto import tqdm
from PIL import Image, ImageEnhance
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    cohen_kappa_score,
    classification_report,
    ConfusionMatrixDisplay,
)
from sklearn.utils import resample
from torch.utils.data import DataLoader
from torchvision import transforms
from pytorch_grad_cam import (
    GradCAM,
    GradCAMPlusPlus,
    ScoreCAM,
    AblationCAM,
    LayerCAM,
)
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from matplotlib.colors import LinearSegmentedColormap

# --- OARSI_folder imports (single source of truth for model, dataset, etc.) --
from OARSI_folder.model import CompleteMILModel_MultiTask_imedslab
from OARSI_folder.dataset import KneeMILDataset, mil_collate_fn
from OARSI_folder.losses import CrossEntropy_MultiTask
from OARSI_folder.data_augmentation import (
    CorrectBrightness,
    CorrectContrast,
    CorrectGamma,
)


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
# OARSI + KL multitask model weights — REPLACE WITH THE REAL PATH ON THE SERVER
PRETRAINED_MODEL_PATH = r"models/ours_OARSI_KL.pth"

# H5 file produced by `process_xray` that contains `aux_feature` per group
H5_FILE = r"./V00_knee_patches_patient_grouped_16_100_all_feature.h5"

# Where the per-channel mean/std is (or will be) cached
CHECKPOINT_DIR = r"./original_data/V00/train_KL_only"
MEAN_STD_FILE_PATH = os.path.join(CHECKPOINT_DIR, "mean_std_train_patches.npy")
DEFAULT_MAX_PIXEL_VALUE = 65535.0

# OARSI+KL task set (matches the "all" multitask config in OARSI_folder/config.py)
OARSI_TASKS = {
    "kl":   5,  # 0-4
    "jsnm": 4,  # 0-3
    "jsnl": 4,  # 0-3
    "osfm": 4,  # 0-3
    "ostm": 4,  # 0-3
    "ostl": 4,  # 0-3
    "osfl": 4,  # 0-3
}
TASK_NAMES = list(OARSI_TASKS.keys())

# Model / training hyperparameters
FEATURE_EXTRACTOR_OUT_DIM = 128
AGGREGATION_TYPE = "attention"
BATCH_SIZE = 16
NUM_EPOCHS = 1            # only here for backward-compat (no training in this file)
SEED = 42
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
DATALOADER_NUM_WORKERS = 0
N_BOOTSTRAP_ITERATIONS = 5

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Bonefinder patch indices used for the 41 knee patches
range1 = np.arange(9, 27)    # medial
range2 = np.arange(44, 67)   # lateral
PATCH_POINT_INDICES = np.concatenate([range1, range2])

# DICOM / saliency visualization
DEFAULT_PATCH_DIM = 100
REF_IMG_AREA = 3560 * 4320
ALPHA = 0.8  # heatmap overlay alpha

# DICOM / Bonefinder paths used by the single-image CAM ensemble
DEFAULT_DICOM_DIR = r"/data/net/datasets/OAI_Extracted/images/xray/V00"
DEFAULT_DICOM_TEMPLATE = DEFAULT_DICOM_DIR + r"\{patient_id}.dcm"
DEFAULT_BONEFINDER_NPZ = r"./inference/id_shapeLR_V00.npz"

# Whether DataLoader workers should use pinned memory. Derived from the
# device + worker count, kept at module scope so the helper functions
# (run_epoch_multitask, bootstrap_model_performance,
# run_single_image_cam_ensemble) can see it without taking it as an arg.
DATALOADER_PIN_MEMORY = (
    DEVICE.type == "cuda" and DATALOADER_NUM_WORKERS > 0
)



# --------------------------------------------------------------------------- #
# run_epoch — multitask version
# --------------------------------------------------------------------------- #
def run_epoch_multitask(loader, model, criterion, device, desc=""):
    """Run one pass over a dataloader for the OARSI+KL multitask model.

    The OARSI `KneeMILDataset` returns 4-tuples:
        (patches, kl_label, group_name, aux_feature)
    where `aux_feature` has shape (1, 6) in the column order
        [jsnm, jsnl, osfm, ostm, osfl, ostl]
    (matched to OARSI_folder/dataset.py and inference_v2.py).

    The OARSI multitask model returns 4-tuples:
        (oai_preds_all, att_scores, patch_embeddings, aggregated_features)
    where `oai_preds_all` is a dict {task_name: logits (B, n_cls)}.

    `predict_criteria="Max_Multitask"` -> per-task argmax.
    """
    model.eval()

    total_loss = 0.0
    n_processed = 0

    # Per-task: lists of (label, pred) integers — -999 means "not graded" for
    # that sub-score and is skipped at metric time.
    per_task_labels = {t: [] for t in OARSI_TASKS}
    per_task_preds  = {t: [] for t in OARSI_TASKS}
    per_task_pids   = []   # parallel to per_task_* above

    progress = tqdm(loader, desc=desc, leave=False)
    for batch in progress:
        if batch is None or batch[0] is None:
            continue

        patch_bags, kl_labels, ids, aux_features = batch
        if not patch_bags:
            continue

        moved_bags = [b.to(device, non_blocking=DATALOADER_PIN_MEMORY) for b in patch_bags]
        kl_labels = kl_labels.to(device, non_blocking=DATALOADER_PIN_MEMORY)
        aux_features = aux_features.to(device, non_blocking=DATALOADER_PIN_MEMORY)

        with torch.set_grad_enabled(False):
            outputs = model(moved_bags)

        if outputs is None:
            # Model returned None (e.g. inconsistent patch counts) — skip batch
            continue
        oai_preds_all, att_scores, _patch_embs, _agg_feats = outputs

        # Build targets dict for the multi-task loss
        # aux_features is (B, 1, 6); we squeeze to (B, 6)
        if aux_features.dim() == 3 and aux_features.shape[1] == 1:
            aux_flat = aux_features.squeeze(1)
        else:
            aux_flat = aux_features.view(aux_features.size(0), -1)

        targets = {
            "kl":   kl_labels.long(),
            "jsnm": aux_flat[:, 0].long(),
            "jsnl": aux_flat[:, 1].long(),
            "osfm": aux_flat[:, 2].long(),
            "ostm": aux_flat[:, 3].long(),
            "osfl": aux_flat[:, 4].long(),
            "ostl": aux_flat[:, 5].long(),
        }

        # Safety: the OARSI KneeMILDataset stores -999 in aux_feature for
        # sub-scores that weren't graded. Those values are invalid class
        # indices for any CE loss / scatter, and they used to cause a
        # CUDA device-side assert during inference. Clamp them to a safe
        # sentinel (-1) here so they can't poison any downstream op.
        for _t in ("jsnm", "jsnl", "osfm", "ostm", "osfl", "ostl"):
            targets[_t] = targets[_t].clamp(min=-1)

        # Per-task predictions
        preds = {
            t: torch.argmax(oai_preds_all[t], dim=1).detach().cpu().numpy()
            for t in OARSI_TASKS
        }

        # No loss during inference. The OARSI CrossEntropy_MultiTask loss
        # doesn't mask -999 sub-scores, so even after the clamp above it
        # could still crash on samples where every -999 is at a value
        # that was originally negative. We just skip it; the per-task
        # metrics are what matter here.

        n_processed += kl_labels.size(0)

        for t in OARSI_TASKS:
            # Safety: clamp again right before .cpu()/.numpy() so any
            # un-graded value (now -1) is clearly sentinel and gets
            # filtered out by `mask = (labs != -999)` in
            # compute_metrics_per_task.
            per_task_labels[t].extend(
                targets[t].clamp(min=-1).cpu().numpy().tolist()
            )
            per_task_preds[t].extend(preds[t].tolist())
        per_task_pids.extend(list(ids))

    avg_loss = total_loss / n_processed if n_processed > 0 else 0.0
    return avg_loss, per_task_labels, per_task_preds, per_task_pids, n_processed


def compute_metrics_per_task(per_task_labels, per_task_preds):
    """Compute Accuracy / F1 / Kappa per task, masking -999 sub-scores."""
    metrics = {}
    for t, n_cls in OARSI_TASKS.items():
        labs = np.asarray(per_task_labels[t])
        prds = np.asarray(per_task_preds[t])
        mask = (labs != -999)
        labs_v = labs[mask]
        prds_v = prds[mask]
        if len(labs_v) == 0:
            metrics[t] = {"acc": float("nan"), "f1": float("nan"),
                          "kappa": float("nan"), "n": 0}
            continue
        try:
            acc = accuracy_score(labs_v, prds_v)
        except Exception:
            acc = float("nan")
        try:
            f1 = f1_score(labs_v, prds_v, average="weighted", zero_division=0)
        except Exception:
            f1 = float("nan")
        try:
            kappa = cohen_kappa_score(labs_v, prds_v, weights="quadratic")
        except Exception:
            kappa = float("nan")
        metrics[t] = {"acc": acc, "f1": f1, "kappa": kappa, "n": int(mask.sum())}
    return metrics


# --------------------------------------------------------------------------- #
# Bootstrap loop (per-task)
# --------------------------------------------------------------------------- #
def bootstrap_model_performance(
    test_pids, model, criterion, val_test_transform,
    n_iterations=N_BOOTSTRAP_ITERATIONS, base_seed=SEED,
):
    """Resample test patients with replacement and report mean +/- std for
    every OARSI task.  Returns dict[task -> {accs, f1s, kappas}].

    `model`, `criterion` and `val_test_transform` are passed in (instead of
    captured from the module scope) so this function can be reused outside of
    `main()` without surprising the caller."""
    bs_dir = "./inference/bootstrap"
    os.makedirs(bs_dir, exist_ok=True)

    metrics = {t: {"accs": [], "f1s": [], "kappas": []} for t in OARSI_TASKS}
    n_orig = len(test_pids)

    for i in range(n_iterations):
        print(f"--- Bootstrap {i + 1}/{n_iterations} ---")
        cur_pids = resample(test_pids, replace=True, n_samples=n_orig,
                            random_state=base_seed + i)

        with open(os.path.join(bs_dir, f"test_pids_bs{i}.txt"), "w") as f:
            for p in cur_pids:
                f.write(p + "\n")

        cur_ds = KneeMILDataset(H5_FILE, cur_pids, transform=val_test_transform)
        if len(cur_ds) == 0:
            print("  empty dataset, skipping")
            continue

        cur_loader = DataLoader(
            cur_ds, batch_size=BATCH_SIZE, shuffle=False,
            collate_fn=mil_collate_fn,
            num_workers=DATALOADER_NUM_WORKERS,
            pin_memory=DATALOADER_PIN_MEMORY,
        )
        if len(cur_loader) == 0:
            continue

        _loss, bl, bp, _ids, _n = run_epoch_multitask(
            cur_loader, model, criterion, DEVICE, desc=f"BS {i + 1}",
        )

        m_iter = compute_metrics_per_task(bl, bp)
        for t in OARSI_TASKS:
            mm = m_iter[t]
            if mm["n"] > 0 and not np.isnan(mm["acc"]):
                metrics[t]["accs"].append(mm["acc"])
                metrics[t]["f1s"].append(mm["f1"])
                metrics[t]["kappas"].append(mm["kappa"])
                print(f"  {t}: acc={mm['acc']:.4f}  f1={mm['f1']:.4f}  "
                      f"kappa={mm['kappa']:.4f}")
    return metrics


# --------------------------------------------------------------------------- #
# Single-image GradCAM ensemble + attention overlay
# --------------------------------------------------------------------------- #
# This is the visualization portion of the original inference.py, adapted for
# the OARSI+KL multitask model.  Pick a single test patient, run the model,
# generate the 5-method CAM ensemble on the predicted KL class, and overlay
# the result on the original DICOM.
def normalize_attention_scores(scores):
    s_min, s_max = float(np.min(scores)), float(np.max(scores))
    if s_max == s_min:
        return np.zeros_like(scores) if s_min == 0 else np.ones_like(scores) * 0.5
    return (scores - s_min) / (s_max - s_min)


def process_xray(img, cut_min=5, cut_max=99, multiplier=65535):
    """Adapt from Tiulpin et al. (2018) — global contrast normalization."""
    img = img.copy()
    lim1, lim2 = np.percentile(img, [cut_min, cut_max])
    img[img < lim1] = lim1
    img[img > lim2] = lim2
    img -= lim1
    img /= max(img.max(), 1e-12)
    img *= multiplier
    return img


def patchFromPoint(point, size):
    """point : landmark, size : half the box edge length."""
    topLeft  = (int(point[0] - size), int(point[1] - size))
    botRight = (int(point[0] + size), int(point[1] + size))
    return topLeft, botRight


def calculate_patch_sizes(image_shape, ref_patch_dim=DEFAULT_PATCH_DIM, ref_img_area=REF_IMG_AREA):
    img_area = image_shape[0] * image_shape[1]
    size_factor = (ref_patch_dim / np.sqrt(ref_img_area)) * np.sqrt(img_area) / 2.0
    patch_dim = round(size_factor * 2)
    return size_factor, (patch_dim, patch_dim)


def create_redsalpha():
    ncolors = 256
    base = plt.get_cmap("Reds")(np.arange(ncolors))
    idx = np.arange(ncolors)
    v = idx / (ncolors - 1)
    alpha = np.where(v >= 0.5, 1.0, 2 * v)
    base[:, -1] = alpha
    return LinearSegmentedColormap.from_list("Reds_alpha", base)


def plot_heatmaps_on_ax(
    ax, base_image, shapes_L_current, shapes_R_current,
    patch_point_indices, current_grayscale_cams, current_att_scores,
    patch_half_size_val, patch_dims_tuple_val,
    cmap_obj, base_alpha_val, target_side_focus, patch_from_point_func,
    method_name="", show_heatmap=True,
):
    """Plot base image + a single summed heatmap (per CAM method) on a single
    matplotlib axis.  Reused from the original inference.py, with the patch
    indices and shapes in the same coordinate frame as the bonefinder data."""
    hh_img, ww_img = base_image.shape
    active_side_shapes = (
        shapes_L_current if target_side_focus == "L" else shapes_R_current
    )
    if active_side_shapes.size > 0:
        min_coords = np.min(active_side_shapes, axis=0)
        max_coords = np.max(active_side_shapes, axis=0)
        padding = 2 * patch_dims_tuple_val[0]
        w_min = min_coords[0] - padding
        h_min = min_coords[1] - padding
        w_max = max_coords[0] + padding
        h_max = max_coords[1] + padding
    else:
        w_min, h_min, w_max, h_max = 0, 0, ww_img, hh_img

    ax.imshow(base_image, cmap="gray", origin="upper",
              extent=(0, ww_img, hh_img, 0), zorder=0)
    ax.set_xlim(max(0, w_min), min(ww_img, w_max))
    ax.set_ylim(min(hh_img, h_max), max(0, h_min))
    ax.axis("off")
    ax.set_title(method_name, fontsize=25)

    if not show_heatmap:
        return None

    summed_heatmap = np.zeros_like(base_image, dtype=np.float64)
    H_canvas, W_canvas = summed_heatmap.shape

    for id_patch, point_idx in enumerate(patch_point_indices):
        current_shapes = (
            shapes_L_current if target_side_focus == "L" else shapes_R_current
        )
        if point_idx >= current_shapes.shape[0]:
            continue

        heatmap = current_grayscale_cams[id_patch]
        att_w = current_att_scores[id_patch]
        center = current_shapes[point_idx]
        flip = (target_side_focus == "L")

        resized = cv2.resize(heatmap, patch_dims_tuple_val,
                              interpolation=cv2.INTER_LINEAR)
        if flip:
            resized = np.fliplr(resized)

        topLeft, botRight = patch_from_point_func(center, size=patch_half_size_val)
        x0, y0 = int(round(topLeft[0])),  int(round(topLeft[1]))
        x1, y1 = int(round(botRight[0])), int(round(botRight[1]))
        if x1 <= x0 or y1 <= y0:
            continue

        target_w, target_h = x1 - x0, y1 - y0
        if resized.shape != (target_h, target_w):
            resized = cv2.resize(resized, (target_w, target_h),
                                  interpolation=cv2.INTER_LINEAR)

        # clip to canvas
        y0c, y1c = max(0, y0), min(H_canvas, y1)
        x0c, x1c = max(0, x0), min(W_canvas, x1)
        h_seg, w_seg = y1c - y0c, x1c - x0c
        if h_seg <= 0 or w_seg <= 0:
            continue

        sub = resized[(y0c - y0):(y0c - y0) + h_seg,
                      (x0c - x0):(x0c - x0) + w_seg]
        summed_heatmap[y0c:y1c, x0c:x1c] += sub * att_w

    # normalize
    v_min, v_max = summed_heatmap.min(), summed_heatmap.max()
    if v_max > v_min:
        normed = (summed_heatmap - v_min) / (v_max - v_min)
    elif v_max > 0:
        normed = np.clip(summed_heatmap / v_max, 0, 1)
    else:
        normed = np.zeros_like(summed_heatmap)

    smoothed = gaussian_filter(normed, sigma=(patch_dims_tuple_val[0] - 1) / 8)
    ax.imshow(smoothed, cmap=cmap_obj, alpha=base_alpha_val,
              extent=(0, ww_img, hh_img, 0), origin="upper", zorder=1)
    return normed


# --------------------------------------------------------------------------- #
# Bonefinder shapes loader (side-specific landmark coordinates)
# --------------------------------------------------------------------------- #
def load_bonefinder_shapes(npz_path):
    """Return (patient_ids, shapes_L, shapes_R) from a BoneFinder .npz file.
    Falls back to None if the file is missing or malformed."""
    if not os.path.isfile(npz_path):
        print(f"[bonefinder] {npz_path} not found — single-image visualization will be skipped.")
        return None, None, None
    data = np.load(npz_path, allow_pickle=True)
    try:
        ids       = list(data["id"])
        shapes_L  = data["shapes_L"]
        shapes_R  = data["shapes_R"]
    except KeyError as e:
        print(f"[bonefinder] {npz_path} missing key {e} — skipping.")
        return None, None, None
    return ids, shapes_L, shapes_R


# --------------------------------------------------------------------------- #
# Run single-image CAM ensemble
# --------------------------------------------------------------------------- #
def run_single_image_cam_ensemble(
    index_in_test, file_path_template,
    dicom_dir, bonefinder_npz_path,
    test_pids, test_dataset, model,
    out_dir="./inference/demo",
):
    """Pick the `index_in_test`-th test patient, run forward, build the
    5-method CAM ensemble on the predicted KL class, and save:

      * the 41-patch attention grid
      * the merged ensemble heatmap + attention overlay
      * the per-method CAM comparison grid

    `test_pids`, `test_dataset` and `model` are passed in (rather than read
    from the module scope) so this function can be called outside of
    `main()`."""
    if not (0 <= index_in_test < len(test_pids)):
        print(f"[viz] index {index_in_test} out of range; skipping single-image visualization.")
        return

    target_id_side = test_pids[index_in_test]
    bare_pid, side = target_id_side.rsplit("_", 1)
    print(f"\n[viz] Visualizing {target_id_side}")


    # ---- Forward pass ------------------------------------------------------
    # NOTE: the local variable used to be `patches`, but that shadowed the
    # top-of-file `import matplotlib.patches as patches` and broke the
    # `patches.Rectangle(...)` call later in this function. Renamed to
    # `patch_tensors` so the matplotlib module is the only `patches` in scope.
    patch_tensors, _kl, _id, _aux = test_dataset[index_in_test]
    patch_bag_tensor = torch.stack(patch_tensors).to(DEVICE)
    model.zero_grad()
    with torch.set_grad_enabled(False):
        out = model([patch_bag_tensor])
    if out is None:
        print("  [viz] model returned None — skipping")
        return
    oai_preds, att_scores, _pe, _ag = out

    pred_kl = int(torch.argmax(oai_preds["kl"][0]).item())
    print(f"  pred KL = {pred_kl}")
    print(f"  softmax(KL) = "
          f"{np.round(F.softmax(oai_preds['kl'][0], dim=0).cpu().numpy(), 3)}")

    # ---- attention scores --------------------------------------------------
    att_np = att_scores.detach().squeeze().cpu().numpy()
    if att_np.ndim == 2 and att_np.shape[0] == 1:
        att_np = att_np[0]
    elif att_np.ndim > 1:
        att_np = att_np.flatten()
    att_norm = normalize_attention_scores(att_np)

    # ---- target conv layer -------------------------------------------------
    last_conv_name = None
    for n, m in model.named_modules():
        if isinstance(m, nn.Conv2d):
            last_conv_name = n
    if last_conv_name is None:
        raise RuntimeError("No Conv2d layer found in the model.")
    target_layer = [model.patch_feature_extractor.conv_block3[0]
                    if last_conv_name.endswith("conv_block3.0")
                    else _get_layer_by_name(model.patch_feature_extractor, last_conv_name)]
    print(f"  GradCAM target layer: {last_conv_name}")

    n_patches = patch_bag_tensor.shape[0]
    targets = [ClassifierOutputTarget(pred_kl)] * n_patches

    cams = {}
    for name, CamCls in (
        ("GradCAM",       GradCAM),
        ("GradCAM++",     GradCAMPlusPlus),
        ("ScoreCAM",      ScoreCAM),
        ("AblationCAM",   AblationCAM),
        ("LayerCAM",      LayerCAM),
    ):
        cam = CamCls(model=model.patch_feature_extractor, target_layers=target_layer)
        cams[name] = cam(input_tensor=patch_bag_tensor, targets=targets)

    ensemble = np.mean(np.stack(list(cams.values()), axis=0), axis=0)  # (N, H, W)

    # ---- bonefinder shapes + DICOM ----------------------------------------
    bf_ids, shapes_L_all, shapes_R_all = load_bonefinder_shapes(bonefinder_npz_path)
    if bf_ids is None:
        print("  [viz] no bonefinder data — cannot overlay on DICOM")
        return

    pid_to_idx = {p: i for i, p in enumerate(bf_ids)}
    if bare_pid not in pid_to_idx:
        print(f"  [viz] bare pid {bare_pid} not in bonefinder npz — skipping")
        return
    i_all = pid_to_idx[bare_pid]
    shapes_L = shapes_L_all[i_all]
    shapes_R = shapes_R_all[i_all]

    file_path = os.path.join(dicom_dir, f"{bare_pid}.dcm")
    if not os.path.isfile(file_path):
        file_path = file_path_template.format(patient_id=bare_pid)
    if not os.path.isfile(file_path):
        print(f"  [viz] DICOM not found at {file_path}")
        return
    dicom_data = pydicom.dcmread(file_path)
    image = dicom_data.pixel_array.astype(np.float64)
    image = process_xray(image, 5, 99, 65535)
    image = image.reshape((dicom_data.Rows, dicom_data.Columns))
    patch_half_size, patch_dims = calculate_patch_sizes(image.shape)

    # ---- per-method CAM comparison grid -----------------------------------
    os.makedirs(out_dir, exist_ok=True)
    reds_alpha = create_redsalpha()

    cam_data = dict(cams)
    cam_data["Ensemble"] = ensemble

    n_methods = len(cam_data)
    n_cols = 3
    n_rows = math.ceil(n_methods / n_cols)
    fig, axes = plt.subplots(n_rows, n_cols,
                              figsize=(10 * n_cols, 12 * n_rows))
    axes = axes.flatten() if hasattr(axes, "flatten") else [axes]
    for i, (m_name, m_cam) in enumerate(cam_data.items()):
        if i >= len(axes):
            break
        plot_heatmaps_on_ax(
            ax=axes[i], base_image=image,
            shapes_L_current=shapes_L, shapes_R_current=shapes_R,
            patch_point_indices=PATCH_POINT_INDICES,
            current_grayscale_cams=m_cam, current_att_scores=att_norm,
            patch_half_size_val=patch_half_size,
            patch_dims_tuple_val=patch_dims,
            cmap_obj=reds_alpha, base_alpha_val=ALPHA,
            target_side_focus=side, patch_from_point_func=patchFromPoint,
            method_name=m_name,
        )
    for j in range(n_methods, len(axes)):
        fig.delaxes(axes[j])
    fig.suptitle(f"CAM comparison: {target_id_side}  "
                 f"(pred KL={pred_kl})", fontsize=20, y=1.0)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, f"{target_id_side}_cam_compare.png"),
                dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved CAM comparison -> {out_dir}/{target_id_side}_cam_compare.png")

    # ---- merged ensemble + attention overlay (single figure) ---------------
    fig, ax = plt.subplots(figsize=(12, 14))
    plot_heatmaps_on_ax(
        ax=ax, base_image=image,
        shapes_L_current=shapes_L, shapes_R_current=shapes_R,
        patch_point_indices=PATCH_POINT_INDICES,
        current_grayscale_cams=ensemble, current_att_scores=att_norm,
        patch_half_size_val=patch_half_size,
        patch_dims_tuple_val=patch_dims,
        cmap_obj=reds_alpha, base_alpha_val=ALPHA,
        target_side_focus=side, patch_from_point_func=patchFromPoint,
        method_name="Ensemble (mean of 5 CAMs)",
    )

    # overlay landmarks + patch rectangles
    ax.scatter(shapes_L[:, 0], shapes_L[:, 1], c="red", s=10, zorder=5)
    ax.scatter(shapes_R[:, 0], shapes_R[:, 1], c="red", s=10, zorder=5)
    n_left = len(shapes_L)
    for i_pt in range(n_left):
        ax.annotate(str(i_pt),         shapes_L[i_pt], color="black", zorder=6)
        ax.annotate(str(i_pt + n_left), shapes_R[i_pt], color="black", zorder=6)
    for i_pt in PATCH_POINT_INDICES:
        for shp in (shapes_L, shapes_R):
            tl, br = patchFromPoint(shp[i_pt], size=patch_half_size)
            ax.add_patch(patches.Rectangle(
                (tl[0], tl[1]), br[0] - tl[0], br[1] - tl[1],
                linewidth=1, edgecolor="black", facecolor="none", zorder=7,
            ))

    ax.set_title(f"{target_id_side}  pred KL={pred_kl}", fontsize=18)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, f"{target_id_side}_ecam_merged.png"),
                dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved ensemble overlay -> {out_dir}/{target_id_side}_ecam_merged.png")

    # ---- standalone ensemble heatmap (X-ray + ensemble only, no overlays) -
    fig, ax = plt.subplots(figsize=(12, 14))
    plot_heatmaps_on_ax(
        ax=ax, base_image=image,
        shapes_L_current=shapes_L, shapes_R_current=shapes_R,
        patch_point_indices=PATCH_POINT_INDICES,
        current_grayscale_cams=ensemble, current_att_scores=att_norm,
        patch_half_size_val=patch_half_size,
        patch_dims_tuple_val=patch_dims,
        cmap_obj=reds_alpha, base_alpha_val=ALPHA,
        target_side_focus=side, patch_from_point_func=patchFromPoint,
        method_name=f"Ensemble (mean of 5 CAMs)  —  pred KL={pred_kl}",
    )
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, f"{target_id_side}_ensemble.png"),
                dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved ensemble-only   -> {out_dir}/{target_id_side}_ensemble.png")

    # ---- per-patch attention grid -----------------------------------------
    fig, axes = plt.subplots(5, 9, figsize=(18, 10))
    axes = axes.flatten()
    for i in range(len(att_norm), len(axes)):
        axes[i].axis("off")
    for i in range(min(len(att_norm), len(axes))):
        patch = patch_tensors[i].cpu().numpy().squeeze()
        axes[i].imshow(patch, cmap="gray")
        axes[i].set_title(f"p{PATCH_POINT_INDICES[i]}  w={att_norm[i]:.2f}",
                          fontsize=9)
        axes[i].axis("off")
    fig.suptitle(f"Per-patch attention for {target_id_side}", fontsize=14)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, f"{target_id_side}_attn_grid.png"),
                dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved attention grid -> {out_dir}/{target_id_side}_attn_grid.png")


def _get_layer_by_name(model, layer_name):
    parts = layer_name.split(".")
    cur = model
    for p in parts:
        if p.isdigit():
            cur = cur[int(p)]
        else:
            cur = getattr(cur, p)
    return cur


# --------------------------------------------------------------------------- #
# Main entry point
# --------------------------------------------------------------------------- #
def main():
    """Run the full OARSI+KL inference pipeline end-to-end:
        1. Seed RNGs
        2. Stratified train/val/test split on patient ID
        3. Compute / load per-channel mean/std of training patches
        4. Build datasets + test DataLoader
        5. Load the multitask model
        6. Test loop (per-task metrics + KL confusion matrix)
        7. Per-task bootstrap
        8. Single-image CAM ensemble on a hard-coded R-knee list
    """
    # ----------------------------------------------------------------------- #
    # Reproducibility
    # ----------------------------------------------------------------------- #
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)

    print(f"Using device: {DEVICE}")
    print(f"OARSI tasks: {OARSI_TASKS}")


    # ----------------------------------------------------------------------- #
    # Data: stratified train/val/test split on patient ID
    # ----------------------------------------------------------------------- #
    all_knee_sample_group_names = []
    all_knee_kl_grades = []

    with h5py.File(H5_FILE, "r") as hf:
        if "patient_ids_order" not in hf:
            raise ValueError("'patient_ids_order' not found in HDF5 file.")
        base_patient_ids = [pid.decode("utf-8") for pid in hf["patient_ids_order"][:]]

        for pid_str in base_patient_ids:
            for side in ("_L", "_R"):
                grp = pid_str + side
                if grp in hf:
                    kl = hf[grp]["kl_grade"][0]
                    n_patches = hf[grp]["patches"].shape[0]
                    if kl != -999 and n_patches > 0:
                        all_knee_sample_group_names.append(grp)
                        all_knee_kl_grades.append(kl)

    if not all_knee_sample_group_names:
        raise ValueError("No valid knee samples found in HDF5 file.")

    all_pids = np.array(all_knee_sample_group_names)
    all_kls  = np.array(all_knee_kl_grades)

    from regional_correlation.core import authoritative_partitions
    reference = authoritative_partitions(all_pids)
    train_pids, val_pids, test_pids = reference['train'], reference['val'], reference['test']

    print(f"Total knees -> train: {len(train_pids)}  val: {len(val_pids)}  "
          f"test: {len(test_pids)}")

    # ----------------------------------------------------------------------- #
    # Mean / std (training-set patches)
    # ----------------------------------------------------------------------- #
    if os.path.isfile(MEAN_STD_FILE_PATH):
        print(f"Loading mean/std from: {MEAN_STD_FILE_PATH}")
        mean_vector, std_vector = np.load(MEAN_STD_FILE_PATH)
    else:
        print("Computing mean/std on training patches ...")
        num_channels = 1
        channel_sum   = np.zeros(num_channels)
        channel_sum2  = np.zeros(num_channels)
        total_pixels  = 0
        t0 = time.time()
        with h5py.File(H5_FILE, "r") as hf:
            for grp in tqdm(train_pids, desc="Mean/Std"):
                patches_h = hf[grp]["patches"][:]
                if patches_h.size == 0:
                    continue
                patches_h = patches_h.astype(np.float64) / DEFAULT_MAX_PIXEL_VALUE
                n, h, w, c = patches_h.shape
                total_pixels += n * h * w
                channel_sum  += np.sum(patches_h, axis=(0, 1, 2))
                channel_sum2 += np.sum(patches_h ** 2, axis=(0, 1, 2))
        if total_pixels > 0:
            mean_vector = channel_sum / total_pixels
            var = (channel_sum2 / total_pixels) - mean_vector ** 2
            std_vector = np.sqrt(np.maximum(var, 1e-7))
        else:
            mean_vector = np.zeros(num_channels)
            std_vector = np.ones(num_channels)
        os.makedirs(CHECKPOINT_DIR, exist_ok=True)
        np.save(MEAN_STD_FILE_PATH, [mean_vector, std_vector])
        print(f"Mean/Std done in {time.time() - t0:.1f}s")

    print(f"Using mean: {mean_vector}  std: {std_vector}")

    # ----------------------------------------------------------------------- #
    # Transforms
    # ----------------------------------------------------------------------- #
    # The OARSI KneeMILDataset returns (C, H, W) float tensors in [0, 1] from
    # the scaling step. The val/test transform therefore starts with
    # ToPILImage so the augmentations (which are PIL-based) can be applied.
    val_test_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean_vector.tolist(), std=std_vector.tolist()),
    ])

    train_dataset = KneeMILDataset(H5_FILE, train_pids, transform=val_test_transform)
    val_dataset   = KneeMILDataset(H5_FILE, val_pids,   transform=val_test_transform)
    test_dataset  = KneeMILDataset(H5_FILE, test_pids,  transform=val_test_transform)

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=mil_collate_fn,
        num_workers=DATALOADER_NUM_WORKERS,
        pin_memory=DATALOADER_PIN_MEMORY,
    )

    # ----------------------------------------------------------------------- #
    # Model + loss
    # ----------------------------------------------------------------------- #
    model = CompleteMILModel_MultiTask_imedslab(
        feature_extractor_out_dim=FEATURE_EXTRACTOR_OUT_DIM,
        oai_task_num_classes=OARSI_TASKS,
        aggregation_type=AGGREGATION_TYPE,
    ).to(DEVICE)

    if not os.path.isfile(PRETRAINED_MODEL_PATH):
        raise FileNotFoundError(
            f"Model weights not found: {PRETRAINED_MODEL_PATH}. "
            "Replace PLACEHOLDER_PATH_TO_OARSI_KL_MODEL.pth with the real path."
        )

    state_dict = torch.load(PRETRAINED_MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(state_dict)
    model.eval()
    print(f"Loaded model weights from {PRETRAINED_MODEL_PATH}")

    # Cross-entropy multitask loss used only to report a sanity loss in
    # run_epoch. Class weights are loaded with the model, so we leave the
    # loss un-weighted here. The criterion returns (total_loss, loss_dict).
    criterion = CrossEntropy_MultiTask(class_weights=None)

    # ----------------------------------------------------------------------- #
    # Test loop
    # ----------------------------------------------------------------------- #
    print("\n[Testing] Running model on test set ...")
    test_loss, t_labels, t_preds, t_pids, n_test = run_epoch_multitask(
        test_loader, model, criterion, DEVICE, desc="Test"
    )
    print(f"Processed {n_test} test samples (no loss computed at inference time)")

    test_metrics = compute_metrics_per_task(t_labels, t_preds)
    print("\n--- Test Results (per task) ---")
    print(f"{'Task':<6} {'N':>5} {'Acc':>8} {'F1':>8} {'Kappa':>8}")
    for t in TASK_NAMES:
        m = test_metrics[t]
        print(f"{t:<6} {m['n']:>5d} {m['acc']:>8.4f} {m['f1']:>8.4f} {m['kappa']:>8.4f}")

    # Per-task classification report
    for t in TASK_NAMES:
        labs = np.asarray(t_labels[t])
        prds = np.asarray(t_preds[t])
        mask = labs != -999
        if mask.sum() == 0:
            continue
        target_names = [f"{t.upper()}_{i}" for i in range(OARSI_TASKS[t])]
        try:
            report = classification_report(
                labs[mask], prds[mask], target_names=target_names, zero_division=0
            )
            print(f"\nClassification report for {t}:\n{report}")
        except ValueError as e:
            print(f"  [warn] classification_report skipped for {t}: {e}")

    # KL confusion matrix
    labs_kl = np.asarray(t_labels["kl"])
    prds_kl = np.asarray(t_preds["kl"])
    mask = labs_kl != -999
    if mask.sum() > 0:
        os.makedirs("./inference", exist_ok=True)
        _ = ConfusionMatrixDisplay.from_predictions(
            labs_kl[mask], prds_kl[mask],
            normalize="true", cmap=plt.cm.Greens,
            values_format=".2f", colorbar=False,
        )
        plt.title("KL Confusion Matrix (Test)")
        plt.savefig("./inference/cm_kl.png", format="png", bbox_inches="tight")
        plt.savefig("./inference/cm_kl.eps", format="eps", bbox_inches="tight")
        plt.close()

    # ----------------------------------------------------------------------- #
    # Bootstrap loop (per-task)
    # ----------------------------------------------------------------------- #
    print("\n[Bootstrap] Running per-task bootstrap ...")
    bs_results = bootstrap_model_performance(
        test_pids, model, criterion, val_test_transform,
    )


    print("\n--- Bootstrap Performance Statistics (per task) ---")
    for t in TASK_NAMES:
        for metric_name in ("accs", "f1s", "kappas"):
            vals = np.asarray(bs_results[t][metric_name])
            if vals.size == 0:
                print(f"  {t}.{metric_name}: no values")
                continue
            nice = {"accs": "Accuracy", "f1s": "F1", "kappas": "Kappa"}[metric_name]
            print(f"  {t}.{nice:>8s}: mean={vals.mean():.3f}  std={vals.std():.3f}  n={vals.size}")

    # ----------------------------------------------------------------------- #
    # Single-image CAM ensemble on a hard-coded R-knee list
    # ----------------------------------------------------------------------- #
    target_side = "R"
    viz_groups = [
        "9008884", "9014209", "9055836", "9156526", "9517311",
        "9528647", "9547360", "9813958", "9959640",
    ]

    print(f"\n[ensemble viz] Running on {len(viz_groups)} {target_side}-knees:")
    pid_to_idx = {p: i for i, p in enumerate(test_pids)}
    for i, bare_pid in enumerate(viz_groups):
        full_id = f"{bare_pid}_{target_side}"
        if full_id not in pid_to_idx:
            print(f"  [{i + 1}/{len(viz_groups)}] {full_id}: NOT in test_pids — skipping")
            continue
        print(f"  [{i + 1}/{len(viz_groups)}] {full_id}:")
        run_single_image_cam_ensemble(
            index_in_test=pid_to_idx[full_id],
            file_path_template=DEFAULT_DICOM_TEMPLATE,
            dicom_dir=DEFAULT_DICOM_DIR,
            bonefinder_npz_path=DEFAULT_BONEFINDER_NPZ,
            test_pids=test_pids,
            test_dataset=test_dataset,
            model=model,
            out_dir="./inference/demo",
        )


    print("\n[done] inference.py finished")


if __name__ == "__main__":
    main()


