"""
Per-OARSI-region Spearman correlation between model heatmap intensity and the
ground-truth OARSI sub-scores found in csv/ours_inference_v2_results.csv.

This is the "detailed" counterpart of ``correlation.py``: instead of correlating
one whole-knee / whole-medial heatmap value against ``gt_jsn_ml`` / ``gt_osn_ml``,
we compute the heatmap intensity for each of the 6 OARSI regions (FL, FM, TL, TM,
JSN L, JSN M) on the *target* knee and correlate it against the matching
single-region ground truth (``gt_osfl`` / ``gt_osfm`` / ``gt_ostl`` / ``gt_ostm``
/ ``gt_jsnl`` / ``gt_jsnm``).

Per-region intensity, the "do a bit like inference_v2.py" version
-----------------------------------------------------------------
For every patch in the 41-patch bag, the per-patch contribution is

    patch_intensity = att_norm[i] * mean(ensemble_cam[i])

(identical to ``inference_v2.py:count_lateral_vs_medial``).  We then ask:
"which of the 6 OARSI bbox rectangles does this patch's landmark center
land in?" -- and add ``patch_intensity`` to every region whose rectangle
contains the center.  Because the bboxes overlap (e.g. FL and JSN L both
cover the lateral femoral outline), the **same patch can contribute to
more than one region**, which is the requested behaviour.

No pixel-level statistics, no hot-pixel count, no DICOM-resolution
upsampling -- just a per-patch intensity sum per region.

Region definition: **Option A** (the lightweight, model-free choice).  For
each region we take the axis-aligned bounding box of the region's bonefinder
landmarks and pad it with ``REGION_PADDING``.  See
``detailed_correlation_regions.py`` for the heavier polygon-based variant.

A demo block also runs first on patient 9068305_L: it saves a DICOM with the
per-region heatmap overlay and prints each region's total intensity.
"""

# --------------------------------------------------------------------------- #
# Imports
# --------------------------------------------------------------------------- #
import os
import csv
import json
import random
import warnings

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import pydicom
from scipy.stats import spearmanr
from sklearn.model_selection import train_test_split
from torchvision import transforms
from pytorch_grad_cam import (
    GradCAM,
    GradCAMPlusPlus,
    ScoreCAM,
    AblationCAM,
    LayerCAM,
)
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget


import heatmap_OARSI_KL as hok


# --------------------------------------------------------------------------- #
# OARSI region definitions
# --------------------------------------------------------------------------- #
# Local landmark indices (0..73) that define each region. These follow the
# scheme in the user's original snippet: index 0 starts at the lateral side on
# both knees, so the same index ranges work for L and R.
OARSI_REGIONS = {
    # osteophyte regions
    "FL":     np.arange(8, 15),                       # femur-lateral outline
    "FM":     np.arange(22, 29),                      # femur-medial outline
    "TL":     np.arange(43, 50),                      # tibia-lateral outline
    "TM":     np.arange(61, 68),                      # tibia-medial outline
    # JSN regions (femoral + tibial contour together, straddle the joint line)
    "JSN L":  np.concatenate([np.arange(12, 16), np.arange(47, 52)]),
    "JSN M":  np.concatenate([np.arange(20, 25), np.arange(58, 63)]),
}

# Which ground-truth column in the CSV each region should be correlated with.
REGION_GT_COL = {
    "FL":     "gt_osfl",
    "FM":     "gt_osfm",
    "TL":     "gt_ostl",
    "TM":     "gt_ostm",
    "JSN L":  "gt_jsnl",
    "JSN M":  "gt_jsnm",
}

# Per-region (L, R, T, B) padding for the bounding-rectangle visualization
# AND for the "geometric split" used to bucket each patch into a region.
# Femoral regions (FL/FM) get almost no bottom padding, tibial regions (TL/TM)
# get almost no top padding, JSN regions straddle the joint line on purpose.
REGION_PADDING = {
    "FL":     (25, 25, 25, 40),
    "FM":     (25, 25, 25, 40),
    "TL":     (25, 25, 40, 25),
    "TM":     (25, 25, 40, 25),
    "JSN L":  (25, 25, 8,  8),
    "JSN M":  (25, 25, 8,  8),
}

REGION_COLORS = {
    "FL":    "tab:orange",
    "FM":    "tab:orange",
    "TL":    "tab:green",
    "TM":    "tab:green",
    "JSN L": "tab:cyan",
    "JSN M": "tab:cyan",
}

# Column-name mapping for the per-patient CSV/JSON output.  Keys mirror
# ``OARSI_REGIONS`` so a downstream `correlation.py`-style script can read
# the file uniformly.
REGION_INTENSITY_COL = {r: f"intensity_{r.replace(' ', '_')}"
                        for r in OARSI_REGIONS}
REGION_GT_OUT_COL    = {r: f"gt_{r.replace(' ', '_')}"
                        for r in OARSI_REGIONS}


# --------------------------------------------------------------------------- #
# Helper: build a per-region bbox (used by both intensity and visualization)
# --------------------------------------------------------------------------- #
def region_bbox(points_2d, indices, padding):
    """Bounding box (xmin, ymin, xmax, ymax) for a region's landmark indices."""
    pad_l, pad_r, pad_t, pad_b = padding
    pts = points_2d[indices]
    xmin, ymin = pts.min(axis=0)
    xmax, ymax = pts.max(axis=0)
    return xmin - pad_l, ymin - pad_t, xmax + pad_r, ymax + pad_b


def region_bboxes_for_shapes(shapes):
    """Build all 6 OARSI region bboxes for the given (per-side) shapes.

    Returns ``{region_name: (xmin, ymin, xmax, ymax)}``.
    """
    return {
        name: region_bbox(shapes, idx_list, REGION_PADDING[name])
        for name, idx_list in OARSI_REGIONS.items()
    }


def _center_in_bbox(center, bbox):
    """True iff ``center`` (x, y) is inside the (closed) bbox."""
    x, y = float(center[0]), float(center[1])
    x0, y0, x1, y1 = bbox
    return (x0 <= x <= x1) and (y0 <= y <= y1)


# --------------------------------------------------------------------------- #
# Helper: per-region intensity (per-patch att * mean ensemble, accumulated
# into the bbox regions).  Replaces the old pixel-level upsampled approach.
# --------------------------------------------------------------------------- #
def intensity_per_region(ensemble, att_norm, shapes, patch_point_indices):
    """Per-region attention-weighted ensemble intensity.

    Mirrors ``inference_v2.py:count_lateral_vs_medial`` but uses the 6
    OARSI bbox rectangles as the "in which region does this patch land"
    test instead of a geometric lateral/medial split.  Because the
    bboxes can overlap (e.g. FL and JSN L both cover the lateral femoral
    outline), a single patch can contribute to more than one region.

    Args:
        ensemble:            (N_patches, H_cam, W_cam) -- per-patch CAM in [0, 1].
        att_norm:            (N_patches,)             -- attention weights in [0, 1].
        shapes:              (N_landmarks, 2)         -- the patient's per-side
                                                       bonefinder landmark coords
                                                       (in DICOM image space).
        patch_point_indices: (N_patches,)             -- the bonefinder landmark
                                                       index used by each patch.

    Returns:
        {region_name: float total_intensity} -- the sum of
        ``att_norm[i] * ensemble[i].mean()`` over every patch i whose
        landmark center lands in that region's bbox.
    """
    n_patches = ensemble.shape[0]
    if att_norm is None or len(att_norm) != n_patches:
        raise ValueError(
            f"att_norm must be a length-{n_patches} array, got "
            f"{None if att_norm is None else len(att_norm)}"
        )
    patch_point_indices = np.asarray(patch_point_indices)
    if len(patch_point_indices) != n_patches:
        raise ValueError(
            f"patch_point_indices must be length {n_patches}, got "
            f"{len(patch_point_indices)}"
        )

    bboxes = region_bboxes_for_shapes(shapes)
    out = {r: 0.0 for r in OARSI_REGIONS}

    for i in range(n_patches):
        # Same per-patch intensity formula as inference_v2.py.
        patch_intensity = float(att_norm[i]) * float(ensemble[i].mean())
        if patch_intensity == 0.0:
            continue
        # The patch's landmark center decides which regions it lands in.
        # The center is in DICOM coordinates, just like the bboxes.
        landmark_idx = int(patch_point_indices[i])
        if landmark_idx < 0 or landmark_idx >= len(shapes):
            continue
        center = shapes[landmark_idx]
        for region_name, bbox in bboxes.items():
            if _center_in_bbox(center, bbox):
                out[region_name] += patch_intensity

    return out


# --------------------------------------------------------------------------- #
# Helper: build a CAM ensemble on a single test patient
# --------------------------------------------------------------------------- #
def _get_layer_by_name(model, layer_name):
    parts = layer_name.split(".")
    cur = model
    for p in parts:
        if p.isdigit():
            cur = cur[int(p)]
        else:
            cur = getattr(cur, p)
    return cur


def build_cam_ensemble_for_index(index_in_dataset, dataset, model, device):
    """
    Run the model on dataset[index_in_dataset] and return the mean-of-5 CAM
    ensemble for the predicted KL class. Returns:
        ensemble: (N_patches, H_cam, W_cam) numpy float32
        att_norm:  (N_patches,) attention weights in [0, 1]
        pred_kl:   int
    """
    patch_tensors, _kl, _id, _aux = dataset[index_in_dataset]
    patch_bag = torch.stack(patch_tensors).to(device)
    model.zero_grad()
    with torch.set_grad_enabled(False):
        out = model([patch_bag])
    if out is None:
        return None, None, None
    oai_preds, att_scores, _pe, _ag = out
    pred_kl = int(torch.argmax(oai_preds["kl"][0]).item())

    att_np = att_scores.detach().squeeze().cpu().numpy()
    if att_np.ndim == 2 and att_np.shape[0] == 1:
        att_np = att_np[0]
    elif att_np.ndim > 1:
        att_np = att_np.flatten()
    att_norm = hok.normalize_attention_scores(att_np)

    last_conv_name = None
    for n, m in model.named_modules():
        if isinstance(m, nn.Conv2d):
            last_conv_name = n
    if last_conv_name is None:
        raise RuntimeError("No Conv2d layer found in the model.")
    target_layer = [model.patch_feature_extractor.conv_block3[0]
                    if last_conv_name.endswith("conv_block3.0")
                    else _get_layer_by_name(model.patch_feature_extractor, last_conv_name)]

    n_patches = patch_bag.shape[0]
    targets = [ClassifierOutputTarget(pred_kl)] * n_patches

    cams = []
    for CamCls in (GradCAM, GradCAMPlusPlus, ScoreCAM, AblationCAM, LayerCAM):
        cam = CamCls(model=model.patch_feature_extractor, target_layers=target_layer)
        cams.append(cam(input_tensor=patch_bag, targets=targets))
    ensemble = np.mean(np.stack(cams, axis=0), axis=0)
    return ensemble, att_norm, pred_kl


# --------------------------------------------------------------------------- #
# Load model + dataset (same setup as the other inference scripts)
# --------------------------------------------------------------------------- #
def load_model_and_datasets():
    # Reproducibility
    random.seed(hok.SEED)
    np.random.seed(hok.SEED)
    torch.manual_seed(hok.SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(hok.SEED)

    # Same train/val/test split logic as heatmap_OARSI+KL.py / inference_v2.py.
    all_pids, all_kls = [], []
    with h5py.File(hok.H5_FILE, "r") as hf:
        if "patient_ids_order" not in hf:
            raise ValueError("'patient_ids_order' not found in HDF5 file.")
        base_pids = [pid.decode("utf-8") for pid in hf["patient_ids_order"][:]]
        for pid_str in base_pids:
            for side in ("_L", "_R"):
                grp = pid_str + side
                if grp in hf:
                    kl = hf[grp]["kl_grade"][0]
                    n_patches = hf[grp]["patches"].shape[0]
                    if kl != -999 and n_patches > 0:
                        all_pids.append(grp)
                        all_kls.append(kl)
    all_pids = np.array(all_pids)
    all_kls = np.array(all_kls)

    from regional_correlation.core import authoritative_partitions
    reference = authoritative_partitions(all_pids)
    train_groups, val_groups = np.array(reference['train']), np.array(reference['val'])
    test_pids = reference['test']

    # Mean / std
    if os.path.isfile(hok.MEAN_STD_FILE_PATH):
        mean_vector, std_vector = np.load(hok.MEAN_STD_FILE_PATH)
    else:
        # Fall back to zeros/ones if the file isn't there -- shouldn't happen
        # in practice because the other scripts create it.
        mean_vector = np.zeros(1)
        std_vector = np.ones(1)

    val_test_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean_vector.tolist(), std=std_vector.tolist()),
    ])

    test_dataset = hok.KneeMILDataset(hok.H5_FILE, test_pids,
                                       transform=val_test_transform)

    # Model
    model = hok.CompleteMILModel_MultiTask_imedslab(
        feature_extractor_out_dim=hok.FEATURE_EXTRACTOR_OUT_DIM,
        aggregation_type=hok.AGGREGATION_TYPE,
        oai_task_num_classes=hok.OARSI_TASKS,
    )
    if not os.path.isfile(hok.PRETRAINED_MODEL_PATH):
        raise FileNotFoundError(
            f"Pretrained model not found at {hok.PRETRAINED_MODEL_PATH}"
        )
    state = torch.load(hok.PRETRAINED_MODEL_PATH, map_location=hok.DEVICE)
    model.load_state_dict(state, strict=False)
    model = model.to(hok.DEVICE)
    model.eval()

    return model, test_dataset, test_pids


# --------------------------------------------------------------------------- #
# Per-region overlay visualization (mirrors run_single_image_cam_ensemble)
# --------------------------------------------------------------------------- #
def render_per_region_overlay(
    image, shapes_L, shapes_R, target_side,
    ensemble, att_norm, pred_kl,
    patch_half_size, patch_dims, out_path,
):
    """Save a DICOM-with-per-region-heatmap figure to ``out_path``."""
    fig, ax = plt.subplots(figsize=(12, 14))
    reds_alpha = hok.create_redsalpha()

    # Use the *exact* same overlay routine as the existing merged figure so the
    # visuals line up with the rest of the demos.
    hok.plot_heatmaps_on_ax(
        ax=ax, base_image=image,
        shapes_L_current=shapes_L, shapes_R_current=shapes_R,
        patch_point_indices=hok.PATCH_POINT_INDICES,
        current_grayscale_cams=ensemble, current_att_scores=att_norm,
        patch_half_size_val=patch_half_size,
        patch_dims_tuple_val=patch_dims,
        cmap_obj=reds_alpha, base_alpha_val=hok.ALPHA,
        target_side_focus=target_side, patch_from_point_func=hok.patchFromPoint,
        method_name=f"Ensemble (mean of 5 CAMs)  --  pred KL={pred_kl}",
    )

    # Landmark scatter on top of the heatmap.
    ax.scatter(shapes_L[:, 0], shapes_L[:, 1], c="red", s=10, zorder=5)
    ax.scatter(shapes_R[:, 0], shapes_R[:, 1], c="red", s=10, zorder=5)
    n_pts = len(shapes_L)
    for i_pt in range(n_pts):
        ax.annotate(str(i_pt),          shapes_L[i_pt], color="black", zorder=6)
        ax.annotate(str(i_pt + n_pts),  shapes_R[i_pt], color="black", zorder=6)

    # Per-region bounding rectangles on the *target* side only (the demo
    # focuses on one knee so the boxes don't fight with the other knee).
    target_shapes = shapes_L if target_side == "L" else shapes_R
    for region_name, idx_list in OARSI_REGIONS.items():
        xmin, ymin, xmax, ymax = region_bbox(
            target_shapes, idx_list, REGION_PADDING[region_name]
        )
        color = REGION_COLORS[region_name]
        rect = patches.Rectangle(
            (xmin, ymin), xmax - xmin, ymax - ymin,
            linewidth=3, edgecolor=color, facecolor="none", alpha=0.9, zorder=7,
        )
        ax.add_patch(rect)
        # Place the label just outside the box; on the L knee (image right)
        # labels go on the right, on the R knee (image left) on the left.
        if target_side == "L":
            label_x, ha = xmax + 10, "left"
        else:
            label_x, ha = xmin - 10, "right"
        ax.text(label_x, (ymin + ymax) / 2, region_name,
                color=color, fontsize=18, fontweight="bold",
                ha=ha, va="center", zorder=8)

    ax.set_title(f"{target_side}-knee  pred KL={pred_kl}", fontsize=18)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Demo: 9068305_L
# --------------------------------------------------------------------------- #
def run_demo(model, test_dataset, test_pids):
    target_id = "9068305"
    target_side = "L"
    pid_side = f"{target_id}_{target_side}"

    if pid_side not in test_pids:
        warnings.warn(
            f"[demo] {pid_side} is not in test_pids -- demo skipped. "
            f"(Demo only renders; Spearman loop below still runs.)"
        )
        return

    test_index = test_pids.index(pid_side)
    print(f"\n[demo] Building per-region heatmap for {pid_side} ...")

    ensemble, att_norm, pred_kl = build_cam_ensemble_for_index(
        test_index, test_dataset, model, hok.DEVICE
    )
    if ensemble is None:
        warnings.warn(f"[demo] model returned None for {pid_side}; skipped.")
        return

    # Load DICOM + bonefinder shapes
    bare_pid = target_id
    bf_ids, shapes_L_all, shapes_R_all = hok.load_bonefinder_shapes(
        hok.DEFAULT_BONEFINDER_NPZ
    )
    bf_ids_list = list(bf_ids)
    if bare_pid not in bf_ids_list:
        warnings.warn(f"[demo] bare pid {bare_pid} not in bonefinder npz; "
                      f"skipping demo.")
        return
    i_all = bf_ids_list.index(bare_pid)
    shapes_L = shapes_L_all[i_all]
    shapes_R = shapes_R_all[i_all]

    dicom_path = os.path.join(hok.DEFAULT_DICOM_DIR, f"{bare_pid}.dcm")

    if not os.path.isfile(dicom_path):
        dicom_path = hok.DEFAULT_DICOM_TEMPLATE.format(patient_id=bare_pid)
    if not os.path.isfile(dicom_path):
        warnings.warn(f"[demo] DICOM not found for {bare_pid}; skipping.")
        return

    dicom_data = pydicom.dcmread(dicom_path)
    image = dicom_data.pixel_array.astype(np.float64)
    image = hok.process_xray(image, 5, 99, 65535)
    image = image.reshape((dicom_data.Rows, dicom_data.Columns))
    patch_half_size, patch_dims = hok.calculate_patch_sizes(image.shape)

    # Build the per-region intensities using the new per-patch formula.
    target_shapes = shapes_L if target_side == "L" else shapes_R
    region_intensities = intensity_per_region(
        ensemble, att_norm, target_shapes, hok.PATCH_POINT_INDICES
    )

    print(f"\nPer-region attention-weighted ensemble intensity for {pid_side} "
          f"(pred KL = {pred_kl}):")
    for region_name in OARSI_REGIONS:
        print(f"  {region_name:6s} = {region_intensities[region_name]:.5f}")

    out_path = os.path.join(
        "./inference", "heatmap", f"{pid_side}_oarsi_regions.png"
    )
    out_path = os.path.normpath(out_path)
    render_per_region_overlay(
        image=image, shapes_L=shapes_L, shapes_R=shapes_R,
        target_side=target_side, ensemble=ensemble,
        att_norm=att_norm, pred_kl=pred_kl,
        patch_half_size=patch_half_size, patch_dims=patch_dims,
        out_path=out_path,
    )
    print(f"\n[demo] Saved per-region overlay to: {out_path}")


# --------------------------------------------------------------------------- #
# Correlation loop on the test split
# --------------------------------------------------------------------------- #
def run_correlation(model, test_dataset, test_pids):
    """Build per-region intensities for every test patient, save them to
    disk, and run the per-region Spearman correlation against the matching
    GT column.

    Mirrors correlation.py: for each region we drop rows where the GT value
    is 0 (or NaN) and call scipy.stats.spearmanr on the remainder.

    Also writes a per-patient per-region CSV + JSON to
    ``./csv/our_detailed_intensities_v2.csv`` / ``.json`` for downstream
    analysis.
    """
    # Load the CSV (this is the test-set output the user already has on disk)
    csv_path = "./csv/ours_inference_v2_results.csv"
    df = pd.read_csv(csv_path)
    for col in set(REGION_GT_COL.values()):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Build a {pid_side: row_dict} so we can pull the per-region GT for each
    # test patient as we iterate.
    csv_index = {row["pid_side"]: row for _, row in df.iterrows()}

    # Load bonefinder shapes once (used for every patient)
    bf_ids, shapes_L_all, shapes_R_all = hok.load_bonefinder_shapes(
        hok.DEFAULT_BONEFINDER_NPZ
    )
    bf_ids_list = list(bf_ids)
    bf_id_to_idx = {p: i for i, p in enumerate(bf_ids_list)}

    # Per-region intensity accumulator (for the in-script Spearman loop)
    intensities = {r: [] for r in OARSI_REGIONS}
    gt_values   = {r: [] for r in OARSI_REGIONS}
    pid_sides_seen = []

    # Per-patient row accumulator (for the CSV/JSON output)
    csv_rows = []

    for i_pid, pid_side in enumerate(test_pids):
        if pid_side not in csv_index:
            continue
        bare_pid = pid_side.rsplit("_", 1)[0]
        if bare_pid not in bf_id_to_idx:
            print(f"[corr] {pid_side}: no bonefinder shapes; skipping")
            continue

        # Build the ensemble (5-method CAM mean) for this knee.
        try:
            ensemble, att_norm, _pred_kl = build_cam_ensemble_for_index(
                i_pid, test_dataset, model, hok.DEVICE
            )
        except Exception as e:
            print(f"[corr] {pid_side}: CAM build failed ({e}); skipping")
            continue
        if ensemble is None:
            print(f"[corr] {pid_side}: model returned None; skipping")
            continue
        if att_norm is None:
            print(f"[corr] {pid_side}: no attention scores; skipping")
            continue

        # Pick the shapes for this side and compute the per-region intensities.
        side = pid_side[-1]
        shapes = (shapes_L_all[bf_id_to_idx[bare_pid]] if side == "L"
                  else shapes_R_all[bf_id_to_idx[bare_pid]])
        region_intensities = intensity_per_region(
            ensemble, att_norm, shapes, hok.PATCH_POINT_INDICES
        )

        # Record per-region intensity + matching GT.
        row = csv_index[pid_side]
        for region_name in OARSI_REGIONS:
            intensities[region_name].append(region_intensities[region_name])
            gt_values[region_name].append(row[REGION_GT_COL[region_name]])
        pid_sides_seen.append(pid_side)

        # Build the per-patient CSV row.
        record = {
            "pid_side": pid_side,
            "side":     side,
            "n_patches": int(ensemble.shape[0]),
        }
        for region_name in OARSI_REGIONS:
            record[REGION_INTENSITY_COL[region_name]] = round(
                float(region_intensities[region_name]), 6
            )
            # Per-region GT, pulled from the inference_v2 results CSV.
            gt_val = row[REGION_GT_COL[region_name]]
            try:
                gt_f = float(gt_val)
                if np.isnan(gt_f):
                    gt_f = None
            except (TypeError, ValueError):
                gt_f = None
            record[REGION_GT_OUT_COL[region_name]] = gt_f
        csv_rows.append(record)

    print(f"\n[corr] Built per-region intensities for "
          f"{len(pid_sides_seen)} test patients.")

    # ---- Write per-patient per-region CSV / JSON -------------------------
    os.makedirs("./csv", exist_ok=True)
    out_csv  = "./csv/our_detailed_intensities_v2.csv"
    out_json = "./csv/our_detailed_intensities_v2.json"
    if csv_rows:
        fieldnames = (
            ["pid_side", "side", "n_patches"]
            + [REGION_INTENSITY_COL[r] for r in OARSI_REGIONS]
            + [REGION_GT_OUT_COL[r]    for r in OARSI_REGIONS]
        )
        with open(out_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(csv_rows)
        print(f"[corr] Wrote per-region intensities -> {out_csv} "
              f"({len(csv_rows)} rows)")
        with open(out_json, "w") as f:
            json.dump({r["pid_side"]: r for r in csv_rows}, f, indent=2)
        print(f"[corr] Wrote per-region intensities -> {out_json}")
    else:
        print(f"[corr] No rows to write (no patients matched the test split).")

    # ---- Per-region Spearman correlation, dropping rows where GT == 0 ----
    print("\nPer-region Spearman correlation (heatmap intensity vs GT):")
    print("-" * 64)
    for region_name in OARSI_REGIONS:
        gt_col = REGION_GT_COL[region_name]
        x = np.array(intensities[region_name], dtype=float)
        y_raw = gt_values[region_name]
        # Coerce and drop NaN / 0 GT (mirrors correlation.py)
        keep = []
        for xi, yi in zip(x, y_raw):
            try:
                yi_f = float(yi)
            except (TypeError, ValueError):
                continue
            if np.isnan(xi) or np.isnan(yi_f) or yi_f == 0:
                continue
            keep.append((xi, yi_f))
        if not keep:
            print(f"  {region_name:6s} vs {gt_col:9s}: n=0  (no valid rows)")
            continue
        xk = np.array([p[0] for p in keep])
        yk = np.array([p[1] for p in keep])
        rho, p = spearmanr(xk, yk)
        print(f"  {region_name:6s} vs {gt_col:9s}: n={len(keep):4d}  "
              f"rho={rho:+.4f}  p={p:.3g}")
    print("-" * 64)


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def main():
    print(f"Using device: {hok.DEVICE}")
    print(f"OARSI tasks:  {list(hok.OARSI_TASKS.keys())}")
    model, test_dataset, test_pids = load_model_and_datasets()
    print(f"Test set size: {len(test_pids)}")

    # 1) Demo: 9068305_L
    run_demo(model, test_dataset, test_pids)

    # 2) Per-region Spearman correlation on the test split
    run_correlation(model, test_dataset, test_pids)


if __name__ == "__main__":
    main()

   