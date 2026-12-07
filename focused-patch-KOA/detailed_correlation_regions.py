#!/usr/bin/env python
# coding: utf-8
"""
detailed_correlation_v2.py
==========================

Same goal as ``detailed_correlaton.py`` -- correlate the model heatmap with
ground-truth OARSI sub-scores on a per-region basis -- but with **three
different definitions of "region"** side-by-side, so the metric is no longer
biased toward whichever model you're testing:

    MASK_MODE = "polygon"        # <-- default: anatomically defined, model-free
    MASK_MODE = "bbox"           # axis-aligned box with padding (cheap alt)
    MASK_MODE = "patch_union"    # OLD behaviour: union of the 41 input patches

Why this matters
----------------
The old "patch union" mask is, by construction, the union of the 41 model
input patches. The CAM was *generated* from those patches, so the heatmap is
brightest exactly there -- and ``hot_px`` ends up == ``mask_px`` for every
region, regardless of what the model actually learned. That's not a useful
metric if you ever want to compare two models.

This file replaces that with **anatomically defined regions** (Option C of
our earlier discussion, Approach 1): the polygon for each region is drawn
**once** on a reference knee as a list of ``(landmark_index, dx, dy)``
offsets, then materialized for every other patient from their bonefinder
shapes. Zero per-patient annotation.

Workflow
--------
1.  Fill in ``OARSI_POLYGON_SPECS`` for one region at a time by running the
    click-to-record helper at the bottom of this file. Each call opens the
    reference knee, lets you click vertices, and writes a spec snippet to
    ``oarsi_specs/<REGION>.txt`` that you paste back into
    ``OARSI_POLYGON_SPECS``.

2.  Once all six regions are filled, run ``python detailed_correlation_v2.py``
    to execute the demo (per-region heatmap overlay on the reference knee)
    and the full per-region Spearman correlation on the test set.

3.  Toggle ``MASK_MODE`` between ``"polygon"``, ``"bbox"`` and
    ``"patch_union"`` to reproduce the ablation table in your paper.

Dependencies
------------
    Same as ``detailed_correlaton.py``: torch, pytorch-grad-cam, h5py, etc.
    Adds: ``cv2`` (already required by the existing module).
"""

# --------------------------------------------------------------------------- #
# Imports
# --------------------------------------------------------------------------- #
import os
import random
import warnings
import argparse
import json

import h5py
import numpy as np
import pandas as pd
import cv2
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
# Configuration
# --------------------------------------------------------------------------- #
# Which region definition to use for the per-region metric.  See module
# docstring.  "polygon" is the new default; "patch_union" reproduces the old
# behaviour; "bbox" is a cheap, model-free middle ground.
MASK_MODE = "polygon"

# Reference patient used to (a) draw the polygons, (b) run the single-image
# demo.  Choose a knee with mid-range KL and a clear bonefinder shape -- the
# existing demo uses 9068305.
RECORD_REFERENCE_ID   = "9068305"
RECORD_REFERENCE_SIDE = "L"

# Where to dump the click-to-record outputs (one file per region).
SPEC_DUMP_DIR = "oarsi_specs"


# --------------------------------------------------------------------------- #
# OARSI region definitions
# --------------------------------------------------------------------------- #
# Same landmark-index lists as detailed_correlaton.py.
OARSI_REGIONS = {
    "FL":     np.arange(8, 15),                       # femur-lateral outline
    "FM":     np.arange(22, 29),                      # femur-medial outline
    "TL":     np.arange(43, 50),                      # tibia-lateral outline
    "TM":     np.arange(61, 68),                      # tibia-medial outline
    "JSN L":  np.concatenate([np.arange(12, 16), np.arange(47, 52)]),
    "JSN M":  np.concatenate([np.arange(20, 25), np.arange(58, 63)]),
}

REGION_GT_COL = {
    "FL":     "gt_osfl",
    "FM":     "gt_osfm",
    "TL":     "gt_ostl",
    "TM":     "gt_ostm",
    "JSN L":  "gt_jsnl",
    "JSN M":  "gt_jsnm",
}

# Per-region (L, R, T, B) padding for the bounding-rectangle visualization
# AND for the "bbox" mask mode.  Mirrors detailed_correlaton.py.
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

# CAM "hot" threshold for the heatmap intensity metric.
HOT_THRESHOLD = 0.5


# --------------------------------------------------------------------------- #
# POLYGON SPECS -- fill these in by running record_polygon_spec()
# --------------------------------------------------------------------------- #
# Each region is a closed polygon defined as a list of (anchor_idx, dx, dy)
# entries.  (anchor_idx, dx, dy) means "the vertex is at
# bonefinder_shapes[anchor_idx] + (dx, dy)".  The last vertex should equal
# the first to close the polygon.
#
# You don't have to redraw this for every patient: once the spec is filled
# in here, materialize_polygon() below stamps the polygon onto any new knee
# by anchoring to that patient's bonefinder shapes.
#
# To fill in the blanks:
#     python detailed_correlation_v2.py --record FL
#     python detailed_correlation_v2.py --record FM
#     ...
# Each invocation opens the reference knee, lets you click vertices, and
# writes the captured spec to oarsi_specs/<region>.txt.  Paste the contents
# into the matching list below.

OARSI_POLYGON_SPECS_LEFT = {
    # Each region is a closed polygon: (anchor_idx, dx, dy) vertices,
    # expressed as offsets (in image pixels) from a bonefinder landmark.
    # The (dx, dy) values below are *illustrative* defaults -- they give
    # a tight shape around each landmark cluster so the mini demo has
    # something to draw.  Refine them with `python ... --record FL` etc.
    # once you have a working interactive matplotlib session.

    # FL: femur-lateral, landmarks 8..14 (clockwise around the lateral condyle)
    "FL": [(8, -2.3, -0.2), (8, +20.7, +6.2), (9, +15.5, +3.6), (10, +25.5, -0.1), (11, +18.6, -0.0), (12, +25.6, +3.5), (12, +1.7, +24.8), (48, -7.3, -16.6), (49, -2.1, -15.3), (15, -0.8, +17.7), (15, -0.8, -4.6), (14, +0.4, -1.2), (13, +0.4, +0.3), (12, -1.4, +0.1), (11, -0.7, -0.4), (10, -1.5, -0.1), (9, -16.3, +13.0), (9, -0.4, -0.5), (8, +0.1, +20.0), (8, -2.9, -0.9)],


    # FM: femur-medial, landmarks 22..28 (mirror of FL)
    "FM": [(28, +1.4, -0.5), (27, +4.0, +1.2), (26, +5.0, +0.8), (25, +2.3, -0.4), (24, -15.8, -15.4), (24, +3.0, -12.7), (23, +1.7, -12.3), (22, +1.4, -12.0), (21, +0.0, 0), (21, +5.0, 13), (22, +4.0, 15), (23, -0.1, 12.5), (24, -2.9, 15.3), (24, -30.0, 13.1), (25, -23.9, +13.2), (26, -26.7, +27.3), (26, -28.0, -3.1), (27, -25.7, +19.3), (27, -26.4, -5.2), (28, -28.9, +14.3), (28, -18.6, -5.7)],


    # TL: tibia-lateral, landmarks 43..49
    "TL": [(50, -0.5, +0.0), (49, +0.5, -0.1), (48, +0.7, +0.6), (47, -4.9, -3.1), (47, +15.4, -0.3), (46, +1.3, -3.0), (45, +9.4, -17.0), (45, +1.1, +0.9), (45, -12.0, +17.5), (44, -0.9, +1.5), (43, -0.8, +1.0), (43, +14.7, +0.2), (44, +13.7, +16.2), (44, +29.2, -6.9), (45, +26.9, +17.1), (45, +32.8, -11.4), (46, +26.3, +11.7), (46, +25.9, -4.2), (47, +32.8, +8.4), (47, +30.4, -11.5), (47, +9.8, -21.8), (47, -3.3, -26.1), (48, +0.7, -18.9), (14, +2.0, +13.6), (50, +9.0, -17.5), (50, +1.5, -5.2)],


    # TM: tibia-medial, landmarks 61..67
    "TM": [(67, +1.4, -0.1), (66, -0.4, -1.5), (65, +0.2, -1.0), (64, -0.4, -0.5), (63, -8.8, +4.3), (63, -0.4, -2.2), (62, -11.4, -3.0), (62, +2.7, +0.2), (61, -1.3, -2.5), (60, +1.6, -1.3), (21, +3.0, +12.8), (22, +0.7, +6.4), (23, -1.7, +4.6), (24, +0.6, +11.5), (63, -19.6, -11.5), (63, -24.3, +13.7), (64, -17.6, -3.3), (64, -12.5, +21.5), (65, -18.9, +8.8), (66, -19.5, +2.7), (67, -16.8, +6.9), (67, -5.6, +2.7)],


    # JSN L: lateral joint space, landmarks 12..15 (femoral) + 47..51 (tibial)
    "JSN L": [(16, +6.7, +11.9), (15, +1.0, -0.2), (14, +0.2, -1.2), (13, -0.7, -1.3), (12, +0.5, -1.1), (12, +14.0, +24.3), (47, +4.9, -0.0), (48, -2.6, +0.9), (49, -2.4, -2.6), (50, -0.3, -2.1), (51, -4.5, -1.2), (16, +5.1, +21.8)],


    # JSN M: medial joint space, landmarks 20..24 (femoral) + 58..62 (tibial)
    "JSN M": [(24, +0.4, -0.1), (23, -0.7, -1.3), (22, -0.0, -1.8), (21, -0.1, -0.5), (20, -3.0, -1.1), (58, -0.3, +0.8), (59, +1.3, -0.6), (60, +0.3, -1.5), (61, +1.2, +0.5), (62, +0.8, +1.6), (63, +0.9, -0.7), (24, -1.2, -1.3)],

}


# --------------------------------------------------------------------------- #
# RIGHT-KNEE POLYGON SPECS  (start empty -- fill with --record <REG> --side R)
# --------------------------------------------------------------------------- #
OARSI_POLYGON_SPECS_RIGHT = {
    # Fill it in with:
    #   python detailed_correlation_v2.py --record FL --side R
    #   python detailed_correlation_v2.py --record FM --side R
    #   ... and so on for TL, TM, "JSN L", "JSN M".
    # Until all 6 are filled, --mini-demo --side R and the main
    # pipeline will fail with a clear error pointing at the missing one.

    "FL": [(8, -0.8, -0.7), (9, +1.5, -0.7), (10, +0.8, -0.2), (11, -0.8, +0.7), (12, -19.4, -19.6), (12, +0.5, +0.6), (13, +0.1, +0.3), (14, -1.0, +0.1), (15, -12.6, +2.5), (50, -4.0, -22.0), (14, +2.6, +19.1), (13, +3.3, +21.7), (13, -22.1, +20.6), (12, -3.1, +28.0), (12, -27.7, +18.9), (12, -38.0, -1.8), (11, -45.7, +14.2), (11, -48.9, -12.4), (9, -24.3, +19.6), (8, -23.9, +20.7), (8, -24.3, -1.1)],
    "FM": [(28, +1.3, -1.1), (27, +3.6, +3.2), (26, +0.2, +2.3), (25, +1.4, -0.4), (24, +0.7, -2.2), (23, +2.3, -1.0), (22, +1.7, -0.4), (22, +0.6, +9.8), (22, +18.1, +7.7), (23, -12.2, +10.6), (23, -0.0, +7.6), (23, +22.3, +3.9), (24, -5.1, +22.9), (24, +10.0, +14.8), (24, +23.7, -8.6), (25, +36.1, +8.1), (25, +32.1, -12.0), (26, +31.3, +1.0), (27, +32.1, +2.7)],
    "TL": [(43, -0.8, +0.3), (44, -0.9, +0.3), (45, -0.4, -0.8), (45, -20.0, -18.0), (46, +0.5, +0.2), (47, -16.6, +4.9), (47, +3.4, -5.4), (48, +2.5, +0.1), (49, +0.0, -0.4), (50, -1.3, -1.9), (50, -5.7, -18.4), (14, -8.8, +18.9), (48, +0.8, -19.7), (47, +1.8, -25.7), (47, -30.9, -8.9), (46, -25.9, -16.4), (46, -29.1, +23.3), (45, -26.8, +12.1), (44, -27.3, +8.0), (43, -21.1, +9.4)],
    "TM": [(61, -1.3, -1.3), (62, +1.0, -1.3), (63, +1.2, +0.1), (64, +1.6, +2.9), (65, +1.6, +2.6), (66, -0.9, -0.9), (67, +3.7, +5.1), (67, +21.2, -2.8), (66, +18.9, +1.1), (65, +17.0, +3.4), (64, +22.2, -2.7), (63, +27.8, -6.6), (63, -2.3, -15.7), (23, -0.7, +15.3), (62, -6.9, -13.7), (22, +15.1, +10.5), (22, +1.6, +14.1)],
    "JSN M": [(24, +0.4, -0.1), (23, -0.7, -1.3), (22, -0.0, -1.8), (21, -0.1, -0.5), (20, -3.0, -1.1), (58, -0.3, +0.8), (59, +1.3, -0.6), (60, +0.3, -1.5), (61, +1.2, +0.5), (62, +0.8, +1.6), (63, +0.9, -0.7), (24, -1.2, -1.3)],
    "JSN L": [(16, +6.7, +11.9), (15, +1.0, -0.2), (14, +0.2, -1.2), (13, -0.7, -1.3), (12, +0.5, -1.1), (12, +14.0, +24.3), (47, +4.9, -0.0), (48, -2.6, +0.9), (49, -2.4, -2.6), (50, -0.3, -2.1), (51, -4.5, -1.2), (16, +5.1, +21.8)],



}


# --------------------------------------------------------------------------- #
# Side-aware accessor -- single source of truth for "which dict do I use?".
# --------------------------------------------------------------------------- #
def get_polygon_specs(side):
    """Return the per-side OARSI polygon spec dict.

    Raises ValueError if the chosen side's spec dict is missing any
    of the required regions, so the user gets a clear error instead
    of a silently-empty mask.  The error message also tells them which
    ``--record`` command to run to fix it.
    """
    if side == "L":
        specs = OARSI_POLYGON_SPECS_LEFT
        which = "LEFT"
    elif side == "R":
        specs = OARSI_POLYGON_SPECS_RIGHT
        which = "RIGHT"
    else:
        raise ValueError(f"Unknown side {side!r}; expected 'L' or 'R'.")
    missing = [n for n in OARSI_REGIONS if n not in specs or not specs[n]]
    if missing:
        raise ValueError(
            f"OARSI_POLYGON_SPECS_{which} is missing entries for: {missing}.\n"
            f"  Run e.g. `python detailed_correlation_v2.py "
            f"--record FL --side {side}` to fill them in, then re-run."
        )
    return specs



# --------------------------------------------------------------------------- #
# Region helpers
# --------------------------------------------------------------------------- #
def region_bbox(points_2d, indices, padding):
    """Bounding box (xmin, ymin, xmax, ymax) for a region's landmark indices."""
    pad_l, pad_r, pad_t, pad_b = padding
    pts = points_2d[indices]
    xmin, ymin = pts.min(axis=0)
    xmax, ymax = pts.max(axis=0)
    return xmin - pad_l, ymin - pad_t, xmax + pad_r, ymax + pad_b


# --------------------------------------------------------------------------- #
# The three mask builders
# --------------------------------------------------------------------------- #
def build_patch_union_masks(shapes, image_shape, patch_half_size, patch_indices):
    """The OLD definition: union of the 41 input patches that fall in each
    region.  Biased toward the model under test -- kept for ablation only."""
    rows, cols = image_shape[:2]
    masks = {name: np.zeros((rows, cols), dtype=bool) for name in OARSI_REGIONS}

    idx_to_regions = {}
    for region_name, idx_list in OARSI_REGIONS.items():
        for i in idx_list:
            idx_to_regions.setdefault(int(i), []).append(region_name)

    for i_pt in patch_indices:
        regions_for_this_pt = idx_to_regions.get(int(i_pt), [])
        if not regions_for_this_pt:
            continue
        tl, br = hok.patchFromPoint(shapes[i_pt], size=patch_half_size)
        x0 = max(int(np.floor(tl[0])), 0)
        y0 = max(int(np.floor(tl[1])), 0)
        x1 = min(int(np.ceil(br[0])), cols)
        y1 = min(int(np.ceil(br[1])), rows)
        if x1 <= x0 or y1 <= y0:
            continue
        for r in regions_for_this_pt:
            masks[r][y0:y1, x0:x1] = True

    return masks


def build_bbox_masks(shapes, image_shape):
    """Option A: axis-aligned bounding box around the region's landmarks
    plus per-region padding.  Model-free, deterministic, cheap."""
    rows, cols = image_shape[:2]
    masks = {}
    for name, idx_list in OARSI_REGIONS.items():
        x0, y0, x1, y1 = region_bbox(shapes, idx_list, REGION_PADDING[name])
        x0 = max(0, int(np.floor(x0)))
        y0 = max(0, int(np.floor(y0)))
        x1 = min(cols, int(np.ceil(x1)))
        y1 = min(rows, int(np.ceil(y1)))
        m = np.zeros((rows, cols), dtype=bool)
        if x1 > x0 and y1 > y0:
            m[y0:y1, x0:x1] = True
        masks[name] = m
    return masks


def materialize_polygon(spec, shapes):
    """Anchor-relative spec -> absolute (N, 2) vertices in the image.

    `spec` is a list of ``(anchor_idx, dx, dy)`` entries.  The returned
    polygon is in row-major absolute coordinates (x, y) and is *closed* by
    appending the first vertex if the spec doesn't already close itself.
    """
    pts = []
    for entry in spec:
        anchor, dx, dy = entry
        x = float(shapes[int(anchor), 0] + float(dx))
        y = float(shapes[int(anchor), 1] + float(dy))
        pts.append([x, y])
    pts = np.asarray(pts, dtype=np.float32)
    # Close the polygon if it isn't already.
    if len(pts) >= 2 and not np.allclose(pts[0], pts[-1]):
        pts = np.vstack([pts, pts[:1]])
    return pts


def build_polygon_masks(shapes, image_shape, side, specs=None):
    """Option C: anatomical polygons, drawn once per side, propagated automatically.

    `side` must be 'L' or 'R' -- it picks which per-side spec dict to use
    (see ``get_polygon_specs``).  ``specs`` overrides the lookup if you want
    to pass in something custom.  Returns ``{region_name: bool (H, W) mask}``.
    """
    if specs is None:
        specs = get_polygon_specs(side)

    rows, cols = image_shape[:2]
    masks = {name: np.zeros((rows, cols), dtype=bool) for name in OARSI_REGIONS}

    for name, spec in specs.items():
        if name not in OARSI_REGIONS:
            warnings.warn(f"[polygon] {name!r} not in OARSI_REGIONS; skipping.")
            continue
        if not spec:
            continue
        poly = materialize_polygon(spec, shapes)
        if (
            (poly[:, 0] < 0).any()
            or (poly[:, 0] > cols).any()
            or (poly[:, 1] < 0).any()
            or (poly[:, 1] > rows).any()
        ):
            warnings.warn(
                f"[polygon] {name} (side {side}): some vertices fall outside "
                f"the image ({cols}x{rows}). Filling what's inside; you may "
                f"want to re-record this region on a larger crop."
            )
        m8 = np.zeros((rows, cols), dtype=np.uint8)
        cv2.fillPoly(m8, [np.round(poly).astype(np.int32)], 1)
        masks[name] = m8.astype(bool)
    return masks


def build_masks(shapes, image_shape, side, patch_half_size, patch_indices):
    """Dispatcher for the three region definitions.

    ``side`` ('L' or 'R') is only used by the polygon mode to pick the
    correct per-side spec dict; bbox and patch_union are side-agnostic.
    """
    if MASK_MODE == "polygon":
        return build_polygon_masks(shapes, image_shape, side=side)
    if MASK_MODE == "bbox":
        return build_bbox_masks(shapes, image_shape)
    if MASK_MODE == "patch_union":
        return build_patch_union_masks(
            shapes, image_shape, patch_half_size, patch_indices
        )
    raise ValueError(
        f"Unknown MASK_MODE={MASK_MODE!r}. "
        f"Use 'polygon', 'bbox', or 'patch_union'."
    )


# --------------------------------------------------------------------------- #
# Per-region intensity from a CAM ensemble
# --------------------------------------------------------------------------- #
def intensity_per_region(ensemble, masks, image_shape):
    """ensemble: (N_patches, H_cam, W_cam) -- per-patch CAM in [0, 1].
    masks:    {region_name: bool array of shape image_shape}.
    Returns  {region_name: (mean_intensity, hot_pixel_count)}.
    """
    h_cam, w_cam = ensemble.shape[1], ensemble.shape[2]
    cam_sum = ensemble.sum(axis=0)
    if cam_sum.max() > 0:
        cam_sum = cam_sum / cam_sum.max()
    cam_t = torch.from_numpy(cam_sum).float().unsqueeze(0).unsqueeze(0)
    cam_up = F.interpolate(
        cam_t, size=image_shape, mode="bilinear", align_corners=False
    ).squeeze().numpy()

    out = {}
    for region_name, mask in masks.items():
        if mask.sum() == 0:
            out[region_name] = (float("nan"), 0)
            continue
        vals = cam_up[mask]
        out[region_name] = (
            float(np.nanmean(vals)),
            int(np.sum(vals > HOT_THRESHOLD)),
        )
    return out


# --------------------------------------------------------------------------- #
# Helpers reused from detailed_correlaton.py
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
    """Run the model on dataset[index_in_dataset] and return the mean-of-5 CAM
    ensemble for the predicted KL class."""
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
# Load model + dataset
# --------------------------------------------------------------------------- #
def load_model_and_datasets():
    random.seed(hok.SEED)
    np.random.seed(hok.SEED)
    torch.manual_seed(hok.SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(hok.SEED)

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

    if os.path.isfile(hok.MEAN_STD_FILE_PATH):
        mean_vector, std_vector = np.load(hok.MEAN_STD_FILE_PATH)
    else:
        mean_vector = np.zeros(1)
        std_vector = np.ones(1)

    val_test_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean_vector.tolist(), std=std_vector.tolist()),
    ])

    test_dataset = hok.KneeMILDataset(hok.H5_FILE, test_pids,
                                       transform=val_test_transform)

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
# Reference-knee loaders (for the click-to-record helper and the demo)
# --------------------------------------------------------------------------- #
def load_reference_image(
    patient_id=RECORD_REFERENCE_ID,
    side=RECORD_REFERENCE_SIDE,
    png_path=None,
):
    """Load the reference DICOM and the corresponding 74 landmarks for the
    side given in the function call.

    If ``png_path`` is given we read the PNG (e.g. ``ecam/9932578_R.png``);
    otherwise we fall back to ``Bilateral_PA_Fixed_Flexion_Knee/<id>.dcm``.
    """
    if png_path is not None and os.path.isfile(png_path):
        img = cv2.imread(png_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Failed to read PNG: {png_path}")
        return img.astype(np.float64)
    #hok.DEFAULT_DICOM_DIR
    dcm_path = os.path.join("Bilateral_PA_Fixed_Flexion_Knee", f"{patient_id}.dcm")
    if not os.path.isfile(dcm_path):
        raise FileNotFoundError(
            f"DICOM not found for patient {patient_id} at {dcm_path}"
        )
    dcm = pydicom.dcmread(dcm_path)
    img = dcm.pixel_array.astype(np.float64)
    img = hok.process_xray(img, 5, 99, 65535)
    return img.reshape((dcm.Rows, dcm.Columns))


def load_reference_shapes(patient_id=RECORD_REFERENCE_ID):
    """Return the 74 left/right landmarks for the reference patient from the
    bonefinder npz shipped with the repo."""
    if not os.path.isfile(hok.DEFAULT_BONEFINDER_NPZ):
        raise FileNotFoundError(
            f"Bonefinder npz not found at {hok.DEFAULT_BONEFINDER_NPZ}"
        )
    bf_ids, shapes_L_all, shapes_R_all = hok.load_bonefinder_shapes(
        hok.DEFAULT_BONEFINDER_NPZ
    )
    bf_ids_list = list(bf_ids)
    if patient_id not in bf_ids_list:
        raise ValueError(
            f"Patient {patient_id!r} not in bonefinder npz. "
            f"Available (first 5): {bf_ids_list[:5]}"
        )
    i = bf_ids_list.index(patient_id)
    return shapes_L_all[i], shapes_R_all[i]

# --------------------------------------------------------------------------- #
# Click-to-record helper
# --------------------------------------------------------------------------- #
def record_polygon_spec(
    region_name,
    image=None,
    shapes_L=None,
    shapes_R=None,
    side=None,
    patient_id=RECORD_REFERENCE_ID,
    png_path=None,
    dump_dir=SPEC_DUMP_DIR,
):
    """Click ~6-8 vertices around ``region_name`` on the reference knee.

    On each click, the nearest bonefinder landmark is used as the *anchor*
    and the click offset is captured as ``(dx, dy)``.  The captured list is
    both printed (so you can copy it) and written to
    ``<dump_dir>/<REGION>.txt`` (so you can paste it into
    ``OARSI_POLYGON_SPECS``).

    Usage:
        python detailed_correlation_v2.py --record FL
    """
    if side is None:
        side = RECORD_REFERENCE_SIDE
    # Pick the per-side spec dict up-front so the rest of the function
    # can append to it / save it with the right name.  We don't call
    # get_polygon_specs() here because the user is allowed to *create*
    # the entry (it might not exist yet for an unrecorded side).
    if side == "L":
        _specs_for_side = OARSI_POLYGON_SPECS_LEFT
    elif side == "R":
        _specs_for_side = OARSI_POLYGON_SPECS_RIGHT
    else:
        raise ValueError(f"Unknown side {side!r}; expected 'L' or 'R'.")
    if region_name not in OARSI_REGIONS:
        raise ValueError(
            f"Unknown region {region_name!r}. "
            f"Valid: {list(OARSI_REGIONS)}"
        )
    if image is None:
        image = load_reference_image(patient_id=patient_id, side=side,
                                     png_path=png_path)
    if shapes_L is None or shapes_R is None:
        shapes_L, shapes_R = load_reference_shapes(patient_id=patient_id)
    shapes = shapes_L if side == "L" else shapes_R

    region_anchors = list(np.asarray(OARSI_REGIONS[region_name]).tolist())

    fig, ax = plt.subplots(figsize=(12, 14))
    ax.imshow(image, cmap="gray")
    ax.scatter(shapes[:, 0], shapes[:, 1], c="red", s=10, zorder=3)
    for i_pt in range(len(shapes)):
        ax.annotate(str(i_pt), shapes[i_pt], color="red", fontsize=7,
                    zorder=4)
    for i in region_anchors:
        # facecolors="none" + edgecolors=... (no c=) so matplotlib
        # does not complain about c vs facecolor precedence.
        ax.scatter(shapes[i, 0], shapes[i, 1], s=300, marker="s",
                   facecolors="none", edgecolors="yellow",
                   linewidths=2, zorder=5)
    ax.set_title(
        f"Patient {patient_id}_{side}  --  region {region_name}\n"
        f"Click ~6-8 vertices clockwise around the {region_name} region. "
        f"Yellow squares = suggested anchors. Close the window when done."
    )
    ax.axis("off")

    captured = []

    def onclick(event):
        if event.xdata is None or event.ydata is None:
            return
        if event.button != 1:
            return
        x, y = float(event.xdata), float(event.ydata)
        dists = np.linalg.norm(shapes - np.array([[x, y]]), axis=1)
        anchor = int(np.argmin(dists))
        dx, dy = x - shapes[anchor, 0], y - shapes[anchor, 1]
        captured.append((anchor, dx, dy))
        print(f"  v{len(captured):02d}  anchor={anchor:2d}  "
              f"shapes[{anchor}]=({shapes[anchor, 0]:.0f},{shapes[anchor, 1]:.0f})  "
              f"+({dx:+.0f}, {dy:+.0f})")
        ax.plot(x, y, "g+", markersize=18, markeredgewidth=2, zorder=6)
        fig.canvas.draw()

    def onkey(event):
        if event.key in ("escape", "q"):
            plt.close(fig)

    fig.canvas.mpl_connect("button_press_event", onclick)
    fig.canvas.mpl_connect("key_press_event", onkey)
    plt.show()

    if not captured:
        print(f"[record_polygon_spec] no vertices captured for {region_name}.")
        print("  (This usually means the matplotlib window was closed")
        print("   before any click was registered, or the GUI backend")
        print("   did not deliver button_press_event -- e.g. SSH")
        print("   without X forwarding, or a non-interactive backend.)")
        # Non-interactive fallback: ask the user to type the spec as a
        # Python list literal in the terminal. Each entry is (anchor, dx, dy).
        try:
            print()
            print(f"  FALLBACK: type the polygon spec for {region_name}")
            print("  as a Python list literal, e.g.")
            print("      [(8, 30, -20), (9, 25, -30), ...]")
            print(f"  Anchor indices should come from {region_anchors} (or any 0..73).")
            print("  Press Enter on an empty line to abort.")
            raw = input("  spec> ").strip()
        except (EOFError, KeyboardInterrupt):
            raw = ""
        if not raw:
            return []
        try:
            parsed = eval(raw, {"__builtins__": {}}, {})
        except Exception as e:
            print(f"  [fallback] could not parse spec: {e}")
            return []
        if not isinstance(parsed, (list, tuple)):
            print(f"  [fallback] expected a list, got {type(parsed).__name__}")
            return []
        for entry in parsed:
            if (not isinstance(entry, (list, tuple))
                    or len(entry) != 3
                    or not all(isinstance(x, (int, float)) for x in entry)):
                print(f"  [fallback] bad entry {entry!r}; aborting.")
                return []
        captured = [(int(a), float(dx), float(dy)) for (a, dx, dy) in parsed]
        spec_str = ", ".join(f"({a}, {dx:+.1f}, {dy:+.1f})"
                             for (a, dx, dy) in captured)
        out_path = os.path.join(dump_dir, f"{region_name}_{side}.txt")
        os.makedirs(dump_dir, exist_ok=True)
        with open(out_path, "w") as f:
            f.write(f'    "{region_name}": [{spec_str}],\n')
        _specs_for_side[region_name] = list(captured)
        which = "LEFT" if side == "L" else "RIGHT"
        print(f"  [fallback] saved {len(captured)} vertices to {out_path}")
        print(f"  [fallback] appended to OARSI_POLYGON_SPECS_{which}[{region_name!r}]")
        print(f"  Paste this line into OARSI_POLYGON_SPECS_{which}:")
        print(f'      "{region_name}": [{spec_str}],')
        return captured

    os.makedirs(dump_dir, exist_ok=True)
    spec_str = ", ".join(f"({a}, {dx:+.1f}, {dy:+.1f})"
                         for (a, dx, dy) in captured)
    out_path = os.path.join(dump_dir, f"{region_name}_{side}.txt")
    with open(out_path, "w") as f:
        f.write(f'    "{region_name}": [{spec_str}],\n')
    # Also append to the in-memory per-side spec dict so a second
    # --record on the same side can build it up incrementally.
    _specs_for_side[region_name] = list(captured)
    which = "LEFT" if side == "L" else "RIGHT"
    print(f"\n[record_polygon_spec] Saved {len(captured)} vertices to {out_path}")
    print(f"[record_polygon_spec] Appended to OARSI_POLYGON_SPECS_{which}[{region_name!r}]")
    print(f"Paste this line into OARSI_POLYGON_SPECS_{which}:\n")
    print(f'    "{region_name}": [{spec_str}],')
    return captured

# --------------------------------------------------------------------------- #
# Per-region overlay visualization
# --------------------------------------------------------------------------- #
def render_per_region_overlay(
    image, shapes_L, shapes_R, target_side,
    ensemble, att_norm, pred_kl,
    patch_half_size, patch_dims, out_path,
    masks=None,
):
    """Save a DICOM-with-per-region-heatmap figure to ``out_path``.

    If ``masks`` is given, the polygon (or bbox, or patch-union) used for
    the metric is drawn on top of the heatmap in the region's colour.
    """
    fig, ax = plt.subplots(figsize=(12, 14))
    reds_alpha = hok.create_redsalpha()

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
        ax.annotate(str(i_pt),         shapes_L[i_pt], color="black", zorder=6)
        ax.annotate(str(i_pt + n_pts), shapes_R[i_pt], color="black", zorder=6)

    # Per-region bounding rectangles on the *target* side only.
    target_shapes = shapes_L if target_side == "L" else shapes_R
    for region_name, idx_list in OARSI_REGIONS.items():
        xmin, ymin, xmax, ymax = region_bbox(
            target_shapes, idx_list, REGION_PADDING[region_name]
        )
        color = REGION_COLORS[region_name]
        rect = patches.Rectangle(
            (xmin, ymin), xmax - xmin, ymax - ymin,
            linewidth=3, edgecolor=color, facecolor="none",
            alpha=0.9, zorder=7,
        )
        ax.add_patch(rect)
        if target_side == "L":
            label_x, ha = xmax + 10, "left"
        else:
            label_x, ha = xmin - 10, "right"
        ax.text(label_x, (ymin + ymax) / 2, region_name,
                color=color, fontsize=18, fontweight="bold",
                ha=ha, va="center", zorder=8)

    # Optionally outline the active MASK (polygon / bbox / patch-union) so
    # the user can see what the metric is actually computed over.
    if masks is not None:
        for region_name, mask in masks.items():
            color = REGION_COLORS[region_name]
            if mask.sum() == 0:
                continue
            # Draw the mask boundary by finding the contour.
            m8 = mask.astype(np.uint8)
            contours, _ = cv2.findContours(
                m8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            for cnt in contours:
                cnt = cnt.reshape(-1, 2)
                if len(cnt) < 3:
                    continue
                poly_patch = patches.Polygon(
                    cnt, closed=True, facecolor=color, alpha=0.08,
                    edgecolor=color, linewidth=1.2, zorder=4,
                )
                ax.add_patch(poly_patch)

    ax.set_title(
        f"{target_side}-knee  pred KL={pred_kl}   "
        f"[mask={MASK_MODE}]", fontsize=18
    )
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)

# --------------------------------------------------------------------------- #
# Demo
# --------------------------------------------------------------------------- #
def run_demo(model, test_dataset, test_pids):
    print("Running demo")
    target_id   = RECORD_REFERENCE_ID
    target_side = RECORD_REFERENCE_SIDE
    pid_side    = f"{target_id}_{target_side}"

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

    bare_pid = target_id
    bf_ids, shapes_L_all, shapes_R_all = hok.load_bonefinder_shapes(
        hok.DEFAULT_BONEFINDER_NPZ
    )
    bf_ids_list = list(bf_ids)
    if bare_pid not in bf_ids_list:
        warnings.warn(
            f"[demo] bare pid {bare_pid} not in bonefinder npz; "
            f"skipping demo."
        )
        return
    i_all = bf_ids_list.index(bare_pid)
    shapes_L = shapes_L_all[i_all]
    shapes_R = shapes_R_all[i_all]

    # Use the existing helper: try PNG first, fall back to DICOM.
    image = load_reference_image(patient_id=bare_pid, side=target_side)
    patch_half_size, patch_dims = hok.calculate_patch_sizes(image.shape)

    target_shapes = shapes_L if target_side == "L" else shapes_R
    masks = build_masks(
        target_shapes, image.shape, target_side, patch_half_size,
        hok.PATCH_POINT_INDICES,
    )
    region_intensities = intensity_per_region(
        ensemble, masks, image.shape
    )

    print(
        f"\nPer-region mean heatmap intensity for {pid_side} "
        f"(pred KL = {pred_kl})   [mask={MASK_MODE}, "
        f"hot_thresh={HOT_THRESHOLD}]:"
    )
    print(f"  {'region':6s}  {'mean_i':>9s}  {'hot_px':>7s}  "
          f"{'mask_px':>8s}  {'hot/mask':>9s}")
    print("  " + "-" * 50)
    for region_name in OARSI_REGIONS:
        mean_i, hot_n = region_intensities[region_name]
        mask_n = int(masks[region_name].sum())
        ratio = (hot_n / mask_n) if mask_n else float("nan")
        print(f"  {region_name:6s}  {mean_i:9.5f}  {hot_n:7d}  "
              f"{mask_n:8d}  {ratio:9.3f}")

    out_path = os.path.join(
        hok.DEFAULT_DICOM_DIR, "..", "inference", "demo",
        f"{pid_side}_{MASK_MODE}_oarsi_regions.png",
    )
    out_path = os.path.normpath(out_path)
    render_per_region_overlay(
        image=image, shapes_L=shapes_L, shapes_R=shapes_R,
        target_side=target_side, ensemble=ensemble,
        att_norm=att_norm, pred_kl=pred_kl,
        patch_half_size=patch_half_size, patch_dims=patch_dims,
        out_path=out_path, masks=masks,
    )
    print(f"\n[demo] Saved per-region overlay to: {out_path}")


# --------------------------------------------------------------------------- #
# Correlation loop
# --------------------------------------------------------------------------- #
def run_correlation(model, test_dataset, test_pids):
    csv_path = "./csv/ours_inference_v2_results.csv"
    df = pd.read_csv(csv_path)
    for col in set(REGION_GT_COL.values()):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    csv_index = {row["pid_side"]: row for _, row in df.iterrows()}

    bf_ids, shapes_L_all, shapes_R_all = hok.load_bonefinder_shapes(
        hok.DEFAULT_BONEFINDER_NPZ
    )
    bf_ids_list = list(bf_ids)
    bf_id_to_idx = {p: i for i, p in enumerate(bf_ids_list)}

    intensities = {r: [] for r in OARSI_REGIONS}
    gt_values   = {r: [] for r in OARSI_REGIONS}
    pid_sides_seen = []

    for i_pid, pid_side in enumerate(test_pids):
        if pid_side not in csv_index:
            continue
        bare_pid = pid_side.rsplit("_", 1)[0]
        if bare_pid not in bf_id_to_idx:
            print(f"[corr] {pid_side}: no bonefinder shapes; skipping")
            continue

        try:
            ensemble, _att, _pred_kl = build_cam_ensemble_for_index(
                i_pid, test_dataset, model, hok.DEVICE
            )
        except Exception as e:
            print(f"[corr] {pid_side}: CAM build failed ({e}); skipping")
            continue
        if ensemble is None:
            print(f"[corr] {pid_side}: model returned None; skipping")
            continue

        side = pid_side[-1]
        shapes = shapes_L_all[bf_id_to_idx[bare_pid]] if side == "L" \
                 else shapes_R_all[bf_id_to_idx[bare_pid]]
        cam_h, cam_w = ensemble.shape[1], ensemble.shape[2]
        patch_half_size, _patch_dims = hok.calculate_patch_sizes(
            (cam_h * 4, cam_w * 4)
        )
        masks = build_masks(
            shapes, (cam_h, cam_w), side, patch_half_size,
            hok.PATCH_POINT_INDICES,
        )
        region_intensities = intensity_per_region(
            ensemble, masks, (cam_h, cam_w)
        )

        row = csv_index[pid_side]
        for region_name in OARSI_REGIONS:
            mean_i, _hot_n = region_intensities[region_name]
            gt_col = REGION_GT_COL[region_name]
            intensities[region_name].append(mean_i)
            gt_values[region_name].append(row[gt_col])
        pid_sides_seen.append(pid_side)

    print(f"\n[corr] Built per-region intensities for "
          f"{len(pid_sides_seen)} test patients   [mask={MASK_MODE}].\n")

    print("Per-region Spearman correlation (heatmap intensity vs GT):")
    print("-" * 70)
    for region_name in OARSI_REGIONS:
        gt_col = REGION_GT_COL[region_name]
        x = np.array(intensities[region_name], dtype=float)
        y_raw = gt_values[region_name]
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
    print("-" * 70)


# --------------------------------------------------------------------------- #
# Mini demo: draw the 6 region polygons on the reference knee (no model)
# --------------------------------------------------------------------------- #
def mini_demo(patient_id=RECORD_REFERENCE_ID,
              side=RECORD_REFERENCE_SIDE,
              png_path=None,
              out_path=None):
    """Render the reference DICOM/PNG with the 6 OARSI region polygons
    overlaid, and save the result to ``out_path``.

    No model, no CAM, no correlation. Useful for sanity-checking
    ``OARSI_POLYGON_SPECS`` before running the full pipeline.
    """
    image = load_reference_image(patient_id=patient_id, side=side, png_path=png_path)
    shapes_L, shapes_R = load_reference_shapes(patient_id=patient_id)
    shapes = shapes_L if side == "L" else shapes_R

    fig, ax = plt.subplots(figsize=(12, 14))
    ax.imshow(image, cmap="gray")
    # All 74 bonefinder landmarks (small red dots + index labels).
    ax.scatter(shapes[:, 0], shapes[:, 1], c="red", s=8, zorder=3)
    for i in range(len(shapes)):
        ax.annotate(str(i), shapes[i], color="red", fontsize=6, zorder=4)

    # The 6 region polygons, looked up in the per-side dict.
    try:
        _specs_for_side = get_polygon_specs(side)
    except ValueError as e:
        # Re-raise with a friendlier hint: the user just needs to
        # run --record for the missing region on this side.
        raise SystemExit(
            f"[mini_demo] {e}\n"
            f"  (Tip: run `python detailed_correlation_v2.py "
            f"--record FL --side {side}` for each missing region, "
            f"then re-run --mini-demo.)"
        )
    for region_name, idx_list in OARSI_REGIONS.items():
        if region_name not in _specs_for_side:
            warnings.warn(f"[mini_demo] no spec for {region_name!r}; skipping.")
            continue
        spec = _specs_for_side[region_name]
        poly = materialize_polygon(spec, shapes)
        color = REGION_COLORS[region_name]
        # if region_name == "FM":
        ax.add_patch(patches.Polygon(
            poly, closed=True, facecolor=color, alpha=0.30,
            edgecolor=color, linewidth=2.0, zorder=5,
        ))
        
        #Label at the polygon centroid.
        # cx, cy = poly[:-1].mean(axis=0)
        # ax.text(cx, cy, region_name, color="black", fontsize=7,
        #         fontweight="bold", ha="center", va="center", zorder=6,)

    ax.set_title(
        f"Mini demo: {patient_id}_{side}  --  6 OARSI region polygons\n"
        f"(illustrative defaults -- refine with --record FL etc.)"
    )
    ax.axis("off")
    if out_path is None:
        out_path = f"mini_demo_{patient_id}_{side}.png"
    plt.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"[mini_demo] wrote {out_path}")
    return out_path


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _build_arg_parser():
    p = argparse.ArgumentParser(
        description=(
            "Per-OARSI-region Spearman correlation between model heatmap "
            "and ground-truth OARSI sub-scores, with three mask definitions "
            "(`polygon`, `bbox`, `patch_union`)."
        )
    )
    p.add_argument(
        "--record", metavar="REGION", default=None,
        help="Open the reference knee and click vertices to define a polygon "
             "for REGION on the side given by --side (default: L). Saves the "
             "spec to <SPEC_DUMP_DIR>/<REGION>_<SIDE>.txt and appends it to "
             "OARSI_POLYGON_SPECS_<LEFT|RIGHT>[REGION]. "
             "Example: --record FL --side R"
    )
    p.add_argument(
        "--mini-demo", action="store_true",
        help="Draw the 6 OARSI region polygons on the reference knee and "
             "save a PNG. No model, no CAM, no correlation. Useful for "
             "sanity-checking OARSI_POLYGON_SPECS before running the full "
             "pipeline. The output file is mini_demo_<patient>_<side>.png."
    )
    p.add_argument(
        "--mini-demo-out", default=None,
        help="Output path for --mini-demo (default: "
             "mini_demo_<patient>_<side>.png in the current directory)."
    )
    p.add_argument(
        "--mask-mode", dest="mask_mode", default=None,
        choices=("polygon", "bbox", "patch_union"),
        help="Override the module-level MASK_MODE for this run."
    )
    p.add_argument(
        "--demo-only", action="store_true",
        help="Only run the single-image demo, skip the correlation loop."
    )
    p.add_argument(
        "--corr-only", action="store_true",
        help="Only run the correlation loop, skip the single-image demo."
    )
    p.add_argument(
        "--patient", default=None,
        help="Override the reference patient id (default: 9068305)."
    )
    p.add_argument(
        "--side", default=None, choices=("L", "R"),
        help="Override the reference side (default: L)."
    )
    p.add_argument(
        "--png", default=None,
        help="Optional PNG path used for both --record and the demo "
             "(default: read from the reference patient's DICOM)."
    )
    return p


def main(argv=None):
    global MASK_MODE, RECORD_REFERENCE_ID, RECORD_REFERENCE_SIDE
    args = _build_arg_parser().parse_args(argv)

    if args.mask_mode is not None:
        MASK_MODE = args.mask_mode
    if args.patient is not None:
        RECORD_REFERENCE_ID = args.patient
    if args.side is not None:
        RECORD_REFERENCE_SIDE = args.side

    # --mini-demo: just draw the polygons on the reference knee and exit.
    if args.mini_demo:
        out = args.mini_demo_out or f"mini_demo_{RECORD_REFERENCE_ID}_{RECORD_REFERENCE_SIDE}.png"
        mini_demo(
            patient_id=RECORD_REFERENCE_ID,
            side=RECORD_REFERENCE_SIDE,
            png_path=args.png,
            out_path=out,
        )
        return 0

    # --record: just record the spec and exit.
    if args.record is not None:
        record_polygon_spec(
            region_name=args.record,
            patient_id=RECORD_REFERENCE_ID,
            side=RECORD_REFERENCE_SIDE,
            png_path=args.png,
        )
        return 0

    # Normal run: model + dataset + demo + correlation.
    model, test_dataset, test_pids = load_model_and_datasets()
    print(f"Test set size: {len(test_pids)}")
    print(f"MASK_MODE = {MASK_MODE!r}")

    # do_demo = (not args.corr_only)
    # do_corr = (not args.demo_only)

    # if do_demo:
    run_demo(model, test_dataset, test_pids)
    # if do_corr:
    # run_correlation(model, test_dataset, test_pids)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
