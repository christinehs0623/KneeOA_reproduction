"""
Per-patch bounding-box visualization for a single test patient (KL-only model).

This is a KL-only adaptation of ``detailed_correlation_box.py``:
    - the original box file uses the OARSI+KL multitask model
      ``CompleteMILModel_MultiTask_imedslab`` (heatmap_OARSI_KL.py)
    - this file uses the KL-only model ``CompleteMILModel`` from
      ``OARSI_folder/model.py`` (trained with quadratic-weighted kappa loss),
      loaded from ``models/ours_best_model_kl_kappa.pth``.

Companion to ``detailed_correlation_rectangle.py``:
    - the rectangle file draws the **6 OARSI region** rectangles
    - this file draws the **41 patch** rectangles (one per entry in
      ``PATCH_POINT_INDICES``) on top of the DICOM

Each patch box's edge color is mapped from its normalized attention weight
through ``plt.get_cmap('Reds')`` so high-attention patches stand out visually.

The axis limits are framed using the *target* knee only (the side you ask the
model about), but the boxes for the off-target knee are also drawn so you can
see what the model is looking at on the other side.

The demo targets patient 9068305_L (the same patient used by the other
``detailed_correlation_*`` demos) and saves
``./demo/{pid}_{side}_with_landmark_patch.jpg``.

Note: although the model only predicts KL, the per-region Spearman loop only
correlates CAM intensities with OARSI ground truth (read from
``kxr_sq_bu00.txt``), so the analysis side is unaffected.  Predicted KL
grade is still extracted from the model output for the demo overlay title.
"""

# Imports
import csv
import os

# Suppress all tqdm progress bars (used internally by pytorch_grad_cam)
# before any module that imports tqdm gets loaded.  Without this, every
# GradCAM/AblationCAM/ScoreCAM call prints a noisy 100%|...| N/N bar per
# patient (which clutters the log when you have 1787+ test patients and
# also makes it harder to spot the real [box_corr_kl] progress prints).
os.environ["TQDM_DISABLE"] = "1"

import random
import warnings
from typing import Dict, Iterable, List, Optional, Set, Tuple
import json
import numpy as np
import h5py
import torch
import torch.nn as nn
from scipy.stats import spearmanr
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import pydicom
import cv2
from matplotlib.colors import Normalize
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
from OARSI_folder.model import CompleteMILModel
from OARSI_folder.dataset import KneeMILDataset


KL_MODEL_PATH      = "models/ours_best_model_kl_kappa.pth"

KL_MEAN_STD_PATHS = [
    "models/mean_std_oai.npy",
]
KL_NUM_CLASSES = 5  # KL grades 0..4


def _load_mean_std_pair() -> Tuple[List[float], List[float]]:
    """Load the (mean, std) used to normalize input patches.  Returns two
    python lists suitable for ``torchvision.transforms.Normalize``.

    Tries, in order:
        1. Each path in ``KL_MEAN_STD_PATHS`` (e.g. ``models/mean_std_oai.npy``).
        2. ``hok.MEAN_STD_FILE_PATH`` from ``heatmap_OARSI_KL.py``.
        3. Hard-coded fallback ``(0.62710685, 0.18273235)`` from the original
           ``inference.py`` (broadcast across the 1 input channel of
           ``KneeMILDataset``).
    """
    fallback_path = getattr(hok, "MEAN_STD_FILE_PATH", None)
    for p in [p for p in KL_MEAN_STD_PATHS if p] + [fallback_path]:
        if not p:
            continue
        if not os.path.isfile(p):
            continue
        try:
            data = np.load(p, allow_pickle=True)
        except Exception:
            continue
        try:
            if isinstance(data, np.ndarray) and data.dtype == object and data.shape == (2,):
                mean, std = data[0], data[1]
            elif isinstance(data, np.ndarray) and data.shape == (2,) and data.dtype != object:
                mean, std = data[0], data[1]
            else:
                mean, std = data, None

            def _to_list(x):
                arr = np.asarray(x, dtype=np.float64)
                return arr.flatten().tolist()

            mean_list = _to_list(mean)
            std_list = _to_list(std) if std is not None else [1.0] * len(mean_list)
            if len(std_list) == 1 and len(mean_list) > 1:
                std_list = std_list * len(mean_list)
            if len(mean_list) == 1 and len(std_list) > 1:
                mean_list = mean_list * len(std_list)
            if not mean_list or not std_list:
                raise ValueError("Empty mean/std")

            if len(mean_list) > 1 or len(std_list) > 1:
                print(f"[box_corr_kl] Loaded mean has {len(mean_list)} vals, "
                      f"std has {len(std_list)} vals from {p}; "
                      f"trimming to length 1 for the KL-only model.")
                mean_list = mean_list[:1]
                std_list = std_list[:1]
            else:
                print(f"[box_corr_kl] Loaded mean={mean_list}, std={std_list} "
                      f"from {p}.")
            return mean_list, std_list
        except Exception:
            continue

    # Hard-coded fallback (broadcast across channels)
    print("[box_corr_kl] Using hard-coded fallback mean/std "
          "(0.62710685, 0.18273235) -- no .npy found in KL_MEAN_STD_PATHS.")
    return [0.62710685], [0.18273235]


def _get_layer_by_name(model: nn.Module, layer_name: str) -> nn.Module:
    """Retrieve a sub-module by dotted name (handles integer indices for
    ``Sequential`` containers, like ``conv_block3.0``)."""
    parts = layer_name.split(".")
    current = model
    for p in parts:
        if p.isdigit():
            current = current[int(p)]
        else:
            current = getattr(current, p)
    return current


def build_cam_ensemble_for_index(index_in_dataset, dataset, model, device):
    """
    Run the KL-only ``CompleteMILModel`` on ``dataset[index_in_dataset]`` and
    return the mean-of-5 CAM ensemble for the predicted KL class.

    Returns:
        ensemble: (N_patches, H_cam, W_cam) numpy float32
        att_norm:  (N_patches,) attention weights in [0, 1]
        pred_kl:   int -- argmax of the KL logits

    Forward return signature of ``CompleteMILModel`` is the 4-tuple
        (logits, att_scores, patch_embeds, agg_feats)
    so we do not unpack a per-task dict (unlike the multitask version).
    """
    patch_tensors, _kl, _id, _aux = dataset[index_in_dataset]
    patch_bag = torch.stack(patch_tensors).to(device)
    model.zero_grad()
    with torch.set_grad_enabled(False):
        out = model([patch_bag])
    if out is None:
        return None, None, None
    logits, att_scores, _pe, _ag = out
    pred_kl = int(torch.argmax(logits[0]).item())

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
    # The original inference.py hard-codes `patch_feature_extractor.conv_block3[0]`
    # but we keep the auto-detected name for robustness.
    if last_conv_name.endswith("conv_block3.0"):
        target_layer = [model.patch_feature_extractor.conv_block3[0]]
    else:
        target_layer = [_get_layer_by_name(model.patch_feature_extractor, last_conv_name)]

    n_patches = patch_bag.shape[0]
    targets = [ClassifierOutputTarget(pred_kl)] * n_patches

    cams = []
    for CamCls in (GradCAM, GradCAMPlusPlus, ScoreCAM, AblationCAM, LayerCAM):
        cam = CamCls(model=model.patch_feature_extractor, target_layers=target_layer)
        cams.append(cam(input_tensor=patch_bag, targets=targets))
    ensemble = np.mean(np.stack(cams, axis=0), axis=0)
    return ensemble, att_norm, pred_kl


def load_model_and_datasets():
    """Self-contained loader: train/val/test split (same logic as
    ``detailed_correlation_rectangle.load_model_and_datasets``) +
    KL-only ``CompleteMILModel`` weights from ``models/ours_best_model_kl_kappa.pth``.
    """
    # Reproducibility
    random.seed(hok.SEED)
    np.random.seed(hok.SEED)
    torch.manual_seed(hok.SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(hok.SEED)

    # Test-patient list

    TEST_PIDS_JSON = "test_pid.json"
    if not os.path.isfile(TEST_PIDS_JSON):
        raise FileNotFoundError(
            f"Canonical test set not found at {TEST_PIDS_JSON}. "
            f"This file is used by the other working inference scripts "
            f"(correlation_medial_lateral_ours_KL_only.py, etc.) and "
            f"must live next to detailed_correlation_box_KL.py on the "
            f"server."
        )
    with open(TEST_PIDS_JSON, "r") as f:
        test_pids = json.load(f)
    # Belt-and-braces: the canonical JSON already drops 9491446_R, but
    # keep the same safety net the other scripts have.
    for bad in ("9491446_R",):
        if bad in test_pids:
            test_pids.remove(bad)
    print(
        f"[box_corr_kl] Loaded {len(test_pids)} test patients from "
        f"{TEST_PIDS_JSON}"
    )

    # Mean / std (with the same fallback chain as the KL-only scripts).
    mean_list, std_list = _load_mean_std_pair()
    print(f"[box_corr_kl] Using mean={mean_list}, std={std_list}")

    val_test_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean_list, std=std_list),
    ])

    test_dataset = KneeMILDataset(hok.H5_FILE, test_pids,
                                  transform=val_test_transform)

    # KL-only model: 5-way classifier (KL grades 0..4).
    model = CompleteMILModel(
        feature_extractor_out_dim=hok.FEATURE_EXTRACTOR_OUT_DIM,
        num_classes=KL_NUM_CLASSES,
        aggregation_type=hok.AGGREGATION_TYPE,
    )
    if not os.path.isfile(KL_MODEL_PATH):
        raise FileNotFoundError(
            f"KL-only model not found at {KL_MODEL_PATH}"
        )
    state = torch.load(KL_MODEL_PATH, map_location=hok.DEVICE)
    # The KL-only model architecture matches the saved state dict exactly,
    # so we load strictly.  Fall back to non-strict only if keys drift.
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as e:
        warnings.warn(f"[box_corr_kl] strict load failed ({e}); "
                      f"falling back to strict=False.")
        model.load_state_dict(state, strict=False)
    model = model.to(hok.DEVICE)
    model.eval()

    return model, test_dataset, test_pids


"""
region_intensity.py

Aggregates the per-patch upper/lower attention-CAM intensities returned by
``attention_cam_upper_vs_lower_canvas`` (in per_patch_boxes.py) into the
6 OARSI regions (OSFL, OSFM, OSTL, OSTM, JSN_L, JSN_M).

Design notes
------------
- ``attention_cam_upper_vs_lower_canvas`` returns, per patch id (0..40):
    per_patch_point_idx[i]  -> the LOCAL landmark index (0..73) into the
                                target knee's own shape array (shapes_L or
                                shapes_R). This is NOT the global 0..147
                                label drawn on the combined-knee figure.
    per_patch_upper[i], per_patch_lower[i] -> summed/attention-weighted CAM
                                mass in the upper vs lower half of that
                                patch's box.

- "Combine upper and lower as one" == per-patch combined intensity:
      combined[i] = per_patch_upper[i] + per_patch_lower[i]

- Region membership is defined by landmark index ranges. For the LEFT knee
  you gave ranges already in local (0..73) form. For the RIGHT knee you
  gave ranges in the GLOBAL display-label form (74..147, as shown printed
  on the combined-knee figure), so we subtract the 74-point offset to get
  local indices before matching against per_patch_point_idx.

- Only patches whose landmark index falls inside PATCH_POINT_INDICES will
  actually contribute (there are 41 patches total, not 74 points), so a
  region can legitimately end up with 0, 1, or a handful of contributing
  patches -- this is reported explicitly (n_patches) so you can see
  coverage, not just a silent zero.
"""

# (typing + numpy are already imported at the top of the file)

# Region definitions (as given)

def _local_range(lo: int, hi: int, offset: int = 0) -> range:
    """Inclusive [lo, hi] -> Python range, shifted by -offset to go from
    global display-label space into local (0..73) shape-array space."""
    return range(lo - offset, hi - offset + 1)


def get_region_index_sets(side: str, n_pts: int = 74) -> Dict[str, Set[int]]:
    """Return {region_name: set(local_point_indices)} for the given side.

    side: "L" or "R"
    n_pts: number of landmarks per knee (74 in this dataset); used as the
           global-label offset for the right knee (global_idx - n_pts ==
           local_idx), matching how per_patch_boxes.py annotates
           shapes_R with str(i_pt + n_pts).
    """
    side = side.upper()

    if side == "L":
        osfl = _local_range(12, 17)
        osfm = _local_range(18, 25)
        ostl = _local_range(46, 55)
        ostm = _local_range(58, 64)
        jsn_l_idx = list(_local_range(12, 17)) + list(_local_range(46, 55))
        jsn_m_idx = list(_local_range(18, 25)) + list(_local_range(58, 64))

    elif side == "R":
        offset = n_pts  # global label -> local index
        osfl = _local_range(84, 91, offset)
        osfm = _local_range(93, 100, offset)
        ostl = _local_range(118, 127, offset)
        ostm = _local_range(129, 142, offset)
        jsn_l_idx = list(_local_range(85, 91, offset)) + list(_local_range(122, 126, offset))
        jsn_m_idx = list(_local_range(93, 98, offset)) + list(_local_range(129, 137, offset))

    else:
        raise ValueError(f"side must be 'L' or 'R', got {side!r}")

    return {
        "OSFL": set(osfl),
        "OSFM": set(osfm),
        "OSTL": set(ostl),
        "OSTM": set(ostm),
        "JSN_L": set(jsn_l_idx),
        "JSN_M": set(jsn_m_idx),
    }


# Aggregation

def compute_region_intensities(
    per_patch_point_idx: Iterable[int],
    per_patch_upper: Iterable[float],
    per_patch_lower: Iterable[float],
    region_index_sets: Dict[str, Set[int]],
) -> Dict[str, dict]:
    """Combine upper+lower per patch, then sum into each OARSI region.

    Returns
    -------
    {
      region_name: {
        "sum": float,          # total combined (upper+lower) intensity
        "mean": float,         # sum / n_patches (0 if no patches matched)
        "n_patches": int,      # how many of the 41 patches fell in range
        "patch_ids": [int...], # which patch ids (0..40) contributed
        "point_idx": [int...], # their local landmark indices
      },
      ...
    }
    """
    point_idx = np.asarray(list(per_patch_point_idx), dtype=np.int64)
    upper = np.asarray(list(per_patch_upper), dtype=np.float64)
    lower = np.asarray(list(per_patch_lower), dtype=np.float64)
    combined = upper + lower

    results = {
        name: {"sum": 0.0, "mean": 0.0, "n_patches": 0,
               "patch_ids": [], "point_idx": []}
        for name in region_index_sets
    }

    for i, pt in enumerate(point_idx):
        pt = int(pt)
        for region_name, idx_set in region_index_sets.items():
            if pt in idx_set:
                results[region_name]["sum"] += float(combined[i])
                results[region_name]["n_patches"] += 1
                results[region_name]["patch_ids"].append(i)
                results[region_name]["point_idx"].append(pt)

    for d in results.values():
        d["mean"] = d["sum"] / d["n_patches"] if d["n_patches"] > 0 else 0.0

    return results


def print_region_report(pid_side: str, region_results: Dict[str, dict]) -> None:
    print(f"\n[region intensity] {pid_side}")
    print(f"  {'region':>7s}  {'sum':>10s}  {'mean':>10s}  {'n_patch':>7s}  patch_ids (point_idx)")
    print("  " + "-" * 78)
    for name in ["OSFL", "OSFM", "OSTL", "OSTM", "JSN_L", "JSN_M"]:
        d = region_results[name]
        pairs = ", ".join(f"{pid}({pt})" for pid, pt in zip(d["patch_ids"], d["point_idx"]))
        print(f"  {name:>7s}  {d['sum']:10.6f}  {d['mean']:10.6f}  {d['n_patches']:7d}  {pairs}")


OARSI_GT_TXT_COLUMNS = {
    "OSFL":  "V00XROSFL",
    "OSFM":  "V00XROSFM",
    "OSTL":  "V00XROSTL",
    "OSTM":  "V00XROSTM",
    "JSN_L": "V00XRJSL",
    "JSN_M": "V00XRJSM",
}
# Per our earlier correction: SIDE=1 -> Right knee, SIDE=2 -> Left knee.
SIDE_CODE = {"R": "1", "L": "2"}


def lookup_oarsi_ground_truth(
    pid: str,
    side: str,
    txt_path: str = r"kxr_sq_bu00.txt",
    readprj: str = "15",
) -> Dict[str, Optional[int]]:
    """Look up the six OARSI sub-scores for one patient/knee in kxr_sq_bu00.txt.

    pid : str  -- bare patient id (e.g. "9068305"; no side suffix).
    side : str -- "L" or "R" (mapped to SIDE: L -> 2, R -> 1).
    txt_path : str -- path to kxr_sq_bu00.txt.
    readprj : str -- which OAI reading project to prefer (default "15",
                  the main clinical reading). If multiple rows match the
                  patient/side, the first row with READPRJ == readprj wins;
                  otherwise the first matching row is used.

    Returns a dict {"OSFL": int|None, ..., "JSN_M": int|None}.  Missing /
    empty cells become None (matches the convention used in
    detailed_correlation_rectangle.run_correlation).
    """
    side = side.upper()
    if side not in SIDE_CODE:
        raise ValueError(f"side must be 'L' or 'R', got {side!r}")
    side_code = SIDE_CODE[side]

    # Same parsing idiom as inference_broken.py:2241.
    txt_file = np.loadtxt(txt_path, dtype=str, delimiter="|", ndmin=2)
    header = txt_file[0]
    rows   = txt_file[1:]

    # Build a name -> column-index map from the header row.
    col_idx = {name: i for i, name in enumerate(header)}

    # Find every row matching (ID, SIDE).
    pid_rows = []
    for row in rows:
        if row[col_idx["ID"]] == pid and row[col_idx["SIDE"]] == side_code:
            pid_rows.append(row)

    if not pid_rows:
        return {k: None for k in OARSI_GT_TXT_COLUMNS}

    # Prefer the requested READPRJ; fall back to the first matching row.
    chosen = None
    for row in pid_rows:
        if row[col_idx["READPRJ"]] == readprj:
            chosen = row
            break
    if chosen is None:
        chosen = pid_rows[0]

    def _to_int(cell: str) -> Optional[int]:
        cell = cell.strip()
        if cell == "":
            return None
        try:
            return int(cell)
        except ValueError:
            try:
                return int(float(cell))
            except ValueError:
                return None

    out: Dict[str, Optional[int]] = {}
    for region, txt_col in OARSI_GT_TXT_COLUMNS.items():
        if txt_col not in col_idx:
            out[region] = None
        else:
            out[region] = _to_int(chosen[col_idx[txt_col]])
    return out

DEMO_REGIONS = ["OSFL", "OSFM", "OSTL", "OSTM", "JSN_L", "JSN_M"]


def write_demo_box_csv(
    pid_side: str,
    side: str,
    region_results: Dict[str, dict],
    gt: Dict[str, Optional[int]],
    out_path: str = r"./csv/our_detailed_box_demo_intensities.csv",
) -> str:
    """Write a one-row wide CSV with the OARSI ground truth + region
    intensity (sum / mean / n_patches / patch_ids) for the demo patient.

    Columns (per region: gt_<R>, sum_<R>, mean_<R>, n_patches_<R>, patch_ids_<R>):
        pid_side, side,
        gt_OSFL, sum_OSFL, mean_OSFL, n_patches_OSFL, patch_ids_OSFL,
        gt_OSFM, sum_OSFM, mean_OSFM, n_patches_OSFM, patch_ids_OSFM,
        gt_OSTL, sum_OSTL, mean_OSTL, n_patches_OSTL, patch_ids_OSTL,
        gt_OSTM, sum_OSTM, mean_OSTM, n_patches_OSTM, patch_ids_OSTM,
        gt_JSN_L, sum_JSN_L, mean_JSN_L, n_patches_JSN_L, patch_ids_JSN_L,
        gt_JSN_M, sum_JSN_M, mean_JSN_M, n_patches_JSN_M, patch_ids_JSN_M
    """
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    row: Dict[str, object] = {"pid_side": pid_side, "side": side}
    for region in DEMO_REGIONS:
        d = region_results[region]
        row[f"gt_{region}"]        = gt.get(region)
        row[f"sum_{region}"]       = round(float(d["sum"]), 6)
        row[f"mean_{region}"]      = round(float(d["mean"]), 6)
        row[f"n_patches_{region}"] = int(d["n_patches"])
        # Semicolon-joined so the CSV stays one row wide and readable.
        row[f"patch_ids_{region}"] = ";".join(str(x) for x in d["patch_ids"])

    fieldnames = ["pid_side", "side"]
    for region in DEMO_REGIONS:
        fieldnames += [
            f"gt_{region}",
            f"sum_{region}",
            f"mean_{region}",
            f"n_patches_{region}",
            f"patch_ids_{region}",
        ]

    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(row)

    return out_path


def build_summed_cam_canvas(
    image_shape, shapes_target, patch_point_indices,
    ensemble_cam, att_scores, patch_half_size, patch_dims, flip,):
    canvas = np.zeros(image_shape, dtype=np.float64)
    H, W = canvas.shape
    n_pts_avail = 0 if shapes_target is None or shapes_target.size == 0 else len(shapes_target)

    for i, point_idx in enumerate(patch_point_indices):
        if shapes_target is None or n_pts_avail == 0 or int(point_idx) >= n_pts_avail:
            continue

        center = shapes_target[int(point_idx)]
        cam_i = ensemble_cam[i]
        att_w = float(att_scores[i])

        resized = cv2.resize(cam_i, patch_dims, interpolation=cv2.INTER_LINEAR)
        if flip:
            resized = np.fliplr(resized)

        topLeft, botRight = hok.patchFromPoint(center, size=patch_half_size)
        x0, y0 = int(round(topLeft[0])), int(round(topLeft[1]))
        x1, y1 = int(round(botRight[0])), int(round(botRight[1]))
        if x1 <= x0 or y1 <= y0:
            continue

        target_w, target_h = x1 - x0, y1 - y0
        if resized.shape != (target_h, target_w):
            resized = cv2.resize(resized, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

        y0c, y1c = max(0, y0), min(H, y1)
        x0c, x1c = max(0, x0), min(W, x1)
        h_seg, w_seg = y1c - y0c, x1c - x0c
        if h_seg <= 0 or w_seg <= 0:
            continue

        sub = resized[(y0c - y0):(y0c - y0) + h_seg, (x0c - x0):(x0c - x0) + w_seg]
        canvas[y0c:y1c, x0c:x1c] += sub #* att_w

    return canvas


def attention_cam_upper_vs_lower_canvas(
    pid_side: str,
    target_shapes: np.ndarray,
    patch_point_indices: np.ndarray,
    canvas: np.ndarray,
    patch_half_size,
):
    side = pid_side[-1]
    pts  = target_shapes
    H, W = canvas.shape

    n_patches = len(patch_point_indices)
    per_patch_upper         = np.zeros(n_patches, dtype=np.float64)
    per_patch_lower         = np.zeros(n_patches, dtype=np.float64)
    per_patch_point_idx     = np.asarray(patch_point_indices, dtype=np.int64).copy()
    per_patch_landmark_xy   = np.zeros((n_patches, 2), dtype=np.float64)
    per_patch_side_dominant = ["skipped"] * n_patches

    n_pts_avail = 0 if pts is None or pts.size == 0 else len(pts)

    for i, point_idx in enumerate(patch_point_indices):
        per_patch_point_idx[i] = int(point_idx)

        if pts is None or n_pts_avail == 0 or int(point_idx) >= n_pts_avail:
            per_patch_side_dominant[i] = "skipped"
            continue

        center = pts[int(point_idx)]
        per_patch_landmark_xy[i] = center

        topLeft, botRight = hok.patchFromPoint(center, size=patch_half_size)
        x0, y0 = int(round(topLeft[0])), int(round(topLeft[1]))
        x1, y1 = int(round(botRight[0])), int(round(botRight[1]))

        x0c, x1c = max(0, x0), min(W, x1)
        y0c, y1c = max(0, y0), min(H, y1)
        if x1c <= x0c or y1c <= y0c:
            per_patch_side_dominant[i] = "skipped"
            continue

        y_mid_c = int(round((y0 + y1) / 2.0))
        y_mid_c = min(max(y_mid_c, y0c), y1c)

        upper_region = canvas[y0c:y_mid_c, x0c:x1c]
        lower_region = canvas[y_mid_c:y1c, x0c:x1c]

        w_upper = float(upper_region.mean()) if upper_region.size > 0 else 0.0
        w_lower = float(lower_region.mean()) if lower_region.size > 0 else 0.0

        per_patch_upper[i] = w_upper
        per_patch_lower[i] = w_lower

        if w_upper > w_lower:
            per_patch_side_dominant[i] = "upper"
        elif w_lower > w_upper:
            per_patch_side_dominant[i] = "lower"
        else:
            per_patch_side_dominant[i] = "tie"

    upper_intensity = float(per_patch_upper.sum())
    lower_intensity = float(per_patch_lower.sum())

    valid_y = per_patch_landmark_xy[:, 1] if n_patches > 0 else np.array([], dtype=np.float64)
    split_y = float(np.mean(valid_y)) if valid_y.size > 0 else float("nan")

    if upper_intensity > lower_intensity:
        dominant = "upper"
    elif lower_intensity > upper_intensity:
        dominant = "lower"
    else:
        dominant = "tie"

    return (side, upper_intensity, lower_intensity,
            per_patch_upper, per_patch_lower,
            per_patch_point_idx, per_patch_landmark_xy,
            per_patch_side_dominant, dominant, split_y)


# Per-patch bounding-box overlay
def render_patch_boxes_overlay(
    image, shapes_L, shapes_R,
    target_side, ensemble, att_norm,
    pred_kl, patch_half_size, patch_dims,
    out_path,
):
    """Save a DICOM-with-41-patch-boxes figure to ``out_path``.

    The figure framing (``ax.set_xlim`` / ``ax.set_ylim``) uses the
    *target* knee's landmark extent (padded by ``2 * patch_dims[0]``), but
    the patch rectangles are drawn for **both** knees so you can see the
    off-target side too.  The edge color of each box is the Reds colormap
    value of that patch's normalized attention weight.
    """
    # Colormap + normalizer (Reds over the per-patch attention weights).
    cmap = plt.get_cmap("Reds")
    if att_norm is None or len(att_norm) == 0:
        warnings.warn("[render_patch_boxes_overlay] empty att_norm; "
                      "falling back to all-black edges.")
        norm = Normalize(vmin=0.0, vmax=1.0)
    else:
        norm = Normalize(vmin=float(np.min(att_norm)),
                         vmax=float(np.max(att_norm)))

    # Big canvas so the boxes (and 73-landmark annotations) are readable.
    fig, ax = plt.subplots(figsize=(35, 43))

    # DICOM (bottom layer)
    hh, ww = image.shape
    ax.imshow(image, cmap="gray", origin="upper",
              extent=(0, ww, hh, 0), zorder=0)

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

    # Frame the figure around the *target* knee's landmark extent 
    if target_side == "L":
        active_shapes = shapes_L
    else:
        active_shapes = shapes_R
        
    if active_shapes.size > 0:
        w_max_t, h_max_t = np.max(active_shapes, axis=0)
        w_min_t, h_min_t = np.min(active_shapes, axis=0)
        pad = 2 * patch_dims[0]
        w_min, w_max = w_min_t - pad, w_max_t + pad
        h_min, h_max = h_min_t - pad, h_max_t + pad
        ax.set_xlim(w_min, w_max)
        ax.set_ylim(h_max, h_min)  # invert y so origin='upper' is honored
    ax.axis("off")

    # Landmark scatter + numeric labels on both knees
    ax.scatter(shapes_L[:, 0], shapes_L[:, 1], c="red", s=100, zorder=5)
    ax.scatter(shapes_R[:, 0], shapes_R[:, 1], c="red", s=100, zorder=5)
    n_pts = len(shapes_L)
    for i_pt in range(n_pts):
        ax.annotate(str(i_pt),
                    shapes_L[i_pt],
                    color="black", fontsize=24, zorder=6)
        ax.annotate(str(i_pt + n_pts),
                    shapes_R[i_pt],
                    color="black", fontsize=24, zorder=6)

    # ---- 41 patch boxes (both knees), edge color = Reds(att_norm[id]) -----
    n_patches = ensemble.shape[0]
    rectangle_dict = {}  # id -> {"L": (topLeft_L, botRight_L), "R": (topLeft_R, botRight_R)}

    for id, i_pt in enumerate(hok.PATCH_POINT_INDICES):
        if id >= n_patches:
            # more landmark indices than patches -- shouldn't happen with the
            # 41-patch bag but guard anyway
            break
        w = float(att_norm[id])
        edge_color = cmap(norm(w))

        # Left-knee box + its own center line
        topLeft_L, botRight_L = hok.patchFromPoint(
            shapes_L[i_pt], size=patch_half_size
        )
        rectL = patches.Rectangle(
            (topLeft_L[0], topLeft_L[1]),
            botRight_L[0] - topLeft_L[0],
            botRight_L[1] - topLeft_L[1],
            linewidth=2, edgecolor=edge_color, facecolor="none", zorder=7,)
        ax.add_patch(rectL)

        y_mid_L = (topLeft_L[1] + botRight_L[1]) / 2.0
        ax.plot(
            [topLeft_L[0], botRight_L[0]], [y_mid_L, y_mid_L],
            color="black", linewidth=2.5, linestyle="--", zorder=8,
        )

        # Right-knee box + its own center line
        topLeft_R, botRight_R = hok.patchFromPoint(
            shapes_R[i_pt], size=patch_half_size
        )
        rectR = patches.Rectangle(
            (topLeft_R[0], topLeft_R[1]),
            botRight_R[0] - topLeft_R[0],
            botRight_R[1] - topLeft_R[1],
            linewidth=2,
            edgecolor=edge_color,
            facecolor="none",
            zorder=7,
        )
        ax.add_patch(rectR)

        y_mid_R = (topLeft_R[1] + botRight_R[1]) / 2.0
        ax.plot([topLeft_R[0], botRight_R[0]], [y_mid_R, y_mid_R],
            color="black", linewidth=2.5, linestyle="--", zorder=8,)

        # Save both rectangles' coords 
        rectangle_dict[id] = {
            "i_pt": i_pt,
            "L": {"topLeft": topLeft_L, "botRight": botRight_L},
            "R": {"topLeft": topLeft_R, "botRight": botRight_R}}

    ax.set_title(f"{target_side}-knee  pred KL={pred_kl}", fontsize=30)

    # Save
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return rectangle_dict

# Demo: 9068305_L
def run_demo(model, test_dataset, test_pids):
    target_id = "9068305"
    target_side = "L"
    pid_side = f"{target_id}_{target_side}"

    if pid_side not in test_pids:
        warnings.warn(f"[demo] {pid_side} is not in test_pids -- demo skipped.")
        return

    test_index = test_pids.index(pid_side)
    print(f"\n[demo] Building patch-box overlay for {pid_side} ...")

    ensemble, att_norm, pred_kl = build_cam_ensemble_for_index(
        test_index, test_dataset, model, hok.DEVICE
    )
    if ensemble is None:
        warnings.warn(f"[demo] model returned None for {pid_side}; skipped.")
        return

    # Bonefinder shapes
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

    # DICOM 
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
    


    # Save 
    output_dir = "./demo"
    os.makedirs(output_dir, exist_ok=True)
    save_filename = f"{target_id}_{target_side}_with_landmark_patch.jpg"
    save_path = os.path.join(output_dir, save_filename)
    save_path = os.path.normpath(save_path)

    rectangle_dict = render_patch_boxes_overlay(
        image=image, shapes_L=shapes_L, shapes_R=shapes_R, target_side=target_side,
        ensemble=ensemble, att_norm=att_norm, pred_kl=pred_kl,
        patch_half_size=patch_half_size, patch_dims=patch_dims, out_path=save_path,)

    print(f"\n[demo] Saved patch-box overlay to: {save_path}")

    side_shapes = shapes_L if target_side == "L" else shapes_R
    side_pid_side = pid_side

    canvas = build_summed_cam_canvas(
        image_shape=image.shape,
        shapes_target=side_shapes,
        patch_point_indices=hok.PATCH_POINT_INDICES,
        ensemble_cam=ensemble,
        att_scores=att_norm,
        patch_half_size=patch_half_size,
        patch_dims=patch_dims,
        flip=(target_side == "L"),
    )

    (side_used,
     upper_intensity, lower_intensity,
     per_patch_upper, per_patch_lower,
     per_patch_point_idx, per_patch_landmark_xy,
     per_patch_side_dominant,
     dominant, split_y) = attention_cam_upper_vs_lower_canvas(
        pid_side=side_pid_side,
        target_shapes=side_shapes,
        patch_point_indices=hok.PATCH_POINT_INDICES,
        canvas=canvas,
        patch_half_size=patch_half_size,
    )


    print(
        f"\n[demo] attention_cam_upper_vs_lower_canvas for {target_id} "
        f"({side_used}-knee):"
    )
    print(
        f"  {side_used}-knee  split_y={split_y:8.1f}  "
        f"upper={upper_intensity:.6f}  lower={lower_intensity:.6f}  "
        f"-> dominant={dominant}"
    )
    print(
        f"  {'idx':>3s}  {'pt':>3s}  {'landmark (x, y)':>18s}  "
        f"{'upper':>10s}  {'lower':>10s}  {'side_dominant':>13s}"
    )
    print("  " + "-" * 70)
    for i in range(len(per_patch_point_idx)):
        pt_i = int(per_patch_point_idx[i])
        x_i, y_i = per_patch_landmark_xy[i]
        print(
            f"  {i:>3d}  {pt_i:>3d}  ({x_i:7.1f}, {y_i:7.1f})  "
            f"{per_patch_upper[i]:10.6f}  {per_patch_lower[i]:10.6f}  "
            f"{per_patch_side_dominant[i]:>13s}"
        )
    region_sets = get_region_index_sets(side=target_side, n_pts=len(side_shapes))
    region_results = compute_region_intensities(
        per_patch_point_idx=per_patch_point_idx,
        per_patch_upper=per_patch_upper,
        per_patch_lower=per_patch_lower,
        region_index_sets=region_sets,
    )
    print_region_report(pid_side, region_results)

    # Demo CSV: OARSI ground truth + per-region sum/mean
    # Look up the patient's OARSI sub-scores (OSFL/OSFM/OSTL/OSTM/JSL/JSM)
    # from kxr_sq_bu00.txt and write a one-row wide CSV combining them
    # with the per-region CAM intensities (sum, mean, n_patches, patch_ids).
    gt = lookup_oarsi_ground_truth(pid=target_id, side=target_side)
    print(
        f"\n[demo] OARSI ground truth for {target_id} ({target_side}-knee) "
        f"from kxr_sq_bu00.txt:"
    )
    for region in DEMO_REGIONS:
        print(f"  {region:>6s} = {gt[region]}")
    csv_path = write_demo_box_csv(
        pid_side=pid_side,
        side=target_side,
        region_results=region_results,
        gt=gt,
    )
    print(f"\n[demo] Wrote demo CSV -> {csv_path}")


OUTPUT_CSV_BOX  = r"./csv/our_detailed_box_intensities.csv"
OUTPUT_JSON_BOX = r"./csv/our_detailed_box_intensities.json"


def _process_one_patient_for_box_corr(
    pid_side: str,
    model,
    test_dataset,
    test_pids,
    bf_ids_list,
    shapes_L_all,
    shapes_R_all,
    patch_half_size,
    patch_dims,
):
    """Process one test patient and return a per-region row dict, or
    None if processing fails (missing patient in shapes NPZ, no DICOM,
    or model not in the test split).

    No image saving, No print -- pure data extraction.
    """
    target_id   = pid_side[:-2]
    target_side = pid_side[-1]

    if pid_side not in test_pids:
        print(
            f"[box_corr_kl] skip {pid_side}: not in test_pids "
            f"(unexpected; this should never fire from the main loop)",
            flush=True,
        )
        return None

    # Bonefinder shapes for this patient
    if target_id not in bf_ids_list:
        print(
            f"[box_corr_kl] skip {pid_side}: bare id {target_id!r} not in "
            f"bonefinder NPZ ({len(bf_ids_list)} ids loaded)",
            flush=True,
        )
        return None
    idx_all = bf_ids_list.index(target_id)
    shapes_L = shapes_L_all[idx_all]
    shapes_R = shapes_R_all[idx_all]

    # CAM ensemble from the model
    try:
        index_in_test = list(test_pids).index(pid_side)
    except ValueError:
        print(
            f"[box_corr_kl] skip {pid_side}: not found in test_pids.index() "
            f"(unexpected; pid_side is in test_pids above)",
            flush=True,
        )
        return None
    ensemble, att_norm, pred_kl = build_cam_ensemble_for_index(
        index_in_test, test_dataset, model, hok.DEVICE
    )

    # DICOM
    dicom_path = os.path.join(hok.DEFAULT_DICOM_DIR, f"{target_id}.dcm")
    if not os.path.isfile(dicom_path):
        dicom_path = hok.DEFAULT_DICOM_TEMPLATE.format(patient_id=target_id)
    if not os.path.isfile(dicom_path):
        print(
            f"[box_corr_kl] skip {pid_side}: DICOM not found at "
            f"{hok.DEFAULT_DICOM_DIR}/{target_id}.dcm",
            flush=True,
        )
        return None
    dicom_data = pydicom.dcmread(dicom_path)
    image = dicom_data.pixel_array.astype(np.float64)
    image = hok.process_xray(image, 5, 99, 65535)
    image = image.reshape((dicom_data.Rows, dicom_data.Columns))

    # Pick the side-specific shapes
    side_shapes = shapes_L if target_side == "L" else shapes_R

    # Build the per-patch summed CAM canvas 
    canvas = build_summed_cam_canvas(
        image_shape=image.shape,
        shapes_target=side_shapes,
        patch_point_indices=hok.PATCH_POINT_INDICES,
        ensemble_cam=ensemble,
        att_scores=att_norm,
        patch_half_size=patch_half_size,
        patch_dims=patch_dims,
        flip=(target_side == "L"),
    )

    #  Per-patch upper/lower split
    (_side_used,
     _upper_intensity, _lower_intensity,
     per_patch_upper, per_patch_lower,
     per_patch_point_idx, _per_patch_landmark_xy,
     _per_patch_side_dominant,
     _dominant, _split_y) = attention_cam_upper_vs_lower_canvas(
        pid_side=pid_side,
        target_shapes=side_shapes,
        patch_point_indices=hok.PATCH_POINT_INDICES,
        canvas=canvas,
        patch_half_size=patch_half_size,
    )

    # Aggregate into the 6 OARSI regions 
    region_sets = get_region_index_sets(side=target_side, n_pts=len(side_shapes))
    region_results = compute_region_intensities(
        per_patch_point_idx=per_patch_point_idx,
        per_patch_upper=per_patch_upper,
        per_patch_lower=per_patch_lower,
        region_index_sets=region_sets,
    )

    # Ground truth from kxr_sq_bu00.txt 
    gt = lookup_oarsi_ground_truth(pid=target_id, side=target_side)

    # Build the row
    row: Dict[str, object] = {
        "pid_side":  pid_side,
        "side":      target_side,
        "n_patches": int(len(hok.PATCH_POINT_INDICES)),
    }
    for region in DEMO_REGIONS:
        d = region_results[region]
        row[f"sum_{region}"]  = round(float(d["sum"]),  6)
        row[f"mean_{region}"] = round(float(d["mean"]), 6)
        row[f"gt_{region}"]   = gt.get(region)
    return row


def _resolve_patch_dims(test_pids, bf_ids_list, shapes_L_all, shapes_R_all):
    """Compute (patch_half_size, patch_dims) by loading the DICOM of the
    first test patient that has a DICOM on disk.  Falls back to
    (8, (16, 16)) -- the defaults used by heatmap_OARSI_KL -- if no
    DICOM is available.
    """
    for pid_side in test_pids:
        target_id = pid_side[:-2]
        if target_id not in bf_ids_list:
            continue
        dicom_path = os.path.join(hok.DEFAULT_DICOM_DIR, f"{target_id}.dcm")
        if not os.path.isfile(dicom_path):
            dicom_path = hok.DEFAULT_DICOM_TEMPLATE.format(patient_id=target_id)
        if not os.path.isfile(dicom_path):
            continue
        try:
            dicom_data = pydicom.dcmread(dicom_path)
            image = dicom_data.pixel_array.astype(np.float64)
            image = hok.process_xray(image, 5, 99, 65535)
            image = image.reshape((dicom_data.Rows, dicom_data.Columns))
            return hok.calculate_patch_sizes(image.shape)
        except Exception as e:
            print(f"[box_corr] Could not load DICOM for {target_id}: {e}")
            continue
    print("[box_corr] No DICOM found for any test patient; using default "
          "patch_half_size=8, patch_dims=(16, 16).")
    return 8, (16, 16)


def run_correlation(model, test_dataset, test_pids):
    """Per-region Spearman correlation between box-style CAM intensity
    (sum and mean) and the OARSI ground truth (from kxr_sq_bu00.txt),
    across the whole test split.

    Writes:
        ./csv/our_detailed_box_intensities.csv   (per-patient per-region table)
        ./csv/our_detailed_box_intensities.json  (same data, keyed by pid_side)

    Prints the per-region Spearman correlation summary (sum vs gt, mean vs gt).
    """
    # Load bonefinder shapes once
    bf_ids, shapes_L_all, shapes_R_all = hok.load_bonefinder_shapes(
        hok.DEFAULT_BONEFINDER_NPZ
    )
    bf_ids_list = list(bf_ids)
    print(f"[box_corr] Loaded {len(bf_ids_list)} patients from "
          f"{hok.DEFAULT_BONEFINDER_NPZ}")

    # Compute patch_half_size / patch_dims 
    patch_half_size, patch_dims = _resolve_patch_dims(
        test_pids, bf_ids_list, shapes_L_all, shapes_R_all
    )

    # Per-patient loop
    rows = []
    skipped = 0
    print("File are being processed... It make take a while")
    for pid_side in test_pids:
        try:
            row = _process_one_patient_for_box_corr(
                pid_side=pid_side,
                model=model,
                test_dataset=test_dataset,
                test_pids=test_pids,
                bf_ids_list=bf_ids_list,
                shapes_L_all=shapes_L_all,
                shapes_R_all=shapes_R_all,
                patch_half_size=patch_half_size,
                patch_dims=patch_dims,
            )
            
        except Exception as exc:
            print(
                f"[box_corr_kl] EXCEPTION on {pid_side}: "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )
            skipped += 1
            continue
        if row is None:
            skipped += 1
            continue
        
        rows.append(row)
    print(f"[box_corr] Processed {len(rows)} patients, skipped {skipped}.")

    if not rows:
        print("[box_corr] No rows to write; aborting.")
        return

    # Write CSV + JSON
    os.makedirs(os.path.dirname(OUTPUT_CSV_BOX), exist_ok=True)
    fieldnames = ["pid_side", "side", "n_patches"]
    for region in DEMO_REGIONS:
        fieldnames += [f"sum_{region}", f"mean_{region}", f"gt_{region}"]
    with open(OUTPUT_CSV_BOX, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[box_corr] Wrote {len(rows)} rows -> {OUTPUT_CSV_BOX}")

    with open(OUTPUT_JSON_BOX, "w") as f:
        json.dump({r["pid_side"]: r for r in rows}, f, indent=2)
    print(f"[box_corr] Wrote JSON          -> {OUTPUT_JSON_BOX}")

    # Per-region Spearman correlation (sum vs gt, mean vs gt)
    print("\n[box_corr] Per-region Spearman correlation (CAM intensity vs GT):")
    print("-" * 70)
    for region in DEMO_REGIONS:
        x_sum  = np.array([r[f"sum_{region}"]  for r in rows], dtype=float)
        x_mean = np.array([r[f"mean_{region}"] for r in rows], dtype=float)
        y_raw  = [r[f"gt_{region}"]           for r in rows]

        def _to_float(v):
            try:
                f = float(v)
            except (TypeError, ValueError):
                return None
            return None if np.isnan(f) else f

        y = [_to_float(v) for v in y_raw]

        for label, x in (("sum", x_sum), ("mean", x_mean)):
            keep = [
                (xi, yi) for xi, yi in zip(x, y)
                if yi is not None and yi != 0 and not np.isnan(xi)
            ]
            if not keep:
                print(f"  {region:>6s}  {label:>4s}  vs  gt_{region:<6s}: "
                      f" (no valid rows)")
                continue
            xk = np.array([p[0] for p in keep])
            yk = np.array([p[1] for p in keep])
            rho, p = spearmanr(xk, yk)
            print(f"  {region:>6s}  {label:>4s}  vs  gt_{region:<6s}: "
                  f"  rho={rho:+.4f}  p={p:.3g}")
    print("-" * 70)


# Entry point
def main():
    print(f"Using device: {hok.DEVICE}")
    model, test_dataset, test_pids = load_model_and_datasets()
    print(f"Test set size: {len(test_pids)}")
    # run_demo(model, test_dataset, test_pids)
    run_correlation(model, test_dataset, test_pids) # full run


if __name__ == "__main__":
    main()



