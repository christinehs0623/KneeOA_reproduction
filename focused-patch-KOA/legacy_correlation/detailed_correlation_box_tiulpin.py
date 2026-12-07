"""
detailed_correlation_box_tiulpin.py
====================================

Per-region Spearman correlation between the Tiulpin 2018 model attention
heatmap and the OARSI sub-scores (OSFL, OSFM, OSTL, OSTM, JSN_L, JSN_M),
across a list of test patients.


This is the Tiulpin-2018 counterpart of `detailed_correlation_box.py`:

  - Instead of the OARSI+KL multi-instance model + 5-method GradCAM
    ensemble that produces 41 per-patch CAMs, we use a single Tiulpin
    2018 GradCAM (300x300 heatmap, lateral on the left, medial on the
    right) per patient.

  - The per-region box logic is unchanged: we sample 41 small boxes
    around the 41 bonefinder landmarks (in Tiulpin pixel space) to
    build a 41-patch "ensemble" of soft CAMs, then feed it through the
    same `build_summed_cam_canvas` -> `attention_cam_upper_vs_lower_canvas`
    -> `compute_region_intensities` -> `spearmanr` pipeline as the box
    file.

  - The landmark coordinates are the same 74-point bonefinder shapes
    (defined for the raw DICOM), mapped into the 310x310 Tiulpin PNG
    space via the inverse of the DICOM -> Tiulpin preprocess chain
    (the same one used in `oai_process_skipped.py`).

Output
--
    ./csv/our_tiulpin_box_intensities.csv
    ./csv/our_tiulpin_box_intensities.json
    + per-region Spearman summary printed to stdout.

Usage
-
    # Process every (case_id, side) that has a Tiulpin PNG
    python detailed_correlation_box_tiulpin.py

    # Restrict to a list of patients (e.g. the OAI test split)
    python detailed_correlation_box_tiulpin.py --pids-file test_pid.json

    # Or just a few hand-picked patients
    python detailed_correlation_box_tiulpin.py --pids 9000099 9008884 9014209

    # Use a specific KL grade subfolder only
    python detailed_correlation_box_tiulpin.py --kl-subfolders 2 3 4

NOTE: This file must be run on the server where the OAI DICOMs, the
bonefinder .pts files, the Tiulpin PNGs, and the ouludeepknee package
are available.  See the configuration block below for paths.
"""

import os
import sys
import json
import glob
import csv
import argparse
import traceback
import warnings

import numpy as np
from scipy.stats import spearmanr
import pydicom
from PIL import Image

# Reuse the box file's per-region / aggregation / Spearman block
# (this is the whole point of the file -- no per-region math is
# re-implemented here, only the heatmap source changes).
from detailed_correlation_box import (
    DEMO_REGIONS,                       # ["OSFL", "OSFM", "OSTL", "OSTM", "JSN_L", "JSN_M"]
    get_region_index_sets,              # {region_name: set(local_point_indices)} for a side
    compute_region_intensities,         # per-patch upper/lower -> per-region sum/mean
    attention_cam_upper_vs_lower_canvas,  # splits canvas into upper/lower per patch
    build_summed_cam_canvas,            # stamps the 41 per-patch CAMs onto a canvas
    lookup_oarsi_ground_truth,          # OSFL/OSFM/OSTL/OSTM/JSN_L/JSN_M from kxr_sq_bu00.txt
)


# --- ouludeepknee / DeepKnee path resolution ---
# The ouludeepknee package lives in a different repo (DeepKnee) on the server.
# Search a list of candidate locations and inject the first match into sys.path.
OULUDEEPKNEE_CANDIDATES = [
    os.environ.get('OULUDEEPKNEE_DIR', ''),
    '/home/usagers/sigha/DeepKnee',
    os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'DeepKnee'),
    os.path.join(os.path.dirname(os.path.abspath(__file__)), 'DeepKnee'),
]
OULUDEEPKNEE_DIR = None
for _cand in OULUDEEPKNEE_CANDIDATES:
    if not _cand:
        continue
    _cand_abs = os.path.abspath(_cand)
    if os.path.isdir(os.path.join(_cand_abs, 'ouludeepknee')):
        OULUDEEPKNEE_DIR = _cand_abs
        break
if OULUDEEPKNEE_DIR is None:
    raise FileNotFoundError(
        'ouludeepknee package not found. Tried:\n  ' +
        '\n  '.join(c for c in OULUDEEPKNEE_CANDIDATES if c) +
        '\n\nSet the OULUDEEPKNEE_DIR environment variable to the directory '
        'that contains the ouludeepknee/ package (e.g. /home/usagers/sigha/DeepKnee).'
    )
if OULUDEEPKNEE_DIR not in sys.path:
    sys.path.insert(0, OULUDEEPKNEE_DIR)
print(f'[tiulpin_box] Using ouludeepknee from: {OULUDEEPKNEE_DIR}')
# -


# Configuration -- EDIT THESE PATHS TO MATCH YOUR SERVER                         #
# ------------------------------------------------------------- #

# Raw OAI DICOMs (needed to read pixel_spacing -> target_px -> bbox)
DCM_DIR = "/data/net/datasets/OAI_Extracted/images/xray/V00"

# Bonefinder landmark files (74 points per side, raw DICOM pixel space)
PTS_DIR = "/usagers3/sigha/focused-patch-KOA/Points_px"

# Preprocessed Tiulpin 2018 PNGs (310x310, organised by KL subfolder)
# e.g. .../preprocess_Knee_Radiographs_Tiulpin_png/{0,1,2,3,4,other}/<case_id>_00_<L|R>.png
TIULPIN_PNG_DIR = "/data/net/datasets/OAI_Extracted/images/xray/preprocess_Knee_Radiographs_Tiulpin_png"

# Path to the OAI OARSI semi-quantitative readings (pipe-delimited) used to
# populate the gt_<R> columns.
GT_OARSI_TXT = "kxr_sq_bu00.txt"

# Tiulpin model weights.  These paths are relative to the DeepKnee repo
# (where the ouludeepknee package lives), so we re-anchor them on
# OULUDEEPKNEE_DIR (resolved above) so the script works regardless of
# the CWD it is run from.
MODEL_PATH    = os.path.join(OULUDEEPKNEE_DIR, "ouludeepknee", "snapshots_knee_grading", "2026_07_13_13_03_03", "fold_1_best.pth")
MEAN_STD_PATH = os.path.join(OULUDEEPKNEE_DIR, "ouludeepknee", "snapshots_knee_grading", "mean_std.npy")
N_SNAPSHOTS   = 3   # 1 = single model, 3 = mimic the original 3-fold ensemble

# NBITS for the Tiulpin preprocessed PNG loader (8-bit PNGs in this repo)
NBITS = 8

# Outputs
OUTPUT_CSV  = "./csv/our_tiulpin_box_intensities.csv"
OUTPUT_JSON = "./csv/our_tiulpin_box_intensities.json"

# Final Tiulpin image edge length (must match the resize in knee_bbox.save_knee_crop)
TIULPIN_SIZE = 310

# 41 bonefinder patch point indices (same as detailed_correlation_box.py)
PATCH_POINT_INDICES = np.concatenate([np.arange(9, 27), np.arange(44, 67)])


TIULPIN_PATCH_BOX = 12




def parse_pts(path: str) -> np.ndarray:
    """
    Parse a bonefinder .pts file.  Returns (N, 2) float32 in raw DICOM
    pixel space.
    """
    points = []
    inside = False
    with open(path, "r") as fh:
        for line in fh:
            line = line.strip()
            if line == "{":
                inside = True
                continue
            if line == "}":
                break
            if inside and line:
                x, y = map(float, line.split())
                points.append((x, y))
    if not points:
        raise ValueError(f"No points found in {path}")
    return np.array(points, dtype=np.float32)


def bbox_from_points(pts, target_px):
    """Return a fixed target_px x target_px box centered on the landmarks."""
    cx = (float(pts[:, 0].min()) + float(pts[:, 0].max())) / 2
    cy = (float(pts[:, 1].min()) + float(pts[:, 1].max())) / 2
    half = target_px / 2
    return cx - half, cy - half, cx + half, cy + half


def clamp_bbox(bbox, img_w, img_h):
    x_min, y_min, x_max, y_max = bbox
    return (
        max(0, x_min),
        max(0, y_min),
        min(img_w - 1, x_max),
        min(img_h - 1, y_max),
    )


def find_dcm(dcm_dir, case_id):
    """Look for {case_id}.dcm, either flat or one subfolder deep."""
    flat = os.path.join(dcm_dir, f"{case_id}.dcm")
    if os.path.exists(flat):
        return flat
    matches = glob.glob(os.path.join(dcm_dir, "*", f"{case_id}.dcm"))
    return matches[0] if matches else None


def pts_raw_to_tiulpin(pts_raw, bbox, tiulpin_size=TIULPIN_SIZE):
    """
    Inverse of the DICOM -> 310x310 Tiulpin preprocess:
        pts_tiulpin = ((pts_raw - bbox_origin) / bbox_size) * tiulpin_size
    """
    x0, y0, x1, y1 = bbox
    w = max(x1 - x0, 1e-6)
    h = max(y1 - y0, 1e-6)
    out = np.empty_like(pts_raw, dtype=np.float32)
    out[:, 0] = (pts_raw[:, 0] - x0) / w * tiulpin_size
    out[:, 1] = (pts_raw[:, 1] - y0) / h * tiulpin_size
    return out


def discover_tiulpin_cases(tiulpin_png_dir, pts_dir, kl_subfolders=None):
    """
    Return a list of (case_id, side, png_path, pts_path) tuples that have
    BOTH a Tiulpin PNG and a matching .pts file.  If `kl_subfolders` is
    given (list of str), restrict to those subfolders.
    """
    subdirs = kl_subfolders if kl_subfolders else [
        d for d in os.listdir(tiulpin_png_dir)
        if os.path.isdir(os.path.join(tiulpin_png_dir, d))
    ]
    candidates = []
    for sub in subdirs:
        sub_path = os.path.join(tiulpin_png_dir, sub)
        if not os.path.isdir(sub_path):
            continue
        for png in glob.glob(os.path.join(sub_path, "*_00_*.png")):
            base = os.path.basename(png)
            if "_00_" not in base:
                continue
            case_id, _, side_suffix = base.rpartition("_00_")
            side = side_suffix.split(".")[0].upper()
            if side not in ("L", "R"):
                continue
            pts_path = os.path.join(pts_dir, f"{case_id}_{side}.pts")
            if os.path.exists(pts_path):
                candidates.append((case_id, side, png, pts_path))
    # Deduplicate (a case can in principle appear under multiple subfolders)
    seen = set()
    out = []
    for c in candidates:
        key = (c[0], c[1])
        if key in seen:
            continue
        seen.add(key)
        out.append(c)
    return out


def tiulpin_heatmap_to_per_patch_cams(
    tiulpin_hm: np.ndarray,
    pts_tiulpin: np.ndarray,
    patch_indices,
    box_size: int = TIULPIN_PATCH_BOX,
) -> np.ndarray:
    """
    Build a (N_patches, box_size, box_size) "ensemble" of per-patch CAMs
    by sampling a small box around each patch center in the Tiulpin
    heatmap.

    Parameters
    ----------
    tiulpin_hm : (H, W) float array, in [0, 1] (the model's GradCAM
        already normalised to [0, 1]).
    pts_tiulpin : (74, 2) float array of bonefinder landmark
        coordinates in Tiulpin pixel space (310x310).
    patch_indices : iterable of 41 ints -- which 74-point indices to
        use as patch centers (the standard 9..26 and 44..66).
    box_size : int, edge length of the per-patch box.  Default 12.

    Returns
    -------
    per_patch_cams : (N_patches, box_size, box_size) float array.
        Each entry is the cropped-and-resized box from the Tiulpin
        heatmap centered on the corresponding landmark.

    Notes
    -----
    The Tiulpin heatmap is 300x300 but the landmark coordinates are
    in the 310x310 PNG space.  We therefore resize the heatmap to
    310x310 (BILINEAR) before sampling, so a landmark at, say,
    (155, 100) in the 310x310 PNG lands on the same anatomical
    position in the heatmap.  This matches the inverse transform
    used to put the patches on the PNG.
    """
    H_hm, W_hm = tiulpin_hm.shape
    # Match the 310x310 Tiulpin PNG coordinate space.
    if (H_hm, W_hm) != (TIULPIN_SIZE, TIULPIN_SIZE):
        import cv2
        tiulpin_hm = cv2.resize(tiulpin_hm, (TIULPIN_SIZE, TIULPIN_SIZE),
                                interpolation=cv2.INTER_LINEAR)

    import cv2
    half = box_size // 2
    per_patch = np.zeros((len(patch_indices), box_size, box_size), dtype=np.float32)

    for i, point_idx in enumerate(patch_indices):
        cx, cy = float(pts_tiulpin[point_idx, 0]), float(pts_tiulpin[point_idx, 1])
        # Centered box in Tiulpin pixel space, with bounds clipping.
        x0 = int(round(cx)) - half
        y0 = int(round(cy)) - half
        x1 = x0 + box_size
        y1 = y0 + box_size
        # Source box in the heatmap, clipped to image bounds
        sx0 = max(0, x0); sy0 = max(0, y0)
        sx1 = min(TIULPIN_SIZE, x1); sy1 = min(TIULPIN_SIZE, y1)
        if sx1 <= sx0 or sy1 <= sy0:
            continue
        crop = tiulpin_hm[sy0:sy1, sx0:sx1]

        canvas = np.zeros((box_size, box_size), dtype=np.float32)
        ox = sx0 - x0
        oy = sy0 - y0
        canvas[oy:oy + (sy1 - sy0), ox:ox + (sx1 - sx0)] = crop
        per_patch[i] = canvas
    return per_patch


def load_tiulpin_model(model_path=MODEL_PATH,
                       mean_std_path=MEAN_STD_PATH,
                       n_snapshots=N_SNAPSHOTS,
                       device: str = "cuda"):
    """
    Load the Tiulpin 2018 KneeNetEnsemble.  Imports ouludeepknee lazily
    so the file can be imported on a machine that doesn't have it.
    """
    from ouludeepknee.inference.pipeline import KneeNetEnsemble
    snapshots = [model_path] * n_snapshots
    net = KneeNetEnsemble(snapshots, mean_std_path=mean_std_path, device=device)
    net.eval()
    return net


def run_tiulpin_on_png(net, png_path: str, nbits: int = NBITS, side: str = "L"):
    """
    Run the Tiulpin model on one preprocessed PNG.  Returns
    (img, heatmap, probs) where `heatmap` is the 300x300 GradCAM.
    `side` is used to set `flip_left` (True for left knees) so the
    heatmap is in a consistent orientation (lateral on the left).
    """
    # The Tiulpin model wants a single-knee 300x300 (or 310x310 after
    # our preprocessing) PNG.  We load it with PIL and pass the numpy
    # array directly to predict().
    pil = np.asarray(Image.open(png_path).convert("L"))
    flip_left = (side.upper() == "L")
    _img, heatmap, probs = net.predict(x=pil, nbits=nbits, flip_left=flip_left)
    return _img, heatmap, probs



# Per-patient processor (mirror of _process_one_patient_for_box_corr)            #


def _process_one_patient_tiulpin(
    case_id: str,
    side: str,
    png_path: str,
    pts_path: str,
    net,
) -> dict or None:
    """
    Build one row of the per-region CSV for a Tiulpin patient.
    Returns the row dict, or None on failure.
    """
    side = side.upper()
    pid_side = f"{case_id}_{side}"

    #  1) Load .pts in raw DICOM pixel space 
    pts_raw = parse_pts(pts_path)
    if pts_raw.shape[0] < 74:
        warnings.warn(f"{pid_side}: .pts has {pts_raw.shape[0]} points, expected 74")
        return None

    #  2) Recompute the same crop bbox that the preprocess used 
    dcm_path = find_dcm(DCM_DIR, case_id)
    if dcm_path is None:
        warnings.warn(f"{pid_side}: DICOM not found in {DCM_DIR}")
        return None
    ds = pydicom.dcmread(dcm_path)
    pixel_spacing = float(ds.PixelSpacing[0])
    target_px = 140.0 / pixel_spacing
    # We don't need the full DICOM array, only the dims to clamp the bbox.
    # Use the Rows / Columns tags instead of loading the pixel data.
    h_dcm = int(ds.Rows); w_dcm = int(ds.Columns)
    bbox = bbox_from_points(pts_raw, target_px)
    bbox = clamp_bbox(bbox, w_dcm, h_dcm)

    #  3) Map 74 landmarks into Tiulpin pixel space 
    pts_tiulpin = pts_raw_to_tiulpin(pts_raw, bbox, tiulpin_size=TIULPIN_SIZE)

    #  4) Run the Tiulpin model to get the full-image heatmap 
    try:
        _img, heatmap, probs = run_tiulpin_on_png(net, png_path, NBITS, side)
    except Exception as e:
        warnings.warn(f"{pid_side}: Tiulpin predict failed: {e}")
        return None
    pred_kl = int(np.argmax(probs)) if probs is not None else None

    #  5) Convert the single heatmap into 41 per-patch "CAMs" 
    per_patch_cams = tiulpin_heatmap_to_per_patch_cams(
        heatmap, pts_tiulpin, PATCH_POINT_INDICES,
        box_size=TIULPIN_PATCH_BOX,
    )

    #  6) Re-use the box file's canvas + upper/lower split 
    # We stamp the 41 per-patch CAMs onto a 310x310 canvas (the same
    # space as the Tiulpin PNG), then call attention_cam_upper_vs_lower
    # _canvas exactly like the box file does.
    import cv2
    patch_half_size, _patch_dims = 1.87, (4, 4)  # the value calculate_patch_sizes returns for 310x310
    # No MIL attention available -- use uniform weights.
    att_norm = np.ones(len(PATCH_POINT_INDICES), dtype=np.float32)
    canvas = build_summed_cam_canvas(
        image_shape=(TIULPIN_SIZE, TIULPIN_SIZE),
        shapes_target=pts_tiulpin,
        patch_point_indices=PATCH_POINT_INDICES,
        ensemble_cam=per_patch_cams,
        att_scores=att_norm,
        patch_half_size=patch_half_size,
        patch_dims=(TIULPIN_PATCH_BOX, TIULPIN_PATCH_BOX),
        flip=False,  # already flipped inside Tiulpin if needed
    )

    (_side_used,
     _upper_intensity, _lower_intensity,
     per_patch_upper, per_patch_lower,
     per_patch_point_idx, _per_patch_landmark_xy,
     _per_patch_side_dominant,
     _dominant, _split_y) = attention_cam_upper_vs_lower_canvas(
        pid_side=pid_side,
        target_shapes=pts_tiulpin,
        patch_point_indices=PATCH_POINT_INDICES,
        canvas=canvas,
        patch_half_size=patch_half_size,
    )

    #  7) Aggregate into the 6 OARSI regions 
    region_sets = get_region_index_sets(side=side, n_pts=len(pts_tiulpin))

    region_results = compute_region_intensities(
        per_patch_point_idx=per_patch_point_idx,
        per_patch_upper=per_patch_upper,
        per_patch_lower=per_patch_lower,
        region_index_sets=region_sets,
    )

    #  8) OARSI ground truth from kxr_sq_bu00.txt 
    gt = lookup_oarsi_ground_truth(pid=case_id, side=side, txt_path=GT_OARSI_TXT)

    #  9) Build the row 
    row = {
        "pid_side":  pid_side,
        "side":      side,
        "n_patches": int(len(PATCH_POINT_INDICES)),
        "pred_kl":   pred_kl,
    }
    for region in DEMO_REGIONS:
        d = region_results[region]
        row[f"sum_{region}"]  = round(float(d["sum"]),  6)
        row[f"mean_{region}"] = round(float(d["mean"]), 6)
        row[f"gt_{region}"]   = gt.get(region)
    return row



# Full-dataset Spearman runner 


def run_correlation(net, patients: list):
    """
    patients: list of (case_id, side, png_path, pts_path) -- typically the
    output of discover_tiulpin_cases().  Skips any case that errors.
    Writes OUTPUT_CSV / OUTPUT_JSON and prints the per-region Spearman
    summary.
    """
    rows = []
    skipped = 0
    for i, (case_id, side, png_path, pts_path) in enumerate(patients, 1):
        try:
            row = _process_one_patient_tiulpin(
                case_id=case_id, side=side,
                png_path=png_path, pts_path=pts_path,
                net=net,
            )
        except Exception as e:
            warnings.warn(f"[{case_id}_{side}] {e}")
            traceback.print_exc()
            row = None
        if row is None:
            skipped += 1
            continue
        rows.append(row)
        if i % 50 == 0:
            print(f"  [tiulpin_box] processed {i}/{len(patients)} ...")

    print(f"\n[tiulpin_box] Processed {len(rows)} patient(s), skipped {skipped}.")
    if not rows:
        print("[tiulpin_box] No rows to write; aborting.")
        return

    #  Write CSV + JSON 
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    fieldnames = ["pid_side", "side", "n_patches", "pred_kl"]
    for region in DEMO_REGIONS:
        fieldnames += [f"sum_{region}", f"mean_{region}", f"gt_{region}"]
    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[tiulpin_box] Wrote {len(rows)} rows -> {OUTPUT_CSV}")

    with open(OUTPUT_JSON, "w") as f:
        json.dump({r["pid_side"]: r for r in rows}, f, indent=2)
    print(f"[tiulpin_box] Wrote JSON          -> {OUTPUT_JSON}")

    #  Per-region Spearman correlation (sum vs gt, mean vs gt) --
    print("\n[tiulpin_box] Per-region Spearman correlation (intensity vs GT):")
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
                      f"n=0  (no valid rows)")
                continue
            xk = np.array([p[0] for p in keep])
            yk = np.array([p[1] for p in keep])
            rho, p = spearmanr(xk, yk)
            print(f"  {region:>6s}  {label:>4s}  vs  gt_{region:<6s}: "
                  f"n={len(keep):4d}  rho={rho:+.4f}  p={p:.3g}")
    print("-" * 70)


# Patient-list helpers                                                          #

def load_pids_from_json(path: str):
    """Read a JSON file of ['9060099_L', ...] and return the set of strings."""
    with open(path, "r") as f:
        data = json.load(f)
    return [str(x) for x in data]


def filter_candidates_by_pids(candidates, pids):
    """Keep only (case_id, side) whose pid_side appears in `pids`."""
    wanted = set(pids)
    return [c for c in candidates if f"{c[0]}_{c[1]}" in wanted]


# Entry point                                                                   #

def main():
    p = argparse.ArgumentParser(
        description=("Tiulpin 2018 per-region (OSFL/OSFM/OSTL/OSTM/JSN_L/JSN_M) "
                     "Spearman correlation against OARSI ground truth.")
    )
    p.add_argument("--pids-file", default=None,
                   help="JSON file with a list of 'pid_side' strings (e.g. test_pid.json).")
    p.add_argument("--pids", nargs="+", default=None,
                   help="Inline list of pid_side strings (e.g. --pids 9000099_L 9008884_R).")
    p.add_argument("--kl-subfolders", nargs="+", default=None,
                   help="Restrict to these KL subfolders (e.g. 0 1 2 3 4 other).")
    p.add_argument("--device", default="cuda", help="cuda or cpu (default cuda).")
    args = p.parse_args()

    print(f"[tiulpin_box] TIULPIN_PNG_DIR = {TIULPIN_PNG_DIR}")
    print(f"[tiulpin_box] PTS_DIR         = {PTS_DIR}")
    print(f"[tiulpin_box] DCM_DIR         = {DCM_DIR}")
    print(f"[tiulpin_box] GT_OARSI_TXT    = {GT_OARSI_TXT}")
    print(f"[tiulpin_box] MODEL_PATH      = {MODEL_PATH}")
    print(f"[tiulpin_box] OUTPUT_CSV      = {OUTPUT_CSV}")
    print()

    # 1) Discover all (case_id, side) with both a Tiulpin PNG and a .pts
    candidates = discover_tiulpin_cases(
        TIULPIN_PNG_DIR, PTS_DIR, kl_subfolders=args.kl_subfolders,
    )
    if not candidates:
        print("[error] No (case_id, side) found with both a Tiulpin PNG and a .pts.")
        sys.exit(1)
    print(f"[tiulpin_box] {len(candidates)} candidate case(s) found.")

    # 2) Optionally restrict to a pid list
    if args.pids_file:
        wanted = load_pids_from_json(args.pids_file)
        candidates = filter_candidates_by_pids(candidates, wanted)
        print(f"[tiulpin_box] Restricted to {len(candidates)} case(s) from {args.pids_file}.")
    elif args.pids:
        candidates = filter_candidates_by_pids(candidates, args.pids)
        print(f"[tiulpin_box] Restricted to {len(candidates)} case(s) from --pids.")

    if not candidates:
        print("[error] No candidates left after filtering. Aborting.")
        sys.exit(1)

    # 3) Load Tiulpin model
    print(f"[tiulpin_box] Loading Tiulpin model: {MODEL_PATH}")
    net = load_tiulpin_model(device=args.device)

    # 4) Run
    run_correlation(net, candidates)


if __name__ == "__main__":
    main()
