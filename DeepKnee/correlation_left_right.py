#!/usr/bin/env python
# coding: utf-8
"""
heatmap_tiulpin.py
================

Minimal inference pipeline for the Tiulpin KL-grade model
(`KneeNetEnsemble` in `ouludeepknee.inference.pipeline`).

For every test knee in the authoritative `splits.json` this script:
    1. Locates their preprocessed single-knee PNG in
       `<DATA_ROOT>/{0,1,2,3,4,other}/<patient_id>_*_<L|R>.png`.
    2. Runs `KneeNetEnsemble.predict(...)` to get:
         - the 5-class KL softmax probabilities
         - the 300x300 GradCAM heatmap (lateral on the left half,
           medial on the right half)
    3. Splits the heatmap at the image midline (col 150) and sums
       the raw pixel values in each half to get a continuous
       "attention mass" per compartment.
    4. Writes a CSV + JSON table with the KL prediction, the lateral /
       medial heatmap mass, the signed M-L, the dominant side, and
       the ground-truth KL (= the class folder the file came from).

The Tiulpin 2018 model only predicts KL (no JSN / OS sub-scores), so
`jsn_ml` and `osn_ml` in the output are set to the same `heatmap_ml`
value so the CSV schema matches the previous OARSI run.

In addition to the model's KL prediction, the CSV includes the OARSI
ground-truth sub-scores (KL, JSN medial/lateral, osteophytes at the four
margins) read from `kxr_sq_bu00.txt` (V00 baseline visit).  The
corresponding OARSI *prediction* columns (pred_jsnm, pred_jsnl,
pred_osfm, pred_ostm, pred_ostl, pred_osfl) are emitted as `-1` because
the Tiulpin model only predicts the global KL grade, not the per-feature
OARSI sub-scores -- they exist in the schema purely so the CSV is
aligned with the previous OARSI run.
"""

# --------------------------------------------------------------------------- #
# USER-EDITABLE PATHS (fill these in on the server before running)         #
# --------------------------------------------------------------------------- #
MODEL_PATH     = "ouludeepknee/snapshots_knee_grading/2026_07_13_13_03_03/fold_1_best.pth"   
MEAN_STD_PATH  = "ouludeepknee/snapshots_knee_grading/mean_std.npy"             
DATA_ROOT      = "/data/net/datasets/OAI_Extracted/images/xray/preprocess_Knee_Radiographs_Tiulpin_png"
from pathlib import Path
TEST_SPLITS_JSON = str(Path(__file__).resolve().with_name("splits.json"))

OUTPUT_DIR     = "inference"
OUTPUT_CSV     = "inference/inference_v2_results.csv"
OUTPUT_JSON    = "inference/inference_v2_results.json"

# Path to the OAI OARSI semi-quantitative readings (pipe-delimited) used to
# populate the gt_jsnm/gt_jsnl/gt_osfm/gt_ostm/gt_osfl/gt_ostl columns.
GT_OARSI_TXT   = "kxr_sq_bu00.txt"

DEVICE         = "cuda:0"   # "cuda" or "cpu"
NBITS          = 8       # 8-bit PNGs by default
BASE_WIDTH     = 32      # must match the value used to train the model
                        # (default 64 in ouludeepknee/train/train.py)


# --------------------------------------------------------------------------- #
# Imports
# --------------------------------------------------------------------------- #
import os
import sys
import json
import csv
import glob
import numpy as np
import torch

# Make sure we can import the local package when this file is run from anywhere
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from ouludeepknee.inference.pipeline import KneeNetEnsemble
from ouludeepknee.splits import load_test_ids, make_test_split, build_dataset_index


# --------------------------------------------------------------------------- #
# Sanity checks on the user-editable paths
# --------------------------------------------------------------------------- #
if not os.path.isfile(MODEL_PATH):
    raise FileNotFoundError(
        f"MODEL_PATH not found: {MODEL_PATH}\n"
        f"Set the MODEL_PATH constant at the top of inference_v2.py "
        f"to a valid .pth snapshot."
    )

if not os.path.isfile(MEAN_STD_PATH):
    raise FileNotFoundError(
        f"MEAN_STD_PATH not found: {MEAN_STD_PATH}\n"
        f"Set the MEAN_STD_PATH constant at the top of inference_v2.py "
        f"to a valid mean_std.npy file."
    )

if not os.path.isdir(DATA_ROOT):
    raise FileNotFoundError(
        f"DATA_ROOT not found: {DATA_ROOT}\n"
        f"Set the DATA_ROOT constant at the top of inference_v2.py "
        f"to the folder that contains 0/, 1/, 2/, 3/, 4/, other/."
    )

if not os.path.isfile(TEST_SPLITS_JSON):
    raise FileNotFoundError(
        f"TEST_SPLITS_JSON not found: {TEST_SPLITS_JSON}\n"
        f"Set the TEST_SPLITS_JSON constant at the top of inference_v2.py "
        f"or restore the authoritative splits.json link in the repository root."
    )

os.makedirs(OUTPUT_DIR, exist_ok=True)


# --------------------------------------------------------------------------- #
# Helper: locate the input PNG for a given pid_side
# --------------------------------------------------------------------------- #
def find_image_path(pid_side: str) -> str:
    """Return the absolute path of the Tiulpin PNG for `pid_side`.

    Filenames look like `<patient_id>_<two-digit>_<L|R>.png` and live under
    `<DATA_ROOT>/<kl_class>/` (where kl_class is 0, 1, 2, 3, 4, or 'other').

    We glob for the first file matching `<patient_id>_*_<L|R>.png` in any
    of the class sub-folders.
    """
    bare_pid = pid_side[:-2]                       # strip '_L' / '_R'
    side     = pid_side[-1]                        # 'L' or 'R'
    pattern  = os.path.join(DATA_ROOT, "*", f"{bare_pid}_*_{side}.png")
    matches  = sorted(glob.glob(pattern))
    if not matches:
        raise FileNotFoundError(
            f"No image found for {pid_side} (looked in {pattern})"
        )
    return matches[0]


# --------------------------------------------------------------------------- #
# Helper: load OARSI ground-truth labels from the pipe-delimited OAI file
# --------------------------------------------------------------------------- #
# Columns we read out of `kxr_sq_bu00.txt` (V00 = baseline visit):
#   ID          : patient id (e.g. 9000099)
#   SIDE        : 1 = right knee, 2 = left knee  (OAI convention)
#   V00XRKL     : KL grade (0-4)
#   V00XRJSM    : joint-space narrowing, medial compartment (0-3)
#   V00XRJSL    : joint-space narrowing, lateral compartment (0-3)
#   V00XROSFM   : osteophytes, medial femur (0-3)
#   V00XROSTM   : osteophytes, medial tibia (0-3)
#   V00XROSFL   : osteophytes, lateral femur (0-3)
#   V00XROSTL   : osteophytes, lateral tibia (0-3)
OARSI_COLS = [
    "V00XRKL", "V00XRJSM", "V00XRJSL",
    "V00XROSFM", "V00XROSTM", "V00XROSFL", "V00XROSTL",
]


def _to_int_or_none(s: str):
    """Convert a cell from the OARSI txt to int, or None if the cell is empty."""
    s = (s or "").strip()
    if s == "":
        return None
    try:
        return int(s)
    except ValueError:
        return None


def load_oarsi_groundtruth(path: str) -> dict:
    """Read the pipe-delimited OAI OARSI file and return a dict keyed by
    `"{ID}_{L|R}"` (matching the `pid_side` convention used in the rest of
    this script) -> dict of OARSI sub-scores.

    Schema of each value dict:
        {
            "gt_kl":    int or None,
            "gt_jsnm":  int or None,   # JSN medial
            "gt_jsnl":  int or None,   # JSN lateral
            "gt_osfm":  int or None,   # osteophytes medial femur
            "gt_ostm":  int or None,   # osteophytes medial tibia
            "gt_osfl":  int or None,   # osteophytes lateral femur
            "gt_ostl":  int or None,   # osteophytes lateral tibia
        }
    """
    if not os.path.isfile(path):
        print(f"  [warn] OARSI ground-truth file not found: {path} "
              f"-- all gt_* / pred_* OARSI columns will be None / -1")
        return {}

    gt = {}
    with open(path, "r") as f:
        header = f.readline().strip().split("|")
        col_idx = {name: i for i, name in enumerate(header)}
        for line in f:
            parts = line.rstrip("\n").split("|")
            if len(parts) < len(header):
                continue
            pid  = parts[col_idx["ID"]].strip()
            side = parts[col_idx["SIDE"]].strip()
            side_letter = "L" if side == "2" else "R" if side == "1" else None
            if side_letter is None or pid == "":
                continue
            entry = {
                "gt_kl":   _to_int_or_none(parts[col_idx["V00XRKL"]]),
                "gt_jsnm": _to_int_or_none(parts[col_idx["V00XRJSM"]]),
                "gt_jsnl": _to_int_or_none(parts[col_idx["V00XRJSL"]]),
                "gt_osfm": _to_int_or_none(parts[col_idx["V00XROSFM"]]),
                "gt_ostm": _to_int_or_none(parts[col_idx["V00XROSTM"]]),
                "gt_osfl": _to_int_or_none(parts[col_idx["V00XROSFL"]]),
                "gt_ostl": _to_int_or_none(parts[col_idx["V00XROSTL"]]),
            }
            gt[f"{pid}_{side_letter}"] = entry
    print(f"[inference_v2] Loaded OARSI ground truth for {len(gt)} knees from {path}")
    return gt


def derive_oarsi(entry: dict) -> dict:
    """From a loaded OARSI entry, compute the derived signed columns
    `gt_jsn_ml` and `gt_osn_ml` used for comparison with the heatmap.

    gt_jsn_ml = JSN_medial  - JSN_lateral
    gt_osn_ml = (OST_medial_femur + OST_medial_tibia)
              - (OST_lateral_femur + OST_lateral_tibia)
    Missing values are treated as 0 so the row can still be written.
    """
    def gv(k):
        v = entry.get(k)
        return 0 if v is None else v
    jsn_m  = gv("gt_jsnm"); jsn_l  = gv("gt_jsnl")
    osf_m  = gv("gt_osfm"); ost_m  = gv("gt_ostm")
    osf_l  = gv("gt_osfl"); ost_l  = gv("gt_ostl")
    return {
        "gt_jsn_ml": jsn_m  - jsn_l,
        "gt_osn_ml": (osf_m + ost_m) - (osf_l + ost_l),
    }


# --------------------------------------------------------------------------- #
# Helper: extract ground-truth KL from the path's parent folder name
# (used as a fallback when the OARSI file does not contain the patient)
# --------------------------------------------------------------------------- #
def gt_kl_from_path(image_path: str):
    """Return the KL class (0-4) that the file lives in, or None if it's in 'other/'."""
    parent = os.path.basename(os.path.dirname(image_path))
    if parent in {"0", "1", "2", "3", "4"}:
        return int(parent)
    return None


# --------------------------------------------------------------------------- #
# Helper: heatmap intensity per compartment (M - L)
# --------------------------------------------------------------------------- #
HOT_FRAC = 0.1   # per-patient threshold for "hot" = 10% of max heatmap


def heatmap_intensities(heatmap: np.ndarray):
    """Return (lateral_intensity, medial_intensity, heatmap_ml) from a
    Tiulpin 300x300 heatmap.

    The Tiulpin pipeline returns a heatmap already in the canonical
    orientation: lateral on the left half, medial on the right half (see
    `inverse_pair_mapping` in `ouludeepknee.inference.pipeline`).
    The split is therefore the image midline = `heatmap.shape[1] // 2`.
    """
    split_x            = heatmap.shape[1] // 2
    lateral_intensity  = float(heatmap[:, :split_x].sum())
    medial_intensity   = float(heatmap[:, split_x:].sum())
    heatmap_ml         = medial_intensity - lateral_intensity
    return lateral_intensity, medial_intensity, heatmap_ml


def heatmap_hot_counts(heatmap: np.ndarray, hot_frac: float = HOT_FRAC):
    """Return (lateral_hot_count, medial_hot_count, hot_count_ml) -- the
    raw number of hot pixels (per-pixel, not per-patch) on each side
    of the image midline. A pixel is "hot" if its value is
    `>= hot_frac * max(heatmap)`.
    """
    split_x   = heatmap.shape[1] // 2
    max_v     = float(heatmap.max()) + 1e-12
    threshold = hot_frac * max_v
    lateral_count = int((heatmap[:, :split_x] >= threshold).sum())
    medial_count  = int((heatmap[:, split_x:] >= threshold).sum())
    return lateral_count, medial_count, medial_count - lateral_count


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    # ---- Load test PIDs ---------------------------------------------------
    test_pids = load_test_ids()
    # Validate the entire cohort before model inference; never silently skip a knee.
    make_test_split(DATA_ROOT)
    test_index = build_dataset_index(DATA_ROOT)
    print(f"[inference_v2] {len(test_pids)} test knees from {TEST_SPLITS_JSON}")

    # ---- Resolve snapshots (3x same file, like tiulpin_heatmap.py) -------
    snapshot_paths = [MODEL_PATH, MODEL_PATH, MODEL_PATH]
    if not all(os.path.isfile(p) for p in snapshot_paths):
        raise FileNotFoundError(
            f"Model snapshot(s) not found: {snapshot_paths}"
        )
    print(f"[inference_v2] Using model: {MODEL_PATH}")

    # ---- Build the ensemble ---------------------------------------------
    net = KneeNetEnsemble(
        snapshots_paths=snapshot_paths,
        mean_std_path=MEAN_STD_PATH,
        device=DEVICE,
        base_width=BASE_WIDTH,
    )

    # ---- Load OARSI ground-truth labels (KL / JSN / OST sub-scores) -----
    oarsi_gt = load_oarsi_groundtruth(GT_OARSI_TXT)

    # ---- Inference loop --------------------------------------------------
    rows = []
    summary = {"medial": 0, "lateral": 0, "tie": 0, "skipped": 0}

    for pid_side in test_pids:
        side = pid_side[-1]                                   # 'L' or 'R'
        image_path = test_index[pid_side][0]

        # OARSI ground-truth lookup: file-based first, folder-based fallback
        gt_entry = oarsi_gt.get(pid_side)
        if gt_entry is not None:
            gt_kl = gt_entry.get("gt_kl")
            gt_jsnm = gt_entry.get("gt_jsnm")
            gt_jsnl = gt_entry.get("gt_jsnl")
            gt_osfm = gt_entry.get("gt_osfm")
            gt_ostm = gt_entry.get("gt_ostm")
            gt_osfl = gt_entry.get("gt_osfl")
            gt_ostl = gt_entry.get("gt_ostl")
        else:
            gt_kl   = gt_kl_from_path(image_path)
            gt_jsnm = gt_jsnl = gt_osfm = gt_ostm = gt_osfl = gt_ostl = None

        # Derived signed columns (medial - lateral) for JSN and osteophytes
        derived = derive_oarsi({
            "gt_jsnm": gt_jsnm, "gt_jsnl": gt_jsnl,
            "gt_osfm": gt_osfm, "gt_ostm": gt_ostm,
            "gt_osfl": gt_osfl, "gt_ostl": gt_ostl,
        })
        gt_jsn_ml = derived["gt_jsn_ml"]
        gt_osn_ml = derived["gt_osn_ml"]

        # Tiulpin pipeline already flips left knees so the heatmap is
        # always in canonical orientation (lateral-left, medial-right).
        flip_left = (side == "L")
        try:
            _img, heatmap, probs = net.predict(
                x=image_path, nbits=NBITS, flip_left=flip_left
            )
        except Exception as e:
            print(f"  [warn] predict() failed for {pid_side}: {e}")
            summary["skipped"] += 1
            continue

        pred_kl = int(np.argmax(probs))
        lateral_intensity, medial_intensity, heatmap_ml = \
            heatmap_intensities(heatmap)

        # Normalized intensities: per-pixel mean heatmap value in each
        # half (in [0, 1]). Useful for cross-patient comparison
        # because the raw sum scales with the half-area (45 000 pixels).
        half_area = float(heatmap.shape[0] * (heatmap.shape[1] // 2)) or 1.0
        lateral_intensity_norm = lateral_intensity / half_area
        medial_intensity_norm  = medial_intensity  / half_area
        heatmap_ml_norm        = medial_intensity_norm - lateral_intensity_norm

        # Raw pixel-level hot counts: each pixel is its own unit.
        # A pixel is "hot" if its value is >= 0.1 * max(heatmap).
        lateral_hot_count, medial_hot_count, hot_count_ml = \
            heatmap_hot_counts(heatmap)

        if medial_intensity > lateral_intensity:
            dominant = "medial"
        elif lateral_intensity > medial_intensity:
            dominant = "lateral"
        else:
            dominant = "tie"
        summary[dominant] = summary.get(dominant, 0) + 1

        # jsn_ml and osn_ml are the same value as heatmap_ml -- Tiulpin
        # produces a single heatmap, so we report it in all three
        # columns to keep the CSV schema aligned with the OARSI run.
        # The OARSI prediction columns (pred_jsnm / pred_jsnl / pred_osfm /
        # pred_ostm / pred_ostl / pred_osfl) are set to -1 because the
        # Tiulpin model does not produce sub-scores, only the global KL
        # grade (pred_kl). The OARSI ground-truth columns are read from
        # `kxr_sq_bu00.txt` (see load_oarsi_groundtruth above).
        row = {
            "pid_side":               pid_side,
            "side":                   side,
            "image_path":             image_path,
            "gt_kl":                  gt_kl,
            "pred_kl":                pred_kl,
            "prob_kl0":               float(probs[0]),
            "prob_kl1":               float(probs[1]),
            "prob_kl2":               float(probs[2]),
            "prob_kl3":               float(probs[3]),
            "prob_kl4":               float(probs[4]),
            # Raw per-half sums (proportional to half-area = 45 000 px)
            "lateral_intensity":      round(lateral_intensity, 4),
            "medial_intensity":       round(medial_intensity,  4),
            "heatmap_ml":             round(heatmap_ml,        4),
            # Raw pixel-level hot counts (each pixel is a unit)
            "lateral_hot_count":      lateral_hot_count,
            "medial_hot_count":       medial_hot_count,
            "hot_count_ml":           hot_count_ml,
            # Normalized per-pixel mean heatmap value in each half ([0, 1])
            "lateral_intensity_norm": round(lateral_intensity_norm, 6),
            "medial_intensity_norm":  round(medial_intensity_norm,  6),
            "heatmap_ml_norm":        round(heatmap_ml_norm,        6),
            # Tiulpin has no JSN / OS sub-scores, so jsn_ml and osn_ml
            # are set to the same value as heatmap_ml to keep the CSV
            # schema aligned with the OARSI run.
            "jsn_ml":                 round(heatmap_ml,        4),
            "osn_ml":                 round(heatmap_ml,        4),
            "dominant_side":          dominant,
            # ---- OARSI ground-truth sub-scores (from kxr_sq_bu00.txt) ----
            "gt_jsnm":                gt_jsnm,
            "gt_jsnl":                gt_jsnl,
            "gt_jsn_ml":              gt_jsn_ml,
            "gt_osfm":                gt_osfm,
            "gt_ostm":                gt_ostm,
            "gt_ostl":                gt_ostl,
            "gt_osfl":                gt_osfl,
            "gt_osn_ml":              gt_osn_ml,
            # ---- OARSI predictions: Tiulpin does NOT produce these -----
            # Set to -1 so the column exists in the CSV (matches the
            # previous OARSI-run schema) but it is clear the value is a
            # placeholder, not a model prediction.
            "pred_jsnm":              -1,
            "pred_jsnl":              -1,
            "pred_osfm":              -1,
            "pred_ostm":              -1,
            "pred_ostl":              -1,
            "pred_osfl":              -1,
        }
        rows.append(row)
        print(
            f"  {pid_side:>12s}  gt_kl={gt_kl}  pred_kl={pred_kl}  "
            f"L={lateral_intensity:8.2f}  M={medial_intensity:8.2f}  "
            f"ML={heatmap_ml:+8.2f}  "
            f"hot_L={lateral_hot_count:5d}  hot_M={medial_hot_count:5d}  "
            f"hot_ML={hot_count_ml:+5d}  -> {dominant}"
        )

    #  Write outputs 
    # Explicit column order so the CSV is stable even when no rows are
    # produced (e.g. the test_pids list is empty / all patients skipped).
    fieldnames = list(rows[0].keys()) if rows else [
        # Identifiers
        "pid_side", "side", "image_path",
        # Heatmap / model
        "gt_kl", "pred_kl",
        "prob_kl0", "prob_kl1", "prob_kl2", "prob_kl3", "prob_kl4",
        "lateral_intensity", "medial_intensity", "heatmap_ml",
        "lateral_hot_count", "medial_hot_count", "hot_count_ml",
        "lateral_intensity_norm", "medial_intensity_norm", "heatmap_ml_norm",
        "jsn_ml", "osn_ml", "dominant_side",
        # OARSI ground truth (from kxr_sq_bu00.txt)
        "gt_jsnm", "gt_jsnl", "gt_jsn_ml",
        "gt_osfm", "gt_ostm", "gt_ostl", "gt_osfl", "gt_osn_ml",
        # OARSI predictions (placeholders: -1 because Tiulpin doesn't predict them)
        "pred_jsnm", "pred_jsnl", "pred_osfm", "pred_ostm", "pred_ostl", "pred_osfl",
    ]

    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n[inference_v2] Wrote {len(rows)} rows -> {OUTPUT_CSV}")

    with open(OUTPUT_JSON, "w") as f:
        json.dump({r["pid_side"]: r for r in rows}, f, indent=2)
    print(f"[inference_v2] Wrote JSON          -> {OUTPUT_JSON}")

    # Summary 
    print("\n[inference_v2] Summary across test set:")
    for k in ("medial", "lateral", "tie", "skipped"):
        print(f"  {k:8s}: {summary.get(k, 0)}")


if __name__ == "__main__":
    main()
