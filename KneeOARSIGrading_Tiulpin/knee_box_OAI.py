"""
oai_process_skipped.py
======================
OAI equivalent of the MOST process_skipped_from_folder:

  - Skips any case whose output PNG already exists (already processed).
  - Rounds up fractional KL grades (e.g. 3.5 → 4) via math.ceil.
  - Routes KL grades 8 or 9 to an "other" subfolder instead of skipping.
  - Grades 0–4 go to numbered subfolders as before.

Expected flat layout:
    DCM_DIR/
        9000099.dcm
        9008884.dcm
        ...

    PTS_DIR/
        9000099_L.pts
        9000099_R.pts
        9008884_L.pts
        ...

    OUTPUT_DIR/
        0/  1/  2/  3/  4/  other/
"""

import os
import csv
import math
import glob
import numpy as np
import pydicom
from PIL import Image
from knee_bbox import parse_pts, clamp_bbox, dicom_to_uint8, bbox_from_points, preprocess_knee


# ── configuration ─────────────────────────────────────────────────────────────

DCM_DIR    = "/data/net/datasets/OAI_Extracted/images/xray/V00"
PTS_DIR    = "/data/net/datasets/OAI_Extracted/images/xray/V00/bonefinder_pts"
OUTPUT_DIR = "/data/net/datasets/OAI_Extracted/images/xray/preprocess_Knee_Radiographs_Tiulpin_png"
CSV_PATH   = "OAI_labels.txt"   # adjust to your actual OAI KL-grade CSV
VISIT      = "V00"              # change to V01/V02/V03/V06/V08 for other timepoints


# ── KL label helpers ──────────────────────────────────────────────────────────

def load_kl_labels(csv_path: str, visit: str = "V00") -> dict:
    """
    Parse the OAI pipe-delimited CSV (long format) and return:
        { case_id: {"L": kl_int_or_None, "R": kl_int_or_None} }

    OAI conventions:
        SIDE == 1  →  right knee  →  "R"
        SIDE == 2  →  left  knee  →  "L"
        KL grade column: {visit}XRKL  (e.g. V00XRKL)
    """
    kl_col = f"{visit}XRKL"    # e.g. V00XRKL

    def parse_grade(val: str):
        val = val.strip()
        try:
            return math.ceil(float(val))
        except (ValueError, TypeError):
            return None        # blank / "P" / etc.

    side_map = {"1": "R", "2": "L"}

    labels: dict = {}
    with open(csv_path, newline="") as fh:
        reader = csv.DictReader(fh, delimiter="|")
        for row in reader:
            case_id = row["ID"].strip()
            side    = side_map.get(row["SIDE"].strip())
            if side is None:
                continue       # unexpected SIDE value — skip

            kl = parse_grade(row.get(kl_col, ""))

            if case_id not in labels:
                labels[case_id] = {"L": None, "R": None}
            labels[case_id][side] = kl

    return labels


def grade_to_subfolder(kl: int):
    """
    Map a KL grade to an output subfolder name.
        0–4  → "0" .. "4"
        8, 9 → "other"
        anything else → None  (skip)
    """
    if kl in range(5):
        return str(kl)
    if kl in (8, 9):
        return "other"
    return None


# ── fixed save helper (no global OUTPUT_DIR dependency) ───────────────────────

def save_knee_crop(crop: np.ndarray, out_path: str, size: int = 310):
    """Preprocess, resize, and save a knee crop to out_path."""
    p1, p99 = np.percentile(crop, 1), np.percentile(crop, 99)
    crop = np.clip(crop, p1, p99)
    crop = ((crop - crop.min()) / max(crop.max() - crop.min(), 1e-6) * 255).astype(np.uint8)
    img  = Image.fromarray(crop).resize((size, size), Image.BILINEAR)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    img.save(out_path)


# ── DCM finder (handles both flat and one-level-deep subfolder layouts) ───────

def find_dcm(dcm_dir: str, case_id: str):
    """
    Return the path to {case_id}.dcm, searching:
        1. dcm_dir/{case_id}.dcm          (flat)
        2. dcm_dir/*/{case_id}.dcm        (one subfolder deep, e.g. V00/<subfolder>/)
    Returns None if not found.
    """
    flat = os.path.join(dcm_dir, f"{case_id}.dcm")
    if os.path.exists(flat):
        return flat

    matches = glob.glob(os.path.join(dcm_dir, "*", f"{case_id}.dcm"))
    return matches[0] if matches else None


# ── main processing ───────────────────────────────────────────────────────────

def process_skipped_oai(
    dcm_dir:    str  = DCM_DIR,
    pts_dir:    str  = PTS_DIR,
    output_dir: str  = OUTPUT_DIR,
    csv_path:   str  = CSV_PATH,
    visit:      str  = VISIT,
    verbose:    bool = True,
):
    """
    Walk pts_dir for *_L.pts / *_R.pts, look up KL grades from the OAI CSV,
    and save crops to:

        output_dir/
            0/  1/  2/  3/  4/  other/

    Cases whose output PNG already exists are skipped silently (or with a
    [DONE] note when verbose=True).
    """
    # create grade subfolders + "other" up front
    for grade in range(5):
        os.makedirs(os.path.join(output_dir, str(grade)), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "other"), exist_ok=True)

    kl_labels = load_kl_labels(csv_path, visit=visit)
    print(f"Loaded KL labels for {len(kl_labels)} patient(s) (visit={visit})")

    # collect unique case IDs from PTS filenames
    case_ids = set()
    for f in glob.glob(os.path.join(pts_dir, "*_L.pts")):
        case_ids.add(os.path.basename(f).replace("_L.pts", ""))
    for f in glob.glob(os.path.join(pts_dir, "*_R.pts")):
        case_ids.add(os.path.basename(f).replace("_R.pts", ""))

    if not case_ids:
        print("No .pts files found — check PTS_DIR.")
        return

    print(f"Found {len(case_ids)} unique case ID(s) in PTS_DIR.")

    converted = skipped = already_done = errors = 0

    for case_id in sorted(case_ids):
        grades = kl_labels.get(case_id)
        if grades is None:
            print(f"[SKIP] {case_id} — not found in CSV")
            skipped += 1
            continue

        pts_L = os.path.join(pts_dir, f"{case_id}_L.pts")
        pts_R = os.path.join(pts_dir, f"{case_id}_R.pts")

        if not os.path.exists(pts_L) and not os.path.exists(pts_R):
            print(f"[SKIP] {case_id} — no .pts files")
            skipped += 1
            continue

        # ── determine which sides still need processing ───────────────────
        sides_to_run = []
        for side, pts_path in [("L", pts_L), ("R", pts_R)]:
            if not os.path.exists(pts_path):
                continue

            kl = grades[side]
            subfolder = grade_to_subfolder(kl) if kl is not None else None
            if subfolder is None:
                continue   # would be skipped anyway — don't bother loading DICOM

            out_path = os.path.join(output_dir, subfolder, f"{case_id}_00_{side}.png")
            if os.path.exists(out_path):
                if verbose:
                    print(f"  [DONE] {case_id} {side} already exists → {out_path}")
                already_done += 1
            else:
                sides_to_run.append((side, pts_path))

        if not sides_to_run:
            continue   # nothing new to do — avoid loading the DICOM entirely

        # ── find and load DICOM ──────────────────────────────────────────
        dcm_path = find_dcm(dcm_dir, case_id)
        if dcm_path is None:
            print(f"[SKIP] {case_id} — DCM not found in {dcm_dir}")
            skipped += 1
            continue

        try:
            ds            = pydicom.dcmread(dcm_path)
            img_arr       = dicom_to_uint8(dcm_path)
            h, w          = img_arr.shape[:2]
            pixel_spacing = float(ds.PixelSpacing[0])
            target_px     = 140.0 / pixel_spacing

            if verbose:
                print(f"  [{case_id}] {pixel_spacing}mm → {target_px:.1f}px")

            for side, pts_path in sides_to_run:
                label = "LEFT" if side == "L" else "RIGHT"
                kl    = grades[side]

                if kl is None:
                    print(f"  [SKIP] {label} KL grade unknown (P) for {case_id}")
                    skipped += 1
                    continue

                subfolder = grade_to_subfolder(kl)
                if subfolder is None:
                    print(f"  [SKIP] {label} KL grade {kl} unrecognised for {case_id}")
                    skipped += 1
                    continue

                pts  = parse_pts(pts_path)
                bbox = clamp_bbox(bbox_from_points(pts, target_px), w, h)
                x0, y0, x1, y1 = [int(v) for v in bbox]
                crop = img_arr[y0:y1, x0:x1]

                out_path = os.path.join(output_dir, subfolder, f"{case_id}_00_{side}.png")
                save_knee_crop(crop, out_path)

                if verbose:
                    print(f"  {label} KL={kl} → {subfolder}/ → {out_path}")

            converted += 1

        except Exception as e:
            print(f"[ERROR] {case_id} ({dcm_path}) → {e}")
            errors += 1

    print()
    print("=" * 55)
    print(f"Done — {converted} case(s) processed, "
          f"{already_done} already done (skipped), "
          f"{skipped} still skipped, {errors} error(s)")
    print(f"Output folder: {output_dir}")


# ── entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    process_skipped_oai(
        dcm_dir    = DCM_DIR,
        pts_dir    = PTS_DIR,
        output_dir = OUTPUT_DIR,
        csv_path   = CSV_PATH,
        visit      = VISIT,
        verbose    = True,
    )