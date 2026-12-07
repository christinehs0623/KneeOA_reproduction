from pathlib import Path
from split_data import load_splits as load_shared_splits
"""
process_knees.py
================
Loads DICOM knee radiographs, crops each knee using bounding boxes derived
from .pts landmark files (with automatic fallback to a simple bilateral
half-split when landmarks are unavailable), and saves the result as a PNG
sorted into  <OUTPUT_DIR>/<split>/<KL-grade>/<patient_side>.png.

Folder layout expected:

    <SOURCE_IMAGE_DIR>/
    │   9000099.dcm
    │   9014209.dcm
    │   ...
    <PTS_DIR>/
    │   9000099_L.pts
    │   9000099_R.pts
    │   ...

Usage:
    python process_knees.py
    python process_knees.py --no-bbox      # force half-split fallback
    python process_knees.py --padding 40
    python process_knees.py --sanity 9000099
"""

import os
import json
import argparse
import numpy as np
import pandas as pd
import pydicom
from PIL import Image

# =============================================================================
# CONFIGURATION
# =============================================================================

JSON_PATH = str(Path(__file__).resolve().with_name("splits.json"))
LABELS_PATH      = "kxr_sq_bu00.txt"
SOURCE_IMAGE_DIR = "/data/net/datasets/OAI_Extracted/images/xray/V00"
PTS_DIR          = "/data/net/datasets/OAI_Extracted/images/xray/V00/bonefinder_pts"
OUTPUT_DIR       = "/data/net/datasets/OAI_Extracted/images/xray/V00_sorted"

# Set to False to force the simple bilateral half-split for every sample
USE_BBOX_CROP = True

# Extra pixels added on every side of the tight bounding box
BBOX_PADDING = 20

# =============================================================================
# DICOM → PIL
# =============================================================================

def convert_dcm_to_png(dcm_path: str) -> Image.Image:
    """Read a DICOM file and return a uint8 grayscale PIL image."""
    ds  = pydicom.dcmread(dcm_path)
    img = ds.pixel_array.astype(np.float32)

    # Apply DICOM window/level when available
    try:
        wc = float(ds.WindowCenter) if not isinstance(
            ds.WindowCenter, pydicom.multival.MultiValue) else float(ds.WindowCenter[0])
        ww = float(ds.WindowWidth)  if not isinstance(
            ds.WindowWidth,  pydicom.multival.MultiValue) else float(ds.WindowWidth[0])
        img = np.clip(img, wc - ww / 2, wc + ww / 2)
    except AttributeError:
        pass  # no windowing tags – fall back to min/max

    img = (img - img.min()) / (img.max() - img.min())
    img = (img * 255).astype(np.uint8)
    return Image.fromarray(img).convert("L")


# =============================================================================
# LANDMARK / BOUNDING-BOX HELPERS  (from knee_bbox.py)
# =============================================================================

def parse_pts(path: str) -> np.ndarray:
    """
    Parse a .pts landmark file and return an (N, 2) float32 array of (x, y).

    File format:
        version: 1
        n_points: 74
        {
        3093.78 1104.16
        ...
        }
    """
    points, inside = [], False
    with open(path) as fh:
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


def bbox_from_points(pts: np.ndarray, padding: int = 0):
    """
    Return (x_min, y_min, x_max, y_max) with optional padding.

    The vertical span is halved (÷3) and re-centred on the landmark
    mid-point so the box stays tightly over the knee joint.
    """
    x_min = float(pts[:, 0].min()) - 50 #padding
    x_max = float(pts[:, 0].max()) + 50 #padding

    raw_y_min = float(pts[:, 1].min()) - padding
    raw_y_max = float(pts[:, 1].max()) + padding

    y_center    = (raw_y_min + raw_y_max) / 2
    half_height = (raw_y_max - raw_y_min) / 3

    return x_min, y_center - half_height, x_max, y_center + half_height


def clamp_bbox(bbox, img_w: int, img_h: int):
    """Clamp bounding box coordinates to image dimensions."""
    x0, y0, x1, y1 = bbox
    return (
        max(0.0, x0),
        max(0.0, y0),
        min(float(img_w - 1), x1),
        min(float(img_h - 1), y1),
    )


# =============================================================================
# CROPPING STRATEGIES
# =============================================================================

def split_bilateral(pil_img: Image.Image, side: str) -> Image.Image:
    """
    Naive half-split fallback.

    In OAI PA radiographs the RIGHT knee is on the LEFT side of the image
    and the LEFT knee is on the RIGHT side (standard radiographic convention).
    Adjust if your images are oriented differently.
    """
    w, h = pil_img.size
    mid  = w // 2
    return pil_img.crop((0, 0, mid, h) if side == "R" else (mid, 0, w, h))


def crop_knee_bbox(
    pil_img:    Image.Image,
    patient_id: str,
    side:       str,
    pts_dir:    str,
    padding:    int = BBOX_PADDING,
) -> Image.Image:
    """
    Crop the knee region using the bounding box derived from .pts landmarks.
    Falls back to split_bilateral() when the landmark file is absent.
    """
    pts_path = os.path.join(pts_dir, f"{patient_id}_{side}.pts")

    if not os.path.exists(pts_path):
        print(f"    [WARN] pts not found – falling back to bilateral split: {pts_path}")
        return split_bilateral(pil_img, side)

    pts  = parse_pts(pts_path)
    w, h = pil_img.size
    x0, y0, x1, y1 = clamp_bbox(bbox_from_points(pts, padding), w, h)
    print(f"    bbox ({side}): ({int(x0)}, {int(y0)}, {int(x1)}, {int(y1)})")
    return pil_img.crop((int(x0), int(y0), int(x1), int(y1)))


# =============================================================================
# DATA LOADING
# =============================================================================

def load_splits(json_path: str):
    return load_shared_splits(json_path)


def load_labels(labels_path: str) -> dict:
    df = pd.read_csv(labels_path, sep="|")
    label_lookup = {}
    for _, row in df.iterrows():
        if pd.isna(row["V00XRKL"]):
            continue
        patient_id = str(int(row["ID"]))
        side       = "R" if row["SIDE"] == 1 else "L"
        label_lookup[(patient_id, side)] = int(row["V00XRKL"])
    return label_lookup


# =============================================================================
# MAIN PROCESSING LOOP
# =============================================================================

def process(splits: dict, label_lookup: dict, use_bbox: bool = USE_BBOX_CROP):
    for split_name, sample_list in splits.items():
        print(f"\nProcessing split: {split_name} ({len(sample_list)} samples)")

        for sample in sample_list:
            patient_id, side = sample.split("_")
            key = (patient_id, side)

            if key not in label_lookup:
                print(f"  [SKIP] Missing label: {sample}")
                continue

            kl_grade = label_lookup[key]
            dst_dir  = os.path.join(OUTPUT_DIR, split_name, str(kl_grade))
            os.makedirs(dst_dir, exist_ok=True)
            dst_path = os.path.join(dst_dir, sample + ".png")

            src_path = os.path.join(SOURCE_IMAGE_DIR, patient_id + ".dcm")
            if not os.path.exists(src_path):
                print(f"  [SKIP] Missing DICOM: {src_path}")
                continue

            try:
                img = convert_dcm_to_png(src_path)

                if use_bbox:
                    img = crop_knee_bbox(img, patient_id, side, PTS_DIR, BBOX_PADDING)
                else:
                    img = split_bilateral(img, side)

                img.save(dst_path)
                print(f"  Saved: {dst_path}")

            except Exception as exc:
                print(f"  [ERROR] {sample}: {exc}")


# =============================================================================
# SANITY-CHECK HELPER
# =============================================================================

def sanity_check(dcm_path: str, patient_id: str | None = None):
    """Save full image, both halves, and (if pts exist) both bbox crops."""
    img = convert_dcm_to_png(dcm_path)
    w, h = img.size

    img.save("sanity_full.png")
    img.crop((0, 0, w // 2, h)).save("sanity_left_half.png")
    img.crop((w // 2, 0, w, h)).save("sanity_right_half.png")
    print(f"Image size: {w}x{h}")
    print("Saved sanity_full.png, sanity_left_half.png, sanity_right_half.png")

    if patient_id is None:
        patient_id = os.path.splitext(os.path.basename(dcm_path))[0]

    for side in ("L", "R"):
        pts_path = os.path.join(PTS_DIR, f"{patient_id}_{side}.pts")
        if os.path.exists(pts_path):
            crop = crop_knee_bbox(img, patient_id, side, PTS_DIR, BBOX_PADDING)
            out  = f"sanity_bbox_{side}.png"
            crop.save(out)
            print(f"Saved {out}  (size {crop.size})")
        else:
            print(f"[WARN] pts not found for sanity check: {pts_path}")


# =============================================================================
# ENTRY POINT
# =============================================================================

def main():
    global BBOX_PADDING  # declare before any use of the name in this scope

    parser = argparse.ArgumentParser(
        description="Crop knee ROIs from bilateral DICOMs and sort by KL grade."
    )
    parser.add_argument(
        "--no-bbox", action="store_true",
        help="Disable bbox cropping; use simple bilateral half-split instead."
    )
    parser.add_argument(
        "--padding", type=int, default=BBOX_PADDING,
        help=f"Pixel padding around bounding box (default: {BBOX_PADDING})"
    )
    parser.add_argument(
        "--sanity", metavar="PATIENT_ID",
        help="Run sanity-check on a single patient (e.g. 9000099) and exit."
    )
    args = parser.parse_args()

    BBOX_PADDING = args.padding

    if args.sanity:
        dcm = os.path.join(SOURCE_IMAGE_DIR, args.sanity + ".dcm")
        sanity_check(dcm, patient_id=args.sanity)
        return

    use_bbox = USE_BBOX_CROP and not args.no_bbox

    print("Loading splits...")
    splits = load_splits(JSON_PATH)

    print("Loading labels...")
    label_lookup = load_labels(LABELS_PATH)
    print(f"  Found {len(label_lookup)} labeled knees")

    print(f"Cropping mode: {'bbox from .pts' if use_bbox else 'bilateral half-split'}")
    process(splits, label_lookup, use_bbox=use_bbox)
    print("\nDone.")


if __name__ == "__main__":
    main()