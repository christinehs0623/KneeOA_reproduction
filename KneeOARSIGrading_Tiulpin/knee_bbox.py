"""
knee_bbox.py
============
Reads _L.pts and _R.pts landmark files, computes bounding boxes around each
knee, and draws them on the corresponding DICOM image saved as PNG.

Folder layout expected (based on JOINT-KNEEOA-GRADING_SID project):

    <BASE_DIR>/
    ├── original_data/
    │   └── V00/
    │       └── <DCM_SUBFOLDER>/          ← bilateral PA fixed-flexion folder
    │           ├── 9008884.dcm
    │           ├── 9014209.dcm
    │           └── ...
    └── Points_px/
        ├── 9000099_L.pts
        ├── 9000099_R.pts
        ├── 9000099.pts                   ← whole-image pts (ignored here)
        └── ...

        pip install pydicom pillow numpy

        # process all cases at once
        python knee_bbox.py

        # or a single case
        python knee_bbox.py 9000099

        # custom padding
        python knee_bbox.py --padding 50
"""

import os
import glob
import numpy as np
import pydicom
from PIL import Image, ImageDraw, ImageFont

# 
# CONFIGURATION. edit these paths to match your machine
# 

# BASE_DIR = "/data/net/datasets/OAI_Extracted/images/xray"
# OTHER_DIR = "/usagers3/sigha/Joint-KneeOA-Grading/original_data/V00"
# Full name of the bilateral PA folder
# DCM_SUBFOLDER = "V00"

BASE_DIR = "/data/net/datasets/OAI_Extracted/images/xray/preprocess_Knee_Radiographs_Tiulpin_png"
OTHER_DIR = "/usagers3/sigha/Joint-KneeOA-Grading/original_data/V00"

DCM_DIR     = os.path.join(BASE_DIR)
PTS_DIR     = "/data/net/datasets/MOST/preprocess_Points_Knee_Radiographs/M0001_PHPP/10001/PA15"
OUTPUT_DIR  = os.path.join("./", "output_bbox")

# Extra pixels added on every side of the tight bounding box
BBOX_PADDING = 100

# Bounding-box colours (RGB)
COLOR_LEFT  = (255,  60,  60)   # red   – left knee
COLOR_RIGHT = (  0, 200, 100)   # green – right knee
LINE_WIDTH  = 6                 # pixels

# ──────────────────────────────────────────────────────────────────────────────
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
 
 
# def bbox_from_points(pts: np.ndarray, padding: int = 0):
#     """Return (x_min, y_min, x_max, y_max) with optional padding.
 
#     The vertical span is halved (÷2) and re-centred on the original
#     mid-point so the box stays over the knee without drifting up or down.
#     """
#     x_min = float(pts[:, 0].min()) - padding
#     x_max = float(pts[:, 0].max()) + padding
 
#     raw_y_min = float(pts[:, 1].min()) - padding
#     raw_y_max = float(pts[:, 1].max()) + padding
 
#     y_center    = (raw_y_min + raw_y_max) / 2
#     half_height = (raw_y_max - raw_y_min) / 3   # half of full height → ÷2
 
#     y_min = y_center - half_height
#     y_max = y_center + half_height
 
#     return x_min, y_min, x_max, y_max

def bbox_from_points(pts: np.ndarray, target_px: float):
    """Return a fixed target_px × target_px box centered on the landmarks."""
    cx = (float(pts[:, 0].min()) + float(pts[:, 0].max())) / 2
    cy = (float(pts[:, 1].min()) + float(pts[:, 1].max())) / 2

    half = target_px / 2
    return cx - half, cy - half, cx + half, cy + half
 
 
def clamp_bbox(bbox, img_w: int, img_h: int):
    """Clamp bounding box coordinates to image dimensions."""
    x_min, y_min, x_max, y_max = bbox
    return (
        max(0, x_min),
        max(0, y_min),
        min(img_w - 1, x_max),
        min(img_h - 1, y_max),
    )
 
 
def dicom_to_uint8(dcm_path: str) -> np.ndarray:
    """
    Load a DICOM file and return a uint8 numpy array (grayscale, 0–255).
    Applies VOI LUT / window-centre windowing when available.
    """
    ds = pydicom.dcmread(dcm_path)
    arr = ds.pixel_array.astype(np.float32)
 
    # --- optional: apply DICOM windowing if tags are present ---
    try:
        wc = float(ds.WindowCenter) if not isinstance(ds.WindowCenter, pydicom.multival.MultiValue) \
             else float(ds.WindowCenter[0])
        ww = float(ds.WindowWidth)  if not isinstance(ds.WindowWidth,  pydicom.multival.MultiValue) \
             else float(ds.WindowWidth[0])
        lo = wc - ww / 2
        hi = wc + ww / 2
        arr = np.clip(arr, lo, hi)
    except AttributeError:
        pass   # no windowing tags – fall back to min/max normalisation
 
    # normalise to 0–255
    arr_min, arr_max = arr.min(), arr.max()
    if arr_max > arr_min:
        arr = (arr - arr_min) / (arr_max - arr_min) * 255.0
    return arr.astype(np.uint8)
 
def preprocess_knee(img: np.ndarray) -> np.ndarray:
    """Histogram clipping + global contrast normalization."""
    p1, p99 = np.percentile(img, 1), np.percentile(img, 99)
    img = np.clip(img, p1, p99)
    img = (img - img.min()) / (img.max() - img.min()) * 255
    return img.astype(np.uint8)

def draw_bbox(draw: ImageDraw.Draw,
              bbox,
              label: str,
              color: tuple,
              line_width: int = LINE_WIDTH):
    """Draw a labelled rectangle on a PIL ImageDraw object."""
    x0, y0, x1, y1 = bbox
 
    # rectangle
    draw.rectangle([x0, y0, x1, y1], outline=color, width=line_width)
 
    # label background + text
    font_size = max(20, line_width * 4)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                                  font_size)
    except IOError:
        font = ImageFont.load_default()
 
    text_w = font_size * len(label) * 0.6
    text_h = font_size * 1.2
    tx, ty = x0, max(0, y0 - text_h - 4)
    draw.rectangle([tx, ty, tx + text_w, ty + text_h], fill=color)
    draw.text((tx + 4, ty + 2), label, fill=(255, 255, 255), font=font)
 
 
def process_case(case_id: str, verbose: bool = True) -> bool:
    dcm_path   = os.path.join(DCM_DIR, f"{case_id}.dcm")
    pts_L_path = os.path.join(PTS_DIR,  f"{case_id}_L.pts")
    pts_R_path = os.path.join(PTS_DIR,  f"{case_id}_R.pts")
    out_path   = os.path.join(OUTPUT_DIR, f"{case_id}_bbox.png")

    if not os.path.exists(dcm_path):
        if verbose:
            print(f"  [SKIP] DCM not found: {dcm_path}")
        return False

    # ── load image ─────────────────────────────────────────────────────────
    ds      = pydicom.dcmread(dcm_path)
    img_arr = dicom_to_uint8(dcm_path)
    h, w    = img_arr.shape[:2]

    # ── compute target size in pixels from DICOM pixel spacing ─────────────
    pixel_spacing = float(ds.PixelSpacing[0])   # mm per pixel
    target_px     = 140.0 / pixel_spacing        # 140 mm in pixels
    if verbose:
        print(f"  Pixel spacing: {pixel_spacing} mm → 140mm = {target_px:.1f} px")

    rgb  = np.stack([img_arr] * 3, axis=-1)
    pil  = Image.fromarray(rgb, mode="RGB")
    draw = ImageDraw.Draw(pil)

    drawn_anything = False

    # ── left knee ──────────────────────────────────────────────────────────
    if os.path.exists(pts_L_path):
        pts_L  = parse_pts(pts_L_path)
        bbox_L = clamp_bbox(bbox_from_points(pts_L, target_px), w, h)
        draw_bbox(draw, bbox_L, "LEFT", COLOR_LEFT)

        x0, y0, x1, y1 = [int(v) for v in bbox_L]
        crop_L = img_arr[y0:y1, x0:x1]
        # crop_L = preprocess_knee(crop_L)
        # os.makedirs(OUTPUT_DIR, exist_ok=True)
        # Image.fromarray(crop_L).save(os.path.join(OUTPUT_DIR, f"{case_id}_00_L.png"))
        save_knee_crop(crop_L, os.path.join(OUTPUT_DIR, f"{case_id}_00_L.png"))
        if verbose:
            print(f"  LEFT  bbox → {tuple(int(v) for v in bbox_L)}")
        drawn_anything = True
    else:
        if verbose:
            print(f"  [WARN] Left pts not found: {pts_L_path}")

    # ── right knee ─────────────────────────────────────────────────────────
    if os.path.exists(pts_R_path):
        pts_R  = parse_pts(pts_R_path)
        bbox_R = clamp_bbox(bbox_from_points(pts_R, target_px), w, h)
        draw_bbox(draw, bbox_R, "RIGHT", COLOR_RIGHT)

        x0, y0, x1, y1 = [int(v) for v in bbox_R]
        crop_R = img_arr[y0:y1, x0:x1]
        # crop_R = preprocess_knee(crop_R)
        # os.makedirs(OUTPUT_DIR, exist_ok=True)
        # Image.fromarray(crop_R).save(os.path.join(OUTPUT_DIR, f"{case_id}_00_R.png"))
        save_knee_crop(crop_R, os.path.join(OUTPUT_DIR, f"{case_id}_00_R.png"))
        
        if verbose:
            print(f"  RIGHT bbox → {tuple(int(v) for v in bbox_R)}")
        drawn_anything = True
    else:
        if verbose:
            print(f"  [WARN] Right pts not found: {pts_R_path}")

    if drawn_anything:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        pil.save(out_path)
        if verbose:
            print(f"  ✓ saved → {out_path}")

    return True
 
def save_knee_crop(crop, path):
    crop = preprocess_knee(crop)
    crop = Image.fromarray(crop)
    crop = crop.resize((310, 310), Image.BILINEAR)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    crop.save(path)

def collect_case_ids() -> list:
    """
    Collect unique case IDs by scanning Points_px for *_L.pts and *_R.pts.
    Falls back to scanning the DCM directory if Points_px is unavailable.
    """
    ids = set()
 
    # from pts files
    for f in glob.glob(os.path.join(PTS_DIR, "*_L.pts")):
        base = os.path.basename(f).replace("_L.pts", "")
        ids.add(base)
    for f in glob.glob(os.path.join(PTS_DIR, "*_R.pts")):
        base = os.path.basename(f).replace("_R.pts", "")
        ids.add(base)
 
    # fallback: from DCM files
    if not ids:
        for f in glob.glob(os.path.join(DCM_DIR, "*.dcm")):
            ids.add(os.path.splitext(os.path.basename(f))[0])
 
    return sorted(ids)
 
 
def process_all(verbose: bool = True):
    """Process every case found in Points_px (or DCM_DIR as fallback)."""
    case_ids = collect_case_ids()
    if not case_ids:
        print("No cases found. Check DCM_DIR and PTS_DIR paths above.")
        return
 
    print(f"Found {len(case_ids)} case(s).")
    ok = skipped = 0
    for cid in case_ids:
        print(f"\n── {cid} ──")
        if process_case(cid, verbose=verbose):
            ok += 1
        else:
            skipped += 1
 
    print(f"\nDone. Processed: {ok}  Skipped (no DCM): {skipped}")
    print(f"Output folder: {OUTPUT_DIR}")
 
 
# ──────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ──────────────────────────────────────────────────────────────────────────────
 
if __name__ == "__main__":
    import argparse
 
    parser = argparse.ArgumentParser(
        description="Draw knee bounding boxes from .pts files onto DICOM images."
    )
    parser.add_argument(
        "case_id", nargs="?", default=None,
        help="Process a single case ID (e.g. 9000099). "
             "Omit to process all cases found in Points_px."
    )
    parser.add_argument(
        "--padding", type=int, default=BBOX_PADDING,
        help=f"Pixel padding around bounding box (default: {BBOX_PADDING})"
    )
    parser.add_argument(
        "--quiet", action="store_true",
        help="Suppress per-case console output"
    )
    args = parser.parse_args()
 
    BBOX_PADDING = args.padding   # allow CLI override
 
    if args.case_id:
        print(f"Processing single case: {args.case_id}")
        process_case(args.case_id, verbose=not args.quiet)
    else:
        process_all(verbose=not args.quiet)
 
