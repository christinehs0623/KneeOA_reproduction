"""
tiulpin_overlay_demo.py
=======================

Standalone demo: take a Tiulpin 2018 preprocessed PNG (310x310) and
overlay the 41 bonefinder patch rectangles + 74 numbered landmarks on
top of it, after reversing the DICOM -> Tiulpin preprocess transform
defined in knee_bbox.py / oai_process_skipped.py.

Why this file exists
--------------------
- detailed_correlation_box.py draws the 41 patch boxes on a raw DICOM
  (DICOM pixel space, where the bonefinder .pts landmark coordinates
  live natively).
- The Tiulpin 2018 model takes preprocessed 310x310 PNGs (after a
  crop + resize pipeline that uses the .pts to find the knee, but
  then discards the original coordinates).
- To draw the same 41 boxes on a Tiulpin PNG, we need to map the raw
  .pts coordinates -> the 310x310 Tiulpin-pixel space. This file does
  exactly that and saves a debug overlay so you can visually verify
  the alignment.

Preprocess chain being reversed (from oai_process_skipped.py)
-------------------------------------------------------------
  1. Load DICOM + .pts for (case_id, side).
  2. Compute target_px = 140.0 / pixel_spacing.
  3. bbox = bbox_from_points(pts, target_px)            # (x0, y0, x1, y1)
  4. bbox = clamp_bbox(bbox, w, h)
  5. crop = img_arr[y0:y1, x0:x1]
  6. crop = preprocess_knee(crop)                        # percentile + normalize
  7. crop = Image.fromarray(crop).resize((310, 310), BILINEAR)

Inverse transform (raw .pts -> Tiulpin pixel coords)
---------------------------------------------------
For a raw landmark (px, py) in DICOM pixel space:
    pts_tiulpin_x = (px - x0) / (x1 - x0) * 310
    pts_tiulpin_y = (py - y0) / (y1 - y0) * 310

Usage (on the server)
---------------------
    # random case
    python tiulpin_overlay_demo.py

    # specific case
    python tiulpin_overlay_demo.py --case-id 9000099 --side L

    # reproducible random
    python tiulpin_overlay_demo.py --seed 42

Output
------
    ./demo_tiulpin_overlay/<case_id>_<side>_overlay.jpg

NOTE: This file MUST be run on the server where the OAI DICOMs, the
bonefinder .pts files, and the Tiulpin PNGs are mounted. The paths
below are the server paths; edit them if yours differ.
"""

import os
import sys
import glob
import random
import argparse
import traceback

import numpy as np
import pydicom
from PIL import Image, ImageDraw, ImageFont


# ----------------------------------------------------------------------------- #
# Configuration -- EDIT THESE PATHS TO MATCH YOUR SERVER                         #
# ----------------------------------------------------------------------------- #

# Raw OAI DICOMs (needed because pixel_spacing drives the bbox size)
DCM_DIR = "/data/net/datasets/OAI_Extracted/images/xray/V00"

# Bonefinder landmark files (74 points per side, raw DICOM pixel space)
PTS_DIR = "/usagers3/sigha/focused-patch-KOA/Points_px"

# Preprocessed Tiulpin 2018 PNGs (310x310)
TIULPIN_PNG_DIR = "/data/net/datasets/OAI_Extracted/images/xray/preprocess_Knee_Radiographs_Tiulpin_png"

# Where to write the debug overlay
OUTPUT_DIR = "./demo_tiulpin_overlay"

# Final Tiulpin image edge length (must match the resize in knee_bbox.save_knee_crop)
TIULPIN_SIZE = 310

# 41 bonefinder patch point indices, copied verbatim from
# detailed_correlation_box.py / heatmap_OARSI_KL.py
PATCH_POINT_INDICES = np.concatenate([np.arange(9, 27), np.arange(44, 67)])

# Colours for the overlay (RGB)
COLOR_PATCH_LEFT  = (255,  60,  60)   # red   - left knee
COLOR_PATCH_RIGHT = (  0, 200, 100)   # green - right knee
COLOR_LANDMARK    = (255, 220,   0)   # yellow - 74 landmark dots
COLOR_TEXT        = (255, 255, 255)   # white text on coloured background
LINE_WIDTH        = 2                 # patch rectangle line width
LANDMARK_DOT_R    = 3                 # landmark dot radius


# ----------------------------------------------------------------------------- #
# Helpers inlined from knee_bbox.py (so this file is self-contained)             #
# ----------------------------------------------------------------------------- #

def parse_pts(path: str) -> np.ndarray:
    """
    Parse a bonefinder .pts file and return an (N, 2) float32 array of (x, y)
    in raw DICOM pixel space.  File format:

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


def bbox_from_points(pts: np.ndarray, target_px: float):
    """Return a fixed target_px x target_px box centered on the landmarks."""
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
    """Load a DICOM, apply VOI windowing if tags exist, return uint8 grayscale."""
    ds = pydicom.dcmread(dcm_path)
    arr = ds.pixel_array.astype(np.float32)
    try:
        wc = float(ds.WindowCenter) if not isinstance(
            ds.WindowCenter, pydicom.multival.MultiValue
        ) else float(ds.WindowCenter[0])
        ww = float(ds.WindowWidth) if not isinstance(
            ds.WindowWidth, pydicom.multival.MultiValue
        ) else float(ds.WindowWidth[0])
        lo, hi = wc - ww / 2, wc + ww / 2
        arr = np.clip(arr, lo, hi)
    except AttributeError:
        pass
    arr_min, arr_max = arr.min(), arr.max()
    if arr_max > arr_min:
        arr = (arr - arr_min) / (arr_max - arr_min) * 255.0
    return arr.astype(np.uint8)


def preprocess_knee(img: np.ndarray) -> np.ndarray:
    """Histogram clipping + global contrast normalization (matches knee_bbox)."""
    p1, p99 = np.percentile(img, 1), np.percentile(img, 99)
    img = np.clip(img, p1, p99)
    img = (img - img.min()) / max(img.max() - img.min(), 1e-6) * 255
    return img.astype(np.uint8)


# ----------------------------------------------------------------------------- #
# Helpers inlined from heatmap_OARSI_KL.py (so the 41 patch boxes                #
# are drawn at exactly the same size as in detailed_correlation_box.py)         #
# ----------------------------------------------------------------------------- #

def patchFromPoint(point, size):
    """Top-left / bot-right of a square patch centered on `point` with half-edge `size`."""
    topLeft  = (int(point[0] - size), int(point[1] - size))
    botRight = (int(point[0] + size), int(point[1] + size))
    return topLeft, botRight


def calculate_patch_sizes(image_shape, ref_patch_dim=100, ref_img_area=(3560 * 4320)):
    """
    Mirror of heatmap_OARSI_KL.calculate_patch_sizes.  For a 310x310 Tiulpin
    image this gives:
        patch_half_size ~ 1.87
        patch_dims     ~ (4, 4)
    which is tiny on the 310x310 PNG but matches the relative size used
    on the DICOM in detailed_correlation_box.py.
    """
    img_area = image_shape[0] * image_shape[1]
    size_factor = (ref_patch_dim / np.sqrt(ref_img_area)) * np.sqrt(img_area) / 2.0
    patch_dim = round(size_factor * 2)
    return size_factor, (patch_dim, patch_dim)


# ----------------------------------------------------------------------------- #
# The key new helper: inverse transform from raw .pts -> Tiulpin pixel coords   #
# ----------------------------------------------------------------------------- #

def pts_raw_to_tiulpin(pts_raw: np.ndarray, bbox, tiulpin_size: int = TIULPIN_SIZE) -> np.ndarray:
    """
    Map raw DICOM-pixel-space landmarks into the 310x310 Tiulpin PNG space.

    Parameters
    ----------
    pts_raw : (N, 2) float32
        Landmarks as read by parse_pts() (raw DICOM pixel space).
    bbox : (x0, y0, x1, y1) tuple of floats
        The clamped crop bbox used to extract the knee from the DICOM.
        Same convention as knee_bbox.bbox_from_points + clamp_bbox.

    Returns
    -------
    pts_tiulpin : (N, 2) float32
        Landmarks in Tiulpin PNG pixel space, with values that may be
        outside [0, tiulpin_size] (e.g. if a landmark was just outside
        the crop).  Caller is responsible for clipping / hiding off-image
        boxes if desired.
    """
    x0, y0, x1, y1 = bbox
    w = max(x1 - x0, 1e-6)
    h = max(y1 - y0, 1e-6)
    out = np.empty_like(pts_raw, dtype=np.float32)
    out[:, 0] = (pts_raw[:, 0] - x0) / w * tiulpin_size
    out[:, 1] = (pts_raw[:, 1] - y0) / h * tiulpin_size
    return out


# ----------------------------------------------------------------------------- #
# Finding a (case_id, side) to demo on                                          #
# ----------------------------------------------------------------------------- #

def find_dcm(dcm_dir: str, case_id: str):
    """
    Look for {case_id}.dcm, either flat or one subfolder deep.
    Returns the path or None.
    """
    flat = os.path.join(dcm_dir, f"{case_id}.dcm")
    if os.path.exists(flat):
        return flat
    matches = glob.glob(os.path.join(dcm_dir, "*", f"{case_id}.dcm"))
    return matches[0] if matches else None


def discover_cases(tiulpin_png_dir: str, pts_dir: str):
    """
    Walk the Tiulpin PNG directory and return a list of (case_id, side)
    tuples that have BOTH a preprocessed PNG and a matching .pts file.
    The Tiulpin filename convention is <case_id>_00_<L|R>.png
    (from oai_process_skipped.save_knee_crop).
    """
    candidates = []
    for png in glob.glob(os.path.join(tiulpin_png_dir, "*", "*_00_*.png")):
        base = os.path.basename(png)
        # format: {case_id}_00_{side}.png
        if "_00_" not in base:
            continue
        case_id, _, side_suffix = base.rpartition("_00_")
        side = side_suffix.split(".")[0].upper()
        if side not in ("L", "R"):
            continue
        pts_path = os.path.join(pts_dir, f"{case_id}_{side}.pts")
        if os.path.exists(pts_path):
            candidates.append((case_id, side, png, pts_path))
    return candidates


def pick_case(candidates, case_id=None, side=None, seed=None):
    """Pick a (case_id, side) by explicit args or random."""
    if case_id is not None and side is not None:
        for c in candidates:
            if c[0] == case_id and c[1] == side.upper():
                return c
        raise FileNotFoundError(
            f"No candidate with case_id={case_id} side={side} (out of {len(candidates)})"
        )
    rng = random.Random(seed)
    return rng.choice(candidates)


# ----------------------------------------------------------------------------- #
# Drawing the overlay                                                            #
# ----------------------------------------------------------------------------- #

def get_font(size: int = 12):
    """Try to load a TTF font; fall back to PIL's default bitmap font."""
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/Library/Fonts/Arial.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ):
        if os.path.exists(candidate):
            try:
                return ImageFont.truetype(candidate, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _text_size(draw, text, font):
    """Return (width, height) of text rendered with font (PIL API compatibility)."""
    try:
        tb = draw.textbbox((0, 0), text, font=font)
        return tb[2] - tb[0], tb[3] - tb[1]
    except AttributeError:
        return draw.textsize(text, font=font)


def draw_landmark_dots(draw, pts_tiulpin, W, H):
    """Draw a yellow dot + black-bordered number for each of the 74 landmarks."""
    font = get_font(size=11)
    for i, (x, y) in enumerate(pts_tiulpin):
        if x < 0 or x > W or y < 0 or y > H:
            continue
        ix, iy = int(round(x)), int(round(y))
        draw.ellipse(
            [ix - LANDMARK_DOT_R, iy - LANDMARK_DOT_R,
             ix + LANDMARK_DOT_R, iy + LANDMARK_DOT_R],
            fill=COLOR_LANDMARK, outline=(0, 0, 0),
        )
        label = str(i)
        tw, th = _text_size(draw, label, font)
        tx, ty = ix + LANDMARK_DOT_R + 2, iy - th - 2
        if tx + tw + 2 > W:
            tx = ix - LANDMARK_DOT_R - tw - 4
        if ty < 0:
            ty = iy + LANDMARK_DOT_R + 2
        draw.rectangle(
            [tx - 1, ty - 1, tx + tw + 1, ty + th + 1],
            fill=COLOR_LANDMARK, outline=(0, 0, 0),
        )
        draw.text((tx, ty), label, fill=(0, 0, 0), font=font)


def draw_patch_boxes(draw, pts_tiulpin, patch_indices, patch_half_size, color, W, H):
    """Draw one rectangle per patch landmark, clipped to the image."""
    for point_idx in patch_indices:
        if point_idx >= len(pts_tiulpin):
            continue
        cx, cy = pts_tiulpin[point_idx]
        x0, y0 = cx - patch_half_size, cy - patch_half_size
        x1, y1 = cx + patch_half_size, cy + patch_half_size
        if x1 < 0 or y1 < 0 or x0 > W or y0 > H:
            continue
        draw.rectangle([x0, y0, x1, y1], outline=color, width=LINE_WIDTH)


# ----------------------------------------------------------------------------- #
# Main demo entry point                                                          #
# ----------------------------------------------------------------------------- #

def run_one_case(case_id, side, png_path, pts_path):
    """
    Process a single (case_id, side) and save the overlay JPG.
    Returns the output path.
    """
    side = side.upper()
    color = COLOR_PATCH_LEFT if side == "L" else COLOR_PATCH_RIGHT

    # 1) Load the Tiulpin PNG
    pil = Image.open(png_path).convert("RGB")
    W, H = pil.size
    if (W, H) != (TIULPIN_SIZE, TIULPIN_SIZE):
        print(
            f"  [warn] {case_id}_{side} PNG is {W}x{H}, "
            f"expected {TIULPIN_SIZE}x{TIULPIN_SIZE}."
        )
    draw = ImageDraw.Draw(pil)

    # 2) Load the .pts in raw DICOM pixel space
    pts_raw = parse_pts(pts_path)
    if pts_raw.shape[0] != 74:
        print(
            f"  [warn] {case_id}_{side} .pts has {pts_raw.shape[0]} points, "
            f"expected 74."
        )

    # 3) Recompute the same crop bbox that the preprocess pipeline used.
    dcm_path = find_dcm(DCM_DIR, case_id)
    if dcm_path is None:
        raise FileNotFoundError(
            f"DICOM not found for {case_id} in {DCM_DIR} -- can't recompute bbox."
        )
    ds = pydicom.dcmread(dcm_path)
    pixel_spacing = float(ds.PixelSpacing[0])
    target_px = 140.0 / pixel_spacing
    img_arr = dicom_to_uint8(dcm_path)
    h_dcm, w_dcm = img_arr.shape[:2]
    bbox = bbox_from_points(pts_raw, target_px)
    bbox = clamp_bbox(bbox, w_dcm, h_dcm)
    x0, y0, x1, y1 = bbox
    print(f"  DICOM   : {dcm_path}")
    print(f"  Spacing : {pixel_spacing} mm/px  ->  target_px = {target_px:.1f}")
    print(f"  BBox    : ({x0:.1f}, {y0:.1f}, {x1:.1f}, {y1:.1f})  "
          f"size = {x1 - x0:.1f} x {y1 - y0:.1f}")

    # Map landmarks into the Tiulpin image and warn if many fall off-image.
    pts_tiulpin = pts_raw_to_tiulpin(pts_raw, bbox, tiulpin_size=W)
    in_x = np.logical_and(pts_tiulpin[:, 0] >= 0, pts_tiulpin[:, 0] <= W)
    in_y = np.logical_and(pts_tiulpin[:, 1] >= 0, pts_tiulpin[:, 1] <= H)
    n_in = int(np.sum(in_x & in_y))
    print(f"  Landmarks inside the {W}x{H} image: "
          f"{n_in} / {len(pts_tiulpin)}")

    # 4) Draw the 41 patch rectangles on the Tiulpin image.
    patch_half_size, _ = calculate_patch_sizes((H, W))
    print(f"  Patch   : half_size = {patch_half_size:.2f}  "
          f"-> {2 * patch_half_size:.1f} x {2 * patch_half_size:.1f} px boxes")
    draw_patch_boxes(
        draw, pts_tiulpin, PATCH_POINT_INDICES,
        patch_half_size=patch_half_size, color=color, W=W, H=H,
    )

    # 5) Draw the 74 landmark dots + numbers
    draw_landmark_dots(draw, pts_tiulpin, W, H)

    # 6) Add a small title in the upper-left corner
    title_font = get_font(size=14)
    title = f"{case_id}_{side}  (Tiulpin {W}x{H}, n_pts={len(pts_raw)})"
    tw, th = _text_size(draw, title, title_font)
    draw.rectangle([0, 0, tw + 12, th + 12], fill=color, outline=(0, 0, 0))
    draw.text((6, 4), title, fill=COLOR_TEXT, font=title_font)

    # 7) Save
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(OUTPUT_DIR, f"{case_id}_{side}_overlay.jpg")
    pil.save(out_path, quality=95)
    return out_path


def main():
    p = argparse.ArgumentParser(
        description="Overlay the 41 bonefinder patch rectangles on a Tiulpin 2018 PNG."
    )
    p.add_argument("--case-id", default=None,
                   help="Specific case_id (e.g. 9000099). Random if omitted.")
    p.add_argument("--side", default=None, choices=["L", "R", "l", "r"],
                   help="L or R. Required if --case-id is given.")
    p.add_argument("--seed", type=int, default=None,
                   help="Random seed for reproducible case selection.")
    args = p.parse_args()

    print(f"[tiulpin_overlay_demo] TIULPIN_PNG_DIR = {TIULPIN_PNG_DIR}")
    print(f"[tiulpin_overlay_demo] PTS_DIR         = {PTS_DIR}")
    print(f"[tiulpin_overlay_demo] DCM_DIR         = {DCM_DIR}")
    print(f"[tiulpin_overlay_demo] OUTPUT_DIR      = {OUTPUT_DIR}")
    print()

    candidates = discover_cases(TIULPIN_PNG_DIR, PTS_DIR)
    if not candidates:
        print("[error] No (case_id, side) found with both a Tiulpin PNG and a .pts.")
        print("        Check TIULPIN_PNG_DIR and PTS_DIR.")
        sys.exit(1)
    print(f"[tiulpin_overlay_demo] {len(candidates)} candidate case(s) found.")

    case_id, side, png_path, pts_path = pick_case(
        candidates,
        case_id=args.case_id,
        side=args.side,
        seed=args.seed,
    )
    print(f"\n[tiulpin_overlay_demo] Selected: {case_id} {side}")
    print(f"  PNG : {png_path}")
    print(f"  PTS : {pts_path}")

    try:
        out_path = run_one_case(case_id, side, png_path, pts_path)
    except Exception as e:
        print(f"\n[error] {e}")
        traceback.print_exc()
        sys.exit(2)

    print(f"\n[tiulpin_overlay_demo] Saved overlay -> {out_path}")


if __name__ == "__main__":
    main()
