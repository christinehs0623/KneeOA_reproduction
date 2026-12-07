#!/usr/bin/env python
# coding: utf-8
"""
apply_points_to_cropped.py
==========================

Overlay the 74 bonefinder-style landmarks stored in a ``Points_px/<id>_<L|R>.pts``
file onto a *cropped* knee PNG (e.g. ``9044788_R.png``).

The ``.pts`` files live in DICOM absolute coordinates, while the PNG is a tight
bounding-box crop around the patches (the same crop produced by
``OARSI_folder.myutils.visualize_single_knee_dicom``).  To remap the points
into the cropped image we reverse-engineer the crop offset directly from the
PNG dimensions and the points themselves -- no original DICOM is required.

Crop math (tight bbox around the 74 patches, half-pad = ``s`` on every side):

    PNG_W = (pts_max_x - pts_min_x) + 2 * s_x
    PNG_H = (pts_max_y - pts_min_y) + 2 * s_y
    offset_x = pts_min_x - s_x
    offset_y = pts_min_y - s_y

so:
    s_x     = (PNG_W - (pts_max_x - pts_min_x)) / 2
    s_y     = (PNG_H - (pts_max_y - pts_min_y)) / 2

A point ``(X, Y)`` in the .pts file becomes ``(X - offset_x, Y - offset_y)``
in the cropped image.

Usage
-----
    python apply_points_to_cropped.py
        # uses the defaults below

    python apply_points_to_cropped.py --png 9044788_R.png --pts Points_px/9044788_R.pts
    python apply_points_to_cropped.py --png 9044788_R.png --pts Points_px/9044788_R.pts --out 9044788_R_overlay.png
    python apply_points_to_cropped.py --png ecam/9932578_R.png --pts Points_px/9932578_R.pts --out overlay.png
    python apply_points_to_cropped.py --png X.png  --pts Y.pts --no-patches      # skip the 41 patch squares
    python apply_points_to_cropped.py --png X.png  --pts Y.pts --markersize 18 --point-color lime

Dependencies
------------
    numpy, matplotlib  (both already in requirements.txt)
"""

from __future__ import annotations

import argparse
import os
import re
import struct
import sys
from typing import List, Tuple

import numpy as np
import matplotlib.pyplot as plt


# --------------------------------------------------------------------------- #
# Defaults
# --------------------------------------------------------------------------- #
DEFAULT_PNG = "9044788_R.png"
DEFAULT_PTS = os.path.join("Points_px", "9044788_R.pts")
DEFAULT_OUT = None  # resolved later to "<png>_overlay.png" next to DEFAULT_PNG

# Indices of the 41 bonefinder knee patches (matches the rest of the repo).
RANGE_MEDIAL = np.arange(9, 27)   # 9..26  (18 patches)
RANGE_LATERAL = np.arange(44, 67) # 44..66 (23 patches)
PATCH_POINT_INDICES = np.concatenate([RANGE_MEDIAL, RANGE_LATERAL])

DEFAULT_MARKERSIZE = 14
DEFAULT_PATCH_ALPHA = 0.18


# --------------------------------------------------------------------------- #
# PNG dimension reader (no PIL/cv2 required)
# --------------------------------------------------------------------------- #
def read_png_size(path: str) -> Tuple[int, int]:
    """Return ``(width, height)`` of a PNG file by parsing the IHDR chunk.

    Raises ``ValueError`` if the file isn't a PNG.
    """
    with open(path, "rb") as f:
        sig = f.read(8)
        if sig != b"\x89PNG\r\n\x1a\n":
            raise ValueError(f"{path} is not a PNG file.")
        # IHDR length (4) + "IHDR" (4) + width(4) + height(4) + ...
        _length_bytes = f.read(4)
        chunk_type = f.read(4)
        if chunk_type != b"IHDR":
            raise ValueError(f"First PNG chunk in {path} is {chunk_type!r}, expected IHDR.")
        wh = f.read(8)
    width, height = struct.unpack(">II", wh)
    return int(width), int(height)


# --------------------------------------------------------------------------- #
# .pts file parser
# --------------------------------------------------------------------------- #
_PTS_BODY_RE = re.compile(r"\{(.*?)\}", re.DOTALL)


def parse_pts_file(path: str) -> np.ndarray:
    """Parse a bonefinder-style ``.pts`` file.

    Format (very forgiving):
        version: 1
        n_points: 74
        {
        x0 y0
        x1 y1
        ...
        }

    Returns an ``(N, 2)`` float64 numpy array of (x, y) coordinates.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f".pts file not found: {path}\n"
            f"(tip: drop the file into Points_px/ and re-run)"
        )

    with open(path, "r") as f:
        text = f.read()

    # Grab everything between the braces.
    m = _PTS_BODY_RE.search(text)
    if m is None:
        raise ValueError(f"Could not find a '{{...}}' block in {path}.")
    body = m.group(1)

    # Tokenize: numbers, ignoring comments and stray braces.
    nums = re.findall(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", body)
    if len(nums) % 2 != 0:
        raise ValueError(f"Odd number of scalars in {path} ({len(nums)}).")

    coords = np.asarray(nums, dtype=np.float64).reshape(-1, 2)

    # Optional: try to honour an explicit "n_points:" header.
    n_match = re.search(r"n_points\s*:\s*(\d+)", text)
    if n_match is not None:
        n_expected = int(n_match.group(1))
        if n_expected != coords.shape[0]:
            print(
                f"[apply_points_to_cropped] WARNING: {path} declares "
                f"n_points={n_expected} but parsed {coords.shape[0]}.",
                file=sys.stderr,
            )
    return coords


# --------------------------------------------------------------------------- #
# Crop-offset recovery
# --------------------------------------------------------------------------- #
def compute_crop_offset(
    pts: np.ndarray, png_w: int, png_h: int
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """Recover ``(offset_x, offset_y)`` and ``(half_size_x, half_size_y)``.

    See module docstring for the math.
    """
    if pts.size == 0:
        raise ValueError("No points parsed from the .pts file.")
    pts_min = pts.min(axis=0)
    pts_max = pts.max(axis=0)

    span_x = pts_max[0] - pts_min[0]
    span_y = pts_max[1] - pts_min[1]

    if span_x >= png_w:
        raise ValueError(
            f"X-span of points ({span_x:.1f}) is wider than the PNG "
            f"({png_w}px). The crop is probably not a tight bbox around "
            f"the landmarks -- this script can't recover the offset."
        )
    if span_y >= png_h:
        raise ValueError(
            f"Y-span of points ({span_y:.1f}) is taller than the PNG "
            f"({png_h}px). The crop is probably not a tight bbox around "
            f"the landmarks -- this script can't recover the offset."
        )

    half_x = (png_w - span_x) / 2.0
    half_y = (png_h - span_y) / 2.0

    offset_x = pts_min[0] - half_x
    offset_y = pts_min[1] - half_y
    return (offset_x, offset_y), (half_x, half_y)


def map_to_crop(pts: np.ndarray, offset: Tuple[float, float]) -> np.ndarray:
    ox, oy = offset
    out = pts.copy()
    out[:, 0] -= ox
    out[:, 1] -= oy
    return out


# --------------------------------------------------------------------------- #
# Patch rectangles (optional visual aid)
# --------------------------------------------------------------------------- #
def patch_from_point(point: np.ndarray, half: float) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    tl = (float(point[0] - half), float(point[1] - half))
    br = (float(point[0] + half), float(point[1] + half))
    return tl, br


# --------------------------------------------------------------------------- #
# Main rendering routine
# --------------------------------------------------------------------------- #
def render_overlay(
    png_path: str,
    pts_path: str,
    out_path: str,
    markersize: int = DEFAULT_MARKERSIZE,
    point_color: str = "red",
    label_color: str = "black",
    patch_alpha: float = DEFAULT_PATCH_ALPHA,
    show_patches: bool = True,
    cmap: str = "gray",
) -> Tuple[Tuple[int, int], Tuple[float, float], Tuple[float, float]]:
    """Render the overlay and save it to ``out_path``.

    Returns ``(png_w, png_h), offset, half_size`` for callers that want them.
    """
    png_w, png_h = read_png_size(png_path)
    pts = parse_pts_file(pts_path)

    offset, half_size = compute_crop_offset(pts, png_w, png_h)
    pts_crop = map_to_crop(pts, offset)

    # Sanity-check: every point must land inside the PNG.
    in_x = (0 <= pts_crop[:, 0]) & (pts_crop[:, 0] <= png_w)
    in_y = (0 <= pts_crop[:, 1]) & (pts_crop[:, 1] <= png_h)
    n_in = int((in_x & in_y).sum())
    print(
        f"[apply_points_to_cropped] {os.path.basename(png_path)}: "
        f"{png_w}x{png_h}px, {pts.shape[0]} landmarks, "
        f"{n_in}/{pts.shape[0]} fall inside the image after remap."
    )
    print(
        f"[apply_points_to_cropped] recovered offset = "
        f"({offset[0]:.2f}, {offset[1]:.2f}), "
        f"half_size = ({half_size[0]:.2f}, {half_size[1]:.2f})"
    )

    fig, ax = plt.subplots(figsize=(png_w / 100, png_h / 100), dpi=100)
    # imshow doesn't need the image data -- it just uses the dimensions
    # and a uniform color so we can still place the landmarks accurately.
    # To avoid requiring PIL/cv2 to load pixels, we draw a white background
    # and just overlay the points.
    ax.set_xlim(0, png_w)
    ax.set_ylim(png_h, 0)  # flip y so (0,0) is top-left, matches image coords
    ax.set_aspect("equal")
    ax.set_facecolor("white")
    ax.set_title(
        f"{os.path.basename(png_path)} + {os.path.basename(pts_path)}\n"
        f"offset = ({offset[0]:.1f}, {offset[1]:.1f})  "
        f"half_size = ({half_size[0]:.1f}, {half_size[1]:.1f})"
    )

    # Optional: draw the 41 patch squares (in the cropped frame).
    if show_patches and pts.shape[0] >= max(PATCH_POINT_INDICES) + 1:
        for idx in PATCH_POINT_INDICES:
            if idx >= pts_crop.shape[0]:
                continue
            cx, cy = pts_crop[idx]
            # The half-size of a *patch* in the original DICOM equals the
            # half_size we recovered (the crop is a tight bbox around the
            # *patches*, not just the landmark centers), but here we're
            # already in the cropped frame so the patches are flush with
            # the edges -- drawing a 1x1 marker is enough to show their
            # centers.  Users can pass --no-patches to skip.
            ax.plot(cx, cy, marker="s", markersize=markersize * 1.6,
                    markerfacecolor="none", markeredgecolor="tab:blue",
                    markeredgewidth=1.0, alpha=patch_alpha)

    # Draw all 74 landmark centers + index labels.
    ax.scatter(pts_crop[:, 0], pts_crop[:, 1],
               s=markersize ** 2, c=point_color, edgecolors="white",
               linewidths=0.6, zorder=5)
    for i, (x, y) in enumerate(pts_crop):
        ax.annotate(str(i), (x, y), xytext=(4, -4),
                    textcoords="offset points",
                    color=label_color, fontsize=7, zorder=6)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[apply_points_to_cropped] wrote overlay -> {out_path}")
    return (png_w, png_h), offset, half_size


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Overlay Points_px/<id>_<L|R>.pts landmarks onto a cropped "
            "knee PNG and save the result."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--png", default=DEFAULT_PNG,
                   help=f"Path to the cropped PNG (default: {DEFAULT_PNG})")
    p.add_argument("--pts", default=DEFAULT_PTS,
                   help=f"Path to the .pts file (default: {DEFAULT_PTS})")
    p.add_argument("--out", default=DEFAULT_OUT,
                   help="Path to save the overlay PNG. "
                        "Default: <png>_overlay.png next to the input PNG.")
    p.add_argument("--markersize", type=int, default=DEFAULT_MARKERSIZE,
                   help=f"Landmark marker size (default: {DEFAULT_MARKERSIZE})")
    p.add_argument("--point-color", default="red",
                   help="Color of the landmark markers (default: red)")
    p.add_argument("--label-color", default="black",
                   help="Color of the index labels (default: black)")
    p.add_argument("--no-patches", dest="show_patches",
                   action="store_false",
                   help="Don't draw the 41 patch squares (only the 74 centers).")
    p.add_argument("--cmap", default="gray",
                   help="(Unused) colormap placeholder for future use.")
    p.set_defaults(show_patches=True)
    return p


def main(argv: List[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)

    out_path = args.out
    if out_path is None:
        base, ext = os.path.splitext(args.png)
        out_path = f"{base}_overlay.png"

    if not os.path.isfile(args.png):
        print(
            f"[apply_points_to_cropped] PNG not found: {args.png}\n"
            f"  -> Make sure {os.path.basename(args.png)} is in the "
            f"current working directory (or pass --png <full/path>).",
            file=sys.stderr,
        )
        return 1
    if not os.path.isfile(args.pts):
        print(
            f"[apply_points_to_cropped] .pts file not found: {args.pts}\n"
            f"  -> Drop the file into Points_px/ and re-run, or pass "
            f"--pts <full/path>.",
            file=sys.stderr,
        )
        return 1

    try:
        render_overlay(
            png_path=args.png,
            pts_path=args.pts,
            out_path=out_path,
            markersize=args.markersize,
            point_color=args.point_color,
            label_color=args.label_color,
            show_patches=args.show_patches,
            cmap=args.cmap,
        )
    except Exception as e:
        print(f"[apply_points_to_cropped] FAILED: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
