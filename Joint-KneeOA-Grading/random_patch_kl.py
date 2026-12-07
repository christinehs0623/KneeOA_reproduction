"""Export reproducible random OAI patch bags compatible with KneeMILDataset.

The sampling region is the FULL HEIGHT of the corresponding image half. The
landmarks identify L/R halves only; patch locations do not follow landmarks.
No bone, joint-space, foreground, or intensity filtering is performed.
"""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import h5py
import numpy as np
import pydicom


DEFAULT_REFERENCE = "original_data/V00/V00_knee_patches_patient_grouped_16_100_all_feature.h5"
DEFAULT_SHAPES = "original_data/V00/id_shapes_LR_V00.npz"
DEFAULT_IMAGES = "/data/net/datasets/OAI_Extracted/images/xray/V00"
N_PATCHES = 41
TARGET_SIZE = (16, 16)


def as_text(value):
    return value.decode() if isinstance(value, bytes) else str(value)


def knee_region(image_shape, left_points, right_points, side):
    """Return an exclusive xyxy image half, assigning sides from saved shapes.

    Some source shapes duplicate the same knee for both L and R. For an
    ambiguous pair use standard OAI display orientation: L on image right,
    R on image left. The exporter records every patient needing this fallback.
    """
    height, width = image_shape
    centers = []
    for points in (left_points, right_points):
        points = np.asarray(points)
        if points.ndim != 2 or points.shape[1] != 2 or not len(points) or not np.isfinite(points).all():
            raise ValueError("Expected finite [N, 2] knee landmarks")
        centers.append(float(points[:, 0].mean()))
    midpoint = width // 2
    if not (0 <= min(centers) <= max(centers) < width):
        raise ValueError("Knee centers lie outside the source image; inspect the saved shapes")
    if side not in ("L", "R"):
        raise ValueError(f"Unknown knee side: {side}")
    center = centers[0 if side == "L" else 1]
    if (centers[0] < midpoint) == (centers[1] < midpoint):
        center = width - 1 if side == "L" else 0
    return (0, 0, midpoint, height) if center < midpoint else (midpoint, 0, width, height)


def patch_width(image_shape):
    """Match the baseline's resolution-scaled 100-pixel source crop.

    Integer boxes have floor(2 * half_width) pixels per side. Baseline boxes
    can differ by one pixel because it truncates landmark-centered edges.
    """
    height, width = image_shape
    return max(1, int(np.sqrt(10000 / (3560 * 4320)) * np.sqrt(height * width)))


def sample_boxes(region, crop_width, seed, knee_id):
    """Uniform distinct integer top-left locations; every crop fits in its half."""
    x0, y0, x1, y1 = region
    nx, ny = x1 - x0 - crop_width + 1, y1 - y0 - crop_width + 1
    if nx <= 0 or ny <= 0 or nx * ny < N_PATCHES:
        raise ValueError(f"Sampling region too small for {N_PATCHES} patches: {region}")
    # Per-knee streams are stable across patient order, subsets, and workers.
    key = hashlib.sha256(f"{seed}:{knee_id}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(key[:16], "little"))
    positions = rng.choice(nx * ny, size=N_PATCHES, replace=False)
    xs, ys = x0 + positions % nx, y0 + positions // nx
    return np.stack((xs, ys, xs + crop_width, ys + crop_width), axis=1).astype(np.int32)


def preprocess(image):
    """Same full-radiograph percentile clipping and scaling as the baseline."""
    image = image.astype(np.float64)
    lo, hi = np.percentile(image, [5, 99])
    if not np.isfinite([lo, hi]).all() or hi <= lo:
        raise ValueError("Radiograph has no usable intensity range")
    np.clip(image, lo, hi, out=image)
    image -= lo
    image /= image.max()
    image *= 65535.0
    return image


def extract_patches(image, boxes, flip):
    patches = []
    for x0, y0, x1, y1 in boxes:
        patch = cv2.resize(image[y0:y1, x0:x1], TARGET_SIZE, interpolation=cv2.INTER_AREA)
        patches.append(np.fliplr(patch) if flip else patch)
    return np.asarray(patches, dtype=np.float32)[..., None]


def save_preview(image, entries, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig, ax = plt.subplots(figsize=(10, 9))
    ax.imshow(image, cmap="gray", vmin=0, vmax=65535)
    for side, region, boxes in entries:
        color = "tab:orange" if side == "L" else "tab:cyan"
        x0, y0, x1, y1 = region
        ax.add_patch(Rectangle((x0, y0), x1-x0, y1-y0, fill=False, color=color, linewidth=2, label=side))
        for a, b, c, d in boxes:
            ax.add_patch(Rectangle((a, b), c-a, d-b, fill=False, color=color, linewidth=.8))
    ax.legend()
    ax.set_title(f"{path.stem}: 41 random patches per available knee")
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def export(args):
    if args.seed < 0 or (args.limit_patients is not None and args.limit_patients < 1):
        raise ValueError("Seed must be nonnegative and patient limit must be positive")
    reference_path, image_dir = Path(args.reference_h5), Path(args.image_dir)
    with np.load(args.shapes_npz) as shapes:
        shape_ids = [as_text(p) for p in shapes["id"]]
        if len(shape_ids) != len(set(shape_ids)):
            raise ValueError("Duplicate patient IDs in shapes NPZ")
        shape_lookup = {pid: i for i, pid in enumerate(shape_ids)}
        left, right = shapes["shapes_L"], shapes["shapes_R"]

    with h5py.File(reference_path, "r") as reference:
        # Preserve the source order and all its knee groups, including the
        # historical exclusion; cv_protocol applies that exclusion unchanged.
        patients = [as_text(p) for p in reference["patient_ids_order"][:]
                    if any(as_text(p) + "_" + s in reference for s in ("L", "R"))]
        required = {pid + "_" + s for pid in patients for s in ("L", "R") if pid + "_" + s in reference}
        missing_images = [p for p in patients if not (image_dir / f"{p}.dcm").is_file()]
        missing_shapes = [p for p in patients if p not in shape_lookup]
        if missing_images or missing_shapes:
            raise ValueError(f"Missing DICOMs ({len(missing_images)}): {missing_images[:10]}; "
                             f"missing shapes ({len(missing_shapes)}): {missing_shapes[:10]}")
        print(f"Source check: {len(patients)} patients, {len(required)} knees; all DICOM paths and shapes found.", flush=True)
        if args.check_data:
            return
        if not args.output:
            raise ValueError("--output is required unless using --check-data")
        output = Path(args.output)
        if output.exists():
            raise FileExistsError(f"Choose a fresh --output; file already exists: {output}")
        selected = patients[:args.limit_patients] if args.limit_patients else patients
        manifest = dict(version=1, kind="random", seed=args.seed, n_patches=N_PATCHES,
                        target_size=list(TARGET_SIZE), region="full_height_image_half",
                        side_assignment="saved_landmark_halves; ambiguous_pair_uses_OAI_L_right_R_left",
                        source_crop="floor(100 * sqrt(H*W / (3560*4320)))",
                        sampling="uniform_distinct_integer_top_left; overlap_allowed; no_tissue_filter",
                        preprocessing="full_image_percentiles_5_99_scaled_65535",
                        reference_h5=str(reference_path.resolve()),
                        image_dir=str(image_dir.resolve()), shapes_npz=str(Path(args.shapes_npz).resolve()),
                        expected_knees=len(required), selected_patients=len(selected))
        content_hash = hashlib.sha256()
        output.parent.mkdir(parents=True, exist_ok=True)
        if args.preview_dir:
            Path(args.preview_dir).mkdir(parents=True, exist_ok=True)
        with h5py.File(output, "x") as target:
            target.attrs["patch_experiment"] = json.dumps(manifest, sort_keys=True)
            target.attrs["extraction_complete"] = False
            # Includes original patients without groups, matching reference order.
            reference.copy("patient_ids_order", target)
            exported = 0
            fallback_patients = []
            for index, pid in enumerate(selected):
                try:
                    pixels = pydicom.dcmread(image_dir / f"{pid}.dcm").pixel_array
                    if pixels.ndim != 2:
                        raise ValueError(f"Expected a 2D radiograph, got {pixels.shape}")
                    image = preprocess(pixels)
                    crop_width = patch_width(image.shape)
                    shape_index = shape_lookup[pid]
                    midpoint = image.shape[1] // 2
                    if ((left[shape_index, :, 0].mean() < midpoint)
                            == (right[shape_index, :, 0].mean() < midpoint)):
                        fallback_patients.append(pid)
                        print(f"{pid}: ambiguous landmark sides; using OAI L=image right, R=image left", flush=True)
                    entries = []
                    for side in ("L", "R"):
                        knee_id = f"{pid}_{side}"
                        if knee_id not in reference:
                            continue
                        source = reference[knee_id]
                        region = knee_region(image.shape, left[shape_index], right[shape_index], side)
                        boxes = sample_boxes(region, crop_width, args.seed, knee_id)
                        flip = bool(source.attrs.get("is_flipped", side == "L"))
                        patches = extract_patches(image, boxes, flip)
                        group = target.create_group(knee_id)
                        for name in ("kl_grade", "aux_feature"):
                            source.copy(name, group)
                        group.create_dataset("patches", data=patches, compression="gzip")
                        group.create_dataset("patch_boxes_xyxy", data=boxes)
                        group.attrs["side"] = side
                        group.attrs["is_flipped"] = flip
                        group.attrs["target_patch_size"] = TARGET_SIZE
                        group.attrs["patch_half_width"] = crop_width / 2
                        group.attrs["source_image_shape"] = image.shape
                        group.attrs["sampling_region_xyxy"] = region
                        group.attrs["side_assignment"] = "oai_convention_fallback" if pid in fallback_patients else "saved_landmarks"
                        # Include actual pixels, labels, and boxes in dataset identity.
                        content_hash.update(knee_id.encode())
                        for data in (patches, boxes, source["kl_grade"][:], source["aux_feature"][:]):
                            content_hash.update(np.ascontiguousarray(data).tobytes())
                        entries.append((side, region, boxes))
                        exported += 1
                    if args.preview_dir and index < args.preview_patients:
                        save_preview(image, entries, Path(args.preview_dir) / f"{pid}.png")
                except Exception as exc:
                    raise RuntimeError(f"Failed on {pid}; incomplete output is marked unusable: {output}") from exc
                if (index + 1) % 100 == 0 or index == 0 or index + 1 == len(selected):
                    print(f"Exported {index+1}/{len(selected)} patients ({exported} knees)", flush=True)
            target.attrs["content_sha256"] = content_hash.hexdigest()
            target.attrs["exported_knees"] = exported
            target.attrs["side_assignment_fallback_patients"] = json.dumps(fallback_patients)
            target.attrs["extraction_complete"] = exported == len(required)
        print(f"Saved {output}; complete cohort: {exported == len(required)}", flush=True)
        if exported != len(required):
            print("This subset is for preview/smoke testing only; shared-fold training requires the full cohort.")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-h5", default=DEFAULT_REFERENCE)
    parser.add_argument("--shapes-npz", default=DEFAULT_SHAPES)
    parser.add_argument("--image-dir", default=DEFAULT_IMAGES)
    parser.add_argument("--output", help="New HDF5 path (never overwrites an existing file)")
    parser.add_argument("--seed", type=int, default=42, help="Patch-sampling seed, independent of training seed")
    parser.add_argument("--check-data", action="store_true", help="Check source file coverage without exporting")
    parser.add_argument("--limit-patients", type=int, help="Export a preview subset; not valid for shared-fold training")
    parser.add_argument("--preview-dir", help="Optional directory for sampling overlays")
    parser.add_argument("--preview-patients", type=int, default=3)
    return parser.parse_args()


if __name__ == "__main__":
    export(parse_args())
