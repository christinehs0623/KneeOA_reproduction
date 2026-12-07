import os
import csv
import math
import pydicom
from knee_bbox import parse_pts, clamp_bbox, dicom_to_uint8, bbox_from_points, save_knee_crop


# ── KL label helpers ─────────────────────────────────────────────────────────

def load_kl_labels(csv_path: str, visit: str = "V0") -> dict:
    col_L = f"{visit}XLKL"
    col_R = f"{visit}XRKL"

    labels = {}
    with open(csv_path, newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            mostid = row["MOSTID"].strip()

            def parse_grade(val):
                val = val.strip()
                try:
                    return math.ceil(float(val))   # 3.5 → 4, 3.0 → 3
                except (ValueError, TypeError):
                    return None                    # "P" or blank → unknown

            labels[mostid] = {
                "L": parse_grade(row.get(col_L, "")),
                "R": parse_grade(row.get(col_R, "")),
            }
    return labels


def mostid_from_patient_folder(patient_folder: str) -> str:
    return patient_folder.split("_")[0]


def grade_to_subfolder(kl: int) -> str | None:
    """
    Map a KL grade to an output subfolder name.
    0-4  → "0".."4"
    8, 9 → "other"
    anything else → None (skip)
    """
    if kl in range(5):
        return str(kl)
    if kl in (8, 9):
        return "other"
    return None


# ── main processing ───────────────────────────────────────────────────────────

def process_skipped_from_folder(
    SOURCE_ROOT: str,
    PTS_DIR: str,
    OUTPUT_DIR: str,
    CSV_PATH: str,
    visit: str = "V0",
    verbose: bool = True,
):
    """
    Same walk as process_all_from_folder, but:
      - Skips any case whose output PNG already exists (already processed).
      - Rounds up fractional KL grades (e.g. 3.5 → 4) via math.ceil.
      - Saves KL grades 8 or 9 to an "other" subfolder instead of skipping.
    """
    # create grade subfolders + "other"
    for grade in range(5):
        os.makedirs(os.path.join(OUTPUT_DIR, str(grade)), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, "other"), exist_ok=True)

    kl_labels = load_kl_labels(CSV_PATH, visit=visit)
    print(f"Loaded KL labels for {len(kl_labels)} patient(s) (visit={visit})")

    converted = skipped = already_done = errors = 0

    for patient in sorted(os.listdir(SOURCE_ROOT)):
        patient_path = os.path.join(SOURCE_ROOT, patient)
        if not os.path.isdir(patient_path):
            continue

        mostid = mostid_from_patient_folder(patient)
        grades = kl_labels.get(mostid)
        if grades is None:
            print(f"[SKIP] {patient} — MOSTID '{mostid}' not found in CSV")
            skipped += 1
            continue

        for number_folder in sorted(os.listdir(patient_path)):
            number_path = os.path.join(patient_path, number_folder)
            if not os.path.isdir(number_path):
                continue

            pa_folders = [
                f for f in os.listdir(number_path)
                if f.startswith("PA") and os.path.isdir(os.path.join(number_path, f))
            ]
            if not pa_folders:
                print(f"[SKIP] No PA folder in {patient}/{number_folder}")
                skipped += 1
                continue

            for pa_folder in sorted(pa_folders):
                pa_path   = os.path.join(number_path, pa_folder)
                dcm_files = [
                    f for f in os.listdir(pa_path)
                    if f.lower().endswith(".dcm") and os.path.isfile(os.path.join(pa_path, f))
                ]
                if not dcm_files:
                    print(f"[EMPTY] {pa_path}")
                    continue

                for fname in dcm_files:
                    dcm_path = os.path.join(pa_path, fname)
                    case_id  = os.path.splitext(fname)[0]

                    pts_L = os.path.join(PTS_DIR, patient, number_folder, pa_folder, f"{case_id}_L.pts")
                    pts_R = os.path.join(PTS_DIR, patient, number_folder, pa_folder, f"{case_id}_R.pts")

                    if not os.path.exists(pts_L) and not os.path.exists(pts_R):
                        print(f"[SKIP] No .pts for {case_id}")
                        skipped += 1
                        continue

                    # ── check whether both sides are already done ─────────
                    sides_to_run = []
                    for side, pts_path in [("L", pts_L), ("R", pts_R)]:
                        if not os.path.exists(pts_path):
                            continue

                        kl = grades[side]
                        subfolder = grade_to_subfolder(kl) if kl is not None else None
                        if subfolder is None:
                            continue   # would be skipped anyway

                        out_path = os.path.join(OUTPUT_DIR, subfolder, f"{patient}_00_{side}.png")
                        if os.path.exists(out_path):
                            if verbose:
                                print(f"  [DONE] {side} already exists, skipping → {out_path}")
                            already_done += 1
                        else:
                            sides_to_run.append((side, pts_path))

                    if not sides_to_run:
                        continue   # nothing new to do for this DICOM

                    # ── process only the sides that are missing ───────────
                    try:
                        ds            = pydicom.dcmread(dcm_path)
                        img_arr       = dicom_to_uint8(dcm_path)
                        h, w          = img_arr.shape[:2]
                        pixel_spacing = float(ds.PixelSpacing[0])
                        target_px     = 140.0 / pixel_spacing

                        if verbose:
                            print(f"  [{patient}/{case_id}] {pixel_spacing}mm → {target_px:.1f}px")

                        for side, pts_path in sides_to_run:
                            label = "LEFT" if side == "L" else "RIGHT"
                            kl    = grades[side]

                            if kl is None:
                                print(f"  [SKIP] {label} KL grade unknown (P) for {mostid}")
                                skipped += 1
                                continue

                            subfolder = grade_to_subfolder(kl)
                            if subfolder is None:
                                print(f"  [SKIP] {label} KL grade {kl} unrecognised for {mostid}")
                                skipped += 1
                                continue

                            pts  = parse_pts(pts_path)
                            bbox = clamp_bbox(bbox_from_points(pts, target_px), w, h)
                            x0, y0, x1, y1 = [int(v) for v in bbox]
                            crop = img_arr[y0:y1, x0:x1]

                            out_path = os.path.join(OUTPUT_DIR, subfolder, f"{patient}_00_{side}.png")
                            save_knee_crop(crop, out_path)

                            if verbose:
                                print(f"  {label} KL={kl} → {subfolder}/ → {out_path}")

                        converted += 1

                    except Exception as e:
                        print(f"[ERROR] {dcm_path} → {e}")
                        errors += 1

    print()
    print("=" * 50)
    print(f"Done — {converted} case(s) processed, "
          f"{already_done} already done (skipped), "
          f"{skipped} still skipped, {errors} error(s)")
    print(f"Output folder: {OUTPUT_DIR}")


if __name__ == "__main__":
    process_skipped_from_folder(
        SOURCE_ROOT = "/data/net/datasets/MOST/preprocess_Knee_Radiographs",
        PTS_DIR     = "/data/net/datasets/MOST/preprocess_Points_Knee_Radiographs",
        OUTPUT_DIR  = "/data/net/datasets/MOST/preprocess_Knee_Radiographs_Tiulpin_png",
        CSV_PATH    = "MOST_labels.csv",
        visit       = "V0",
    )