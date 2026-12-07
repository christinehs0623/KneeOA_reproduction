"""
Reorganize dataset images according to splits.json.

Before:
    dataset/train/grade_X/
    dataset/test/grade_X/

After:
    dataset/train/grade_X/
    dataset/val/grade_X/
    dataset/test/grade_X/

Fixes filename mismatch such as:
    Disk: 9001695L.png
    JSON: 9001695_L
"""

import json
import re
import shutil
from pathlib import Path

# ── Config ──────────────────────────────────────────────────────────────────
SPLITS_JSON = Path(__file__).resolve().with_name("splits.json")
DATASET_DIR = Path("dataset")
GRADE_COUNT = 5
SPLITS = ("train", "val", "test")
# ────────────────────────────────────────────────────────────────────────────


def normalize_stem(stem: str) -> str:
    """
    Convert:
        9001695L  -> 9001695_L
        9001695R  -> 9001695_R

    Leave already-correct names unchanged.
    """
    return re.sub(r"(\d+)([LR])$", r"\1_\2", stem)


def build_image_map(dataset_dir: Path, existing_splits: tuple) -> dict:
    """
    Walk every <split>/<grade_X>/ folder recursively and return:

        {
            "9001695_L": {
                "path": Path(...),
                "grade": "grade_2"
            }
        }
    """
    image_map = {}

    for split in existing_splits:
        split_path = dataset_dir / split

        if not split_path.exists():
            print(f"  [!] Path not found: {split_path.resolve()}")
            continue

        grade_dirs = [
            d for d in split_path.iterdir()
            if d.is_dir() and d.name.startswith("grade_")
        ]

        print(f"  {split:5s} → {len(grade_dirs)} grade folder(s) found")

        for grade_dir in grade_dirs:
            before = len(image_map)

            for img in grade_dir.rglob("*"):
                if not img.is_file():
                    continue

                stem = normalize_stem(img.stem)

                if stem not in image_map:
                    image_map[stem] = {
                        "path": img,
                        "grade": grade_dir.name,
                    }

            added = len(image_map) - before
            print(f"         {grade_dir.name}: {added:>6,} files indexed")

    return image_map


def reorganize(splits_json: Path, dataset_dir: Path) -> None:

    # 1. Load splits
    from split_data import load_splits
    splits = load_splits(splits_json)

    # 2. Scan existing dataset
    existing = tuple(
        s for s in ("train", "test")
        if (dataset_dir / s).exists()
    )

    print(f"\nScanning splits on disk: {existing}")

    image_map = build_image_map(dataset_dir, existing)

    print(f"\nTotal unique stems in map : {len(image_map):,}")

    # Diagnostic output
    sample_disk = list(image_map.keys())[:5]
    sample_json = splits.get("train", [])[:5]

    print(f"\nSample stems from disk : {sample_disk}")
    print(f"Sample IDs from JSON   : {sample_json}")

    if not image_map:
        raise RuntimeError(
            "No images found. Check DATASET_DIR."
        )

    # Match statistics
    total_ids = sum(len(v) for v in splits.values())
    matched_ids = sum(
        1
        for ids in splits.values()
        for image_id in ids
        if image_id in image_map
    )

    print(
        f"\nMatching IDs: {matched_ids:,}/{total_ids:,} "
        f"({100 * matched_ids / total_ids:.1f}%)"
    )

    # 3. Create target directories
    for split in SPLITS:
        for g in range(GRADE_COUNT):
            (
                dataset_dir
                / split
                / f"grade_{g}"
            ).mkdir(parents=True, exist_ok=True)

    print("\nAll target directories created (train / val / test, grade 0-4).")

    # 4. Move files
    counters = {
        split: {
            "moved": 0,
            "already_ok": 0,
            "missing": 0,
        }
        for split in splits
    }

    for target_split, image_ids in splits.items():

        for image_id in image_ids:

            if image_id not in image_map:
                counters[target_split]["missing"] += 1

                if counters[target_split]["missing"] <= 20:
                    print(f"  [WARN] Not on disk: {image_id}")

                continue

            info = image_map[image_id]

            src = info["path"]
            grade = info["grade"]

            dst = (
                dataset_dir
                / target_split
                / grade
                / src.name
            )

            if src.resolve() == dst.resolve():
                counters[target_split]["already_ok"] += 1
                continue

            shutil.move(str(src), str(dst))

            image_map[image_id]["path"] = dst

            counters[target_split]["moved"] += 1

    # 5. Summary
    print("\n── Summary ─────────────────────────────────────────────────────")

    total_moved = 0

    for split, c in counters.items():
        print(
            f"  {split:5s} │ "
            f"moved: {c['moved']:>5,} │ "
            f"already correct: {c['already_ok']:>5,} │ "
            f"missing from disk: {c['missing']:>5,}"
        )

        total_moved += c["moved"]

    print(f"\n  Total files moved: {total_moved:,}")

    # 6. Final counts
    print("\n── Final file counts ───────────────────────────────────────────")

    for split in SPLITS:

        split_total = 0

        for g in range(GRADE_COUNT):

            grade_dir = dataset_dir / split / f"grade_{g}"

            if grade_dir.exists():
                count = sum(
                    1
                    for p in grade_dir.rglob("*")
                    if p.is_file()
                )
            else:
                count = 0

            split_total += count

            print(
                f"  {split}/grade_{g}: "
                f"{count:>6,}"
            )

        print(f"  {split} total  : {split_total:>6,}\n")


if __name__ == "__main__":

    if not SPLITS_JSON.exists():
        raise FileNotFoundError(
            f"{SPLITS_JSON} not found."
        )

    if not DATASET_DIR.exists():
        raise FileNotFoundError(
            f"{DATASET_DIR} not found.\n"
            f"Current directory: {Path('.').resolve()}"
        )

    reorganize(SPLITS_JSON, DATASET_DIR)

    print("Done ✓")

# Output
# Scanning splits on disk: ('train', 'test')
#   train → 5 grade folder(s) found
#          grade_0:  2,614 files indexed
#          grade_1:  1,199 files indexed
#          grade_2:  1,728 files indexed
#          grade_3:    863 files indexed
#          grade_4:    200 files indexed
#   test  → 5 grade folder(s) found
#          grade_0:    639 files indexed
#          grade_1:    296 files indexed
#          grade_2:    447 files indexed
#          grade_3:    223 files indexed
#          grade_4:     51 files indexed

# Total unique stems in map : 8,260

# Sample stems from disk : ['9001695_L', '9001897_L', '9003126_L', '9003126_R', '9003430_L']
# Sample IDs from JSON   : ['9000099_L', '9000099_R', '9000296_L', '9000296_R', '9000622_L']

# Matching IDs: 8,260/8,953 (92.3%)

# All target directories created (train / val / test, grade 0-4).
#   [WARN] Not on disk: 9000798_L
#   [WARN] Not on disk: 9000798_R
#   [WARN] Not on disk: 9005132_L
#   [WARN] Not on disk: 9005132_R
#   [WARN] Not on disk: 9014209_L
#   [WARN] Not on disk: 9014209_R
#   [WARN] Not on disk: 9033275_L
#   [WARN] Not on disk: 9033275_R
#   [WARN] Not on disk: 9038876_L
#   [WARN] Not on disk: 9038876_R
#   [WARN] Not on disk: 9039744_L
#   [WARN] Not on disk: 9039744_R
#   [WARN] Not on disk: 9047800_L
#   [WARN] Not on disk: 9047800_R
#   [WARN] Not on disk: 9049304_L
#   [WARN] Not on disk: 9057192_L
#   [WARN] Not on disk: 9057192_R
#   [WARN] Not on disk: 9057417_L
#   [WARN] Not on disk: 9057417_R
#   [WARN] Not on disk: 9063015_L
#   [WARN] Not on disk: 9010060_L
#   [WARN] Not on disk: 9010060_R
#   [WARN] Not on disk: 9029095_L
#   [WARN] Not on disk: 9029095_R
#   [WARN] Not on disk: 9036287_L
#   [WARN] Not on disk: 9036287_R
#   [WARN] Not on disk: 9043945_L
#   [WARN] Not on disk: 9043945_R
#   [WARN] Not on disk: 9082137_R
#   [WARN] Not on disk: 9095715_L
#   [WARN] Not on disk: 9095715_R
#   [WARN] Not on disk: 9145695_L
#   [WARN] Not on disk: 9145695_R
#   [WARN] Not on disk: 9150196_L
#   [WARN] Not on disk: 9157251_R
#   [WARN] Not on disk: 9157384_L
#   [WARN] Not on disk: 9157384_R
#   [WARN] Not on disk: 9181790_L
#   [WARN] Not on disk: 9181790_R
#   [WARN] Not on disk: 9210230_L
#   [WARN] Not on disk: 9005413_L
#   [WARN] Not on disk: 9005413_R
#   [WARN] Not on disk: 9062942_L
#   [WARN] Not on disk: 9071645_L
#   [WARN] Not on disk: 9126532_L
#   [WARN] Not on disk: 9126532_R
#   [WARN] Not on disk: 9130855_L
#   [WARN] Not on disk: 9130855_R
#   [WARN] Not on disk: 9143014_L
#   [WARN] Not on disk: 9143014_R
#   [WARN] Not on disk: 9192540_L
#   [WARN] Not on disk: 9192540_R
#   [WARN] Not on disk: 9205505_L
#   [WARN] Not on disk: 9223789_L
#   [WARN] Not on disk: 9223789_R
#   [WARN] Not on disk: 9255353_L
#   [WARN] Not on disk: 9255353_R
#   [WARN] Not on disk: 9368408_L
#   [WARN] Not on disk: 9368408_R
#   [WARN] Not on disk: 9386379_L

# ── Summary ─────────────────────────────────────────────────────
#   train │ moved:   978 │ already correct: 3,968 │ missing from disk:   422
#   val   │ moved: 1,652 │ already correct:     0 │ missing from disk:   139
#   test  │ moved: 1,278 │ already correct:   384 │ missing from disk:   132

#   Total files moved: 3,908

# ── Final file counts ───────────────────────────────────────────
#   train/grade_0:  1,951
#   train/grade_1:    893
#   train/grade_2:  1,313
#   train/grade_3:    632
#   train/grade_4:    157
#   train total  :  4,946

#   val/grade_0:    651
#   val/grade_1:    290
#   val/grade_2:    433
#   val/grade_3:    233
#   val/grade_4:     45
#   val total  :  1,652

#   test/grade_0:    651
#   test/grade_1:    312
#   test/grade_2:    429
#   test/grade_3:    221
#   test/grade_4:     49
#   test total  :  1,662

# Done ✓
# ((.venv) ) sigha@mario:~/grading-knee-oa-using-densenets$ 