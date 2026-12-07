from pathlib import Path
from split_data import load_splits as load_shared_splits
import os
import json
import pandas as pd
import numpy as np
import pydicom
from PIL import Image

# =========================
# PATHS
# =========================
JSON_PATH = str(Path(__file__).resolve().with_name("splits.json"))
LABELS_PATH = "kxr_sq_bu00.txt"
SOURCE_IMAGE_DIR = "/data/net/datasets/OAI_Extracted/images/xray/V00"
OUTPUT_DIR = "/data/net/datasets/OAI_Extracted/images/xray/V00_sorted"

# =========================
# MODE
# =========================
BILATERAL_MODE = True

# =========================
# FUNCTIONS
# =========================
def convert_dcm_to_png(dcm_path):
    ds = pydicom.dcmread(dcm_path)
    img = ds.pixel_array.astype(np.float32)
    img = (img - img.min()) / (img.max() - img.min())
    img = (img * 255).astype(np.uint8)
    return Image.fromarray(img).convert("L")

def split_bilateral(pil_img, side):
    """
    In OAI PA radiographs, the RIGHT knee is on the LEFT side of the image
    and the LEFT knee is on the RIGHT side (standard radiographic convention).
    Adjust if your images are oriented differently.
    """
    w, h = pil_img.size
    mid = w // 2
    if side == "R":
        return pil_img.crop((0, 0, mid, h))   # left half of image = right knee
    else:
        return pil_img.crop((mid, 0, w, h))   # right half of image = left knee

def sanity_check(dcm_path):
    """Save full image and both halves for visual inspection."""
    img = convert_dcm_to_png(dcm_path)
    w, h = img.size
    mid = w // 2
    img.save("full.png")
    img.crop((0, 0, mid, h)).save("left_half.png")
    img.crop((mid, 0, w, h)).save("right_half.png")
    print(f"Image size: {w}x{h}")
    print("Saved full.png, left_half.png, right_half.png for inspection.")

def load_splits(json_path):
    return load_shared_splits(json_path)


def load_labels(labels_path):
    df = pd.read_csv(labels_path, sep="|")
    label_lookup = {}
    for _, row in df.iterrows():
        if pd.isna(row["V00XRKL"]):
            continue
        patient_id = str(int(row["ID"]))
        side = "R" if row["SIDE"] == 1 else "L"
        kl_grade = int(row["V00XRKL"])
        label_lookup[(patient_id, side)] = kl_grade
    return label_lookup

def process(splits, label_lookup):
    for split_name, sample_list in splits.items():
        print(f"\nProcessing split: {split_name} ({len(sample_list)} samples)")
        for sample in sample_list:
            patient_id, side = sample.split("_")
            key = (patient_id, side)

            if key not in label_lookup:
                print(f"  Missing label: {sample}")
                continue

            kl_grade = label_lookup[key]
            dst_dir = os.path.join(OUTPUT_DIR, split_name, str(kl_grade))
            os.makedirs(dst_dir, exist_ok=True)
            dst_path = os.path.join(dst_dir, sample + ".png")

            if BILATERAL_MODE:
                src_path = os.path.join(SOURCE_IMAGE_DIR, patient_id + ".dcm")
            else:
                src_path = os.path.join(SOURCE_IMAGE_DIR, sample + ".dcm")

            if not os.path.exists(src_path):
                print(f"  Missing image: {src_path}")
                continue

            try:
                img = convert_dcm_to_png(src_path)
                if BILATERAL_MODE:
                    img = split_bilateral(img, side)
                img.save(dst_path)
                print(f"  Saved: {dst_path}")
            except Exception as e:
                print(f"  Error processing {sample}: {e}")

def main():
    print("Loading splits...")
    splits = load_splits(JSON_PATH)

    print("Loading labels...")
    label_lookup = load_labels(LABELS_PATH)
    print(f"  Found {len(label_lookup)} labeled knees")

    print("Processing images...")
    process(splits, label_lookup)

    print("\nDone.")

if __name__ == "__main__":
    main()
    # sanity_check("/data/net/datasets/OAI_Extracted/images/xray/V00/9000099.dcm")
