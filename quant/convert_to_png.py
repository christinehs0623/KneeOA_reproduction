import os
import pydicom
import numpy as np
from PIL import Image

def dcm_to_png_split(dcm_path, output_dir):
    """
    Convert a .dcm file to PNG, split into left/right halves,
    and save as filename_L.png and filename_R.png
    using radiological convention:
      image-left  -> patient's RIGHT (_R)
      image-right -> patient's LEFT  (_L)
    """
    # Read DICOM file
    ds = pydicom.dcmread(dcm_path)
    pixel_array = ds.pixel_array.astype(float)

    # Normalize pixel values to 0-255 (8-bit)
    pixel_array = (np.maximum(pixel_array, 0) / pixel_array.max()) * 255.0
    pixel_array = np.uint8(pixel_array)

    # Convert to PIL Image
    image = Image.fromarray(pixel_array)

    base_name = os.path.splitext(os.path.basename(dcm_path))[0]
    os.makedirs(output_dir, exist_ok=True)

    # Split image in half (vertically down the middle)
    width, height = image.size
    mid = width // 2

    image_left = image.crop((0, 0, mid, height))       # image-left side
    image_right = image.crop((mid, 0, width, height))  # image-right side

    # Radiological convention: image-left = patient's right knee, image-right = patient's left knee
    image_left.save(os.path.join(output_dir, f"{base_name}_R.png"))
    image_right.save(os.path.join(output_dir, f"{base_name}_L.png"))

    print(f"Saved: {base_name}_R.png and {base_name}_L.png")


def batch_process(input_dir, output_dir):
    """Process all .dcm files in a folder."""
    dcm_files = [f for f in os.listdir(input_dir) if f.lower().endswith(".dcm")]

    if not dcm_files:
        print(f"No .dcm files found in {input_dir}")
        return

    for fname in dcm_files:
        dcm_path = os.path.join(input_dir, fname)
        try:
            dcm_to_png_split(dcm_path, output_dir)
        except Exception as e:
            print(f"Failed to process {fname}: {e}")

    print(f"\nDone. Processed {len(dcm_files)} file(s).")


if __name__ == "__main__":
    input_folder = "christine_image"    # <-- change this
    output_folder = "christine_image"  # <-- change this

    batch_process(input_folder, output_folder)