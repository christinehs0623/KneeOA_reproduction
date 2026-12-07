import os
import shutil
import pandas as pd

# Path to your metadata file (CSV-like, pipe-delimited)
metadata_file = "/run/media/sigha/Backup Sidney/Polyshape/OAI/V00/metadata.txt"

# Path to your DICOM files
dicom_dir = "/run/media/sigha/Backup Sidney/Polyshape/OAI/V00"

# Path to output directory (where folders 0, 1, 2, etc. will be created)
output_dir = "/run/media/sigha/Backup Sidney/Polyshape/OAI/V00"

# Create output directory if it doesn't exist
os.makedirs(output_dir, exist_ok=True)

# Load metadata file
df = pd.read_csv(metadata_file, sep="|")

# Loop through each row in the metadata
for _, row in df.iterrows():
    dicom_id = str(row['ID'])
    kl_score = row['V00XRKL']
    side = row['SIDE']  # Optional if you want to keep track of LEFT/RIGHT
    
    # Construct DICOM file name
    dicom_file = os.path.join(dicom_dir, f"{dicom_id}.dcm")
    
    # Check if file exists
    if not os.path.isfile(dicom_file):
        print(f"Warning: DICOM file {dicom_file} not found. Skipping.")
        continue
    
    # Create folder for this KL score if it doesn't exist
    kl_folder = os.path.join(output_dir, str(kl_score))
    # os.makedirs(kl_folder, exist_ok=True)
    
    # Construct destination file path
    dest_file = os.path.join(kl_folder, f"{dicom_id}_side{side}.dcm")
    
    # Move the file
    shutil.move(dicom_file, dest_file)
    print(f"Moved {dicom_file} -> {dest_file}")

print("All files have been organized by KL score.")