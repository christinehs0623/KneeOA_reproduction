from PIL import Image
import matplotlib.pyplot as plt
import math
import os

folder = "snapshots/2026_07_13_12_38/test_most_inference"

# image_paths = [
#     f"{folder}/cm_jsnl.png",
#     f"{folder}/cm_jsnm.png",
#     f"{folder}/cm_osfl.png",
#     f"{folder}/cm_ostm.png",
#     f"{folder}/cm_osfm.png",
#     f"{folder}/cm_ostl.png",
#     f"{folder}/cm_kl.png",
# ]

image_paths = [
    f"{folder}/confusion_jsl_aggregated.png",
    f"{folder}/confusion_jsm_aggregated.png",
    f"{folder}/confusion_osfl_aggregated.png",
    f"{folder}/confusion_ostm_aggregated.png",
    f"{folder}/confusion_osfm_aggregated.png",
    f"{folder}/confusion_ostl_aggregated.png",
    f"{folder}/confusion_kl_aggregated.png",
]

cols = 2  # 2 graphs per row
rows = math.ceil(len(image_paths) / cols)

fig, axes = plt.subplots(rows, cols, figsize=(10, 5 * rows))
axes = axes.flatten()

for ax, path in zip(axes, image_paths):
    img = Image.open(path)
    ax.imshow(img)
    ax.set_title("")
    ax.axis("off")

# Hide unused subplots
for ax in axes[len(image_paths):]:
    ax.axis("off")

plt.tight_layout()
plt.savefig("all_confusion_matrices.png", dpi=300, bbox_inches="tight")
plt.show()