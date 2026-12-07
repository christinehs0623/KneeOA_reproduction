from PIL import Image
import os
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

row_names = ['original', 'tiulpin_original', 'ours', 'ours_OARSI']
kl_levels = ['KL0', 'KL1', 'KL2', 'KL3', 'KL4']
sides = ['medial', 'lateral']
img_dir = "Queen_C_png"

CROP_ROWS = ['original', 'ours', 'ours_OARSI']
CROP_TOP = 0
CROP_BOTTOM = 0

ROW_LABELS = {
    'ours': 'ours (KL)',
    'ours_OARSI': 'ours (KL + OARSI)',
    'tiulpin_original': 'Tiulpin et al.[6]',
    'original': 'original'
}


def crop_vertical(img, top_ratio=0.0, bottom_ratio=0.0):
    width, height = img.size
    top = int(height * top_ratio)
    bottom = int(height * (1.0 - bottom_ratio))
    if top >= bottom:
        raise ValueError(f"Invalid crop: top={top}, bottom={bottom}, image height={height}")
    return img.crop((0, top, width, bottom))


def load_and_prepare_image(fpath, row_name, target_size, crop_rows, crop_top, crop_bottom):
    img = Image.open(fpath).convert("RGB")
    if row_name in crop_rows:
        img = crop_vertical(img, top_ratio=crop_top, bottom_ratio=crop_bottom)
    return img.resize(target_size, Image.Resampling.LANCZOS)


def get_image_path(row, kl, side=None):
    if kl == "KL0":
        return os.path.join(img_dir, f"{row}_KL0.png")
    return os.path.join(img_dir, f"{row}_{kl}_{side}.png")


max_w, max_h = 0, 0
for row in row_names:
    for kl in kl_levels:
        paths = [get_image_path(row, kl)] if kl == "KL0" else [get_image_path(row, kl, s) for s in sides]
        for fpath in paths:
            if os.path.exists(fpath):
                with Image.open(fpath) as im:
                    max_w, max_h = max(max_w, im.size[0]), max(max_h, im.size[1])

print(f"Maximum image size: {max_w} x {max_h}")

ncols = 9
nrows = len(row_names)
img_aspect = max_h / max_w

col_w = 2.1
wspace = 0.05
hspace = 0.05
left_margin = 0.05
right_margin = 0.99
top_margin = 0.94
bottom_margin = 0.02

axes_w = col_w * (ncols + (ncols - 1) * wspace)
fig_w = axes_w / (right_margin - left_margin)

col_h = col_w * img_aspect
axes_h = col_h * (nrows + (nrows - 1) * hspace)
fig_h = axes_h / (top_margin - bottom_margin)

fig = plt.figure(figsize=(fig_w, fig_h))
gs = GridSpec(nrows=nrows, ncols=ncols, figure=fig, wspace=wspace, hspace=hspace)
fig.subplots_adjust(left=left_margin, right=right_margin, bottom=bottom_margin, top=top_margin)

axes = {}
col_idx = 0
for kl in kl_levels:
    if kl == "KL0":
        for r in range(len(row_names)):
            axes[(r, kl)] = fig.add_subplot(gs[r, col_idx])
        col_idx += 1
    else:
        for side in sides:
            for r in range(len(row_names)):
                axes[(r, kl, side)] = fig.add_subplot(gs[r, col_idx])
            col_idx += 1

target_size = (max_w, max_h)

for i, row in enumerate(row_names):
    for kl in kl_levels:
        entries = [((i, kl), None)] if kl == "KL0" else [((i, kl, s), s) for s in sides]
        for key, side in entries:
            ax = axes[key]
            fpath = get_image_path(row, kl, side)
            if os.path.exists(fpath):
                img = load_and_prepare_image(fpath, row, target_size, CROP_ROWS, CROP_TOP, CROP_BOTTOM)
                ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])

    ax_y = axes[(i, "KL0")]
    ax_y.set_ylabel(ROW_LABELS[row], fontsize=22, rotation=90, va="center", ha="right", labelpad=18, fontname="DejaVu Sans", fontstyle="italic")
    y_pos = 0.7 if (i == 0 or i == 2) else 0.9
    ax_y.yaxis.set_label_coords(-0.18, y_pos)

axes[(0, "KL0")].set_title("KL 0", fontsize=22, pad=14)

for kl in kl_levels[1:]:
    left, right = axes[(0, kl, "medial")], axes[(0, kl, "lateral")]

    x_center = (left.get_position().x0 + right.get_position().x1) / 2
    y_top = left.get_position().y1 + 0.030
    fig.text(x_center, y_top, kl.replace("KL", "KL "), ha="center", va="bottom", fontsize=22)

    y_side = left.get_position().y1 + 0.006
    medial_x = (left.get_position().x0 + left.get_position().x1) / 2
    fig.text(medial_x, y_side, "medial", ha="center", va="bottom", fontsize=20)

    lateral_x = (right.get_position().x0 + right.get_position().x1) / 2
    fig.text(lateral_x, y_side, "lateral", ha="center", va="bottom", fontsize=18)

output_png = os.path.join(img_dir, "cam_comparison.png")
output_pdf = os.path.join(img_dir, "cam_comparison.pdf")
fig.savefig(output_png, dpi=150, bbox_inches="tight")
fig.savefig(output_pdf, dpi=150, bbox_inches="tight")

plt.show()
plt.close(fig)