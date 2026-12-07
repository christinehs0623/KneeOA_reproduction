import os
os.environ["TQDM_DISABLE"] = "1"
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, RegularPolygon
from matplotlib.path import Path
from matplotlib.projections.polar import PolarAxes
from matplotlib.projections import register_projection
from matplotlib.spines import Spine
from matplotlib.transforms import Affine2D

np.random.seed(42)


# --- Standard matplotlib radar_factory helper ---
def radar_factory(num_vars, frame="circle"):
    theta = np.linspace(0, 2 * np.pi, num_vars, endpoint=False)

    class RadarTransform(PolarAxes.PolarTransform):
        def transform_path_non_affine(self, path):
            if path._interpolation_steps > 1:
                path = path.interpolated(num_vars)
            return Path(self.transform(path.vertices), path.codes)

    class RadarAxes(PolarAxes):
        name = "radar"
        PolarTransform = RadarTransform

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.set_theta_zero_location("N")

        def fill(self, *args, closed=True, **kwargs):
            return super().fill(closed=closed, *args, **kwargs)

        def plot(self, *args, **kwargs):
            lines = super().plot(*args, **kwargs)
            for line in lines:
                self._close_line(line)

        def _close_line(self, line):
            x, y = line.get_data()
            if x[0] != x[-1]:
                x = np.append(x, x[0])
                y = np.append(y, y[0])
                line.set_data(x, y)

        def set_varlabels(self, labels):
            self.set_thetagrids(np.degrees(theta), labels)

        def _gen_axes_patch(self):
            if frame == "circle":
                return Circle((0.5, 0.5), 0.5)
            elif frame == "polygon":
                return RegularPolygon((0.5, 0.5), num_vars, radius=0.5, edgecolor="k")
            else:
                raise ValueError("unknown value for 'frame': %s" % frame)

        def _gen_axes_spines(self):
            if frame == "circle":
                return super()._gen_axes_spines()
            elif frame == "polygon":
                spine = Spine(
                    axes=self,
                    spine_type="circle",
                    path=Path.unit_regular_polygon(num_vars),
                )
                spine.set_transform(
                    Affine2D().scale(0.5).translate(0.5, 0.5) + self.transAxes
                )
                return {"polar": spine}
            else:
                raise ValueError("unknown value for 'frame': %s" % frame)

    register_projection(RadarAxes)
    return theta


# --- Real (raw) results ---
df_raw = pd.DataFrame(
    {
        "Faithfulness": [0.038192, 0.026105, 0.015488],
        "Complexity": [0.418041, 0.459088, 0.530788],
        "Randomisation": [0.487000, 0.492527, 0.104871],
        "Robustness": [0.255752, 0.259299, 0.396017],  # lower is better
    },
    index=["Ours (CAM, KL)", "Ours (CAM, KL+OARSI)", "Tiulpin 2018 (GradCAM)"],
)

# Invert Robustness so that, like the other metrics, higher = better
# (this keeps "further from center = better" consistent on every spoke)
df_plot = df_raw.copy()
df_plot["Robustness"] = df_plot["Robustness"].max() - df_plot["Robustness"] + df_plot["Robustness"].min()

# Per-axis min-max normalization: each metric scaled to its own 0-1 range.
# Unlike rank (1,2,3), this preserves the *actual* relative gaps between
# methods (e.g. Tiulpin's Randomisation being far worse than the other two,
# not just "ranked last").
df_safe_rank = (df_plot - df_plot.min()) / (df_plot.max() - df_plot.min())
# Give every method a small floor so a method that is *worst* on a metric
# still shows a visible (non-zero) point on that spoke
df_safe_rank = df_safe_rank * 0.9 + 0.1

colours_order = ["#1b7f79", "#8e44ad", "#e63946"]

method_names = [
    "Ours (CAM, KL)",
    "Ours (CAM, KL+OARSI)",
    "Tiulpin 2018 (GradCAM)",
]

data = [df_safe_rank.columns.values, (df_safe_rank.to_numpy())]
theta = radar_factory(len(data[0]), frame="polygon")
spoke_labels = data.pop(0)

fig, ax = plt.subplots(figsize=(11, 11), subplot_kw=dict(projection="radar"))
fig.subplots_adjust(top=0.85, bottom=0.05)

for i, (d, method) in enumerate(zip(data[0], method_names)):
    ax.plot(theta, d, label=method, color=colours_order[i], linewidth=5.0)
    ax.fill(theta, d, alpha=0.15)

ax.set_varlabels(
    labels=["Faithfulness", "\nComplexity", "\nRandomisation", "Robustness"]
)
ax.tick_params(axis="x", pad=25, labelsize=18)

# Manually push out the horizontal-axis labels (Complexity, Robustness)
# further than the vertical-axis ones
for label, angle in zip(ax.get_xticklabels(), theta):
    x, y = label.get_position()
    if np.isclose(np.cos(angle), 0, atol=0.1):
        continue
    else:
        label.set_position((x, y))
        label.set_x(x + (0.08 if np.cos(angle) > 0 else -0.08))
        label.set_y(y - 0.06)

rmax = np.nanmax(df_safe_rank.values) if np.isfinite(df_safe_rank.values).any() else 1
ax.set_ylim(0, rmax + 0.15)
ax.set_rgrids(np.arange(0, rmax + 0.5, 0.2), labels=[])

ax.set_title(
    "",
    position=(0.5, 1.1),
    ha="center",
    fontsize=15,
)

ax.legend(
    loc="upper left",
    bbox_to_anchor=(0.95, 0.98),
    fontsize=11,
    handlelength=1.5,
    handletextpad=0.5,
    labelspacing=0.4,
    borderpad=0.6,
    frameon=False,
)

plt.tight_layout(rect=[0, 0, 0.95, 1])

save_path = "quantus_cam_radar.png"
fig.savefig(save_path, dpi=150, bbox_inches="tight")
print(f"\nRadar chart saved to: {os.path.abspath(save_path)}")
plt.close(fig)

print("\nDone.")