"""
Spearman correlation between heatmap_ml and the ground-truth scores
(gt_jsn_ml, gt_osn_ml) found in csv\ours_inference_v2_results.csv.

For each pair, rows where the ground-truth value is exactly 0 are
ignored, as requested. NaN entries are also dropped so that
scipy.stats.spearmanr never receives missing data.
"""

import pandas as pd
from scipy.stats import spearmanr


def main() -> None:
    # Load the CSV
    csv_path = "csv/Tiulpin_inference_v2_results.csv"
    df = pd.read_csv(csv_path)

    # Make sure the columns we care about are numeric.
    # Some gt_os* cells are empty in the CSV -> they become NaN here.
    for col in ("heatmap_ml", "gt_jsn_ml", "gt_osn_ml"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Correlation 1: heatmap_ml  vs  gt_jsn_ml
    # Drop rows where gt_jsn_ml == 0 (per the requirement)
    df_jsn = df[df["gt_jsn_ml"] != 0].dropna(subset=["heatmap_ml", "gt_jsn_ml"])
    print(f"[heatmap_ml vs gt_jsn_ml]  n = {len(df_jsn)}")
    rho, p = spearmanr(df_jsn["heatmap_ml"], df_jsn["gt_jsn_ml"])
    print(f"  Spearman rho = {rho:.6f}")
    print(f"  p-value      = {p:.6g}")
    print()

    # Correlation 2: heatmap_ml  vs  gt_osn_ml
    # Drop rows where gt_osn_ml == 0 (per the requirement)
    df_osn = df[df["gt_osn_ml"] != 0].dropna(subset=["heatmap_ml", "gt_osn_ml"])
    print(f"[heatmap_ml vs gt_osn_ml]  n = {len(df_osn)}")
    rho, p = spearmanr(df_osn["heatmap_ml"], df_osn["gt_osn_ml"])
    print(f"  Spearman rho = {rho:.6f}")
    print(f"  p-value      = {p:.6g}")


if __name__ == "__main__":
    main()
