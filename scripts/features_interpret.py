#!/usr/bin/env python3
"""
Post-processes extracted window-level motion features into more interpretable
tables, summaries, and plots for quick inspection of style-related patterns.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def load_features(p):
    df = pd.read_csv(p)
    # Minimal required:
    need = ["t_start","t_end","regularity","offbeat_index","vert_lat_ratio","predicted_style"]
    miss = [c for c in need if c not in df.columns]
    if miss:
        raise ValueError(f"Spalten fehlen in {p}: {miss}\nBitte den Patch in run_viz_bpm.py übernehmen.")
    return df

def write_summary(df, out_txt):
    n = len(df)
    dur = (df["t_end"].max() - df["t_start"].min()) if n else 0.0
    reg_med = df["regularity"].median()
    off_med = df["offbeat_index"].median()
    vlr_med = df["vert_lat_ratio"].median()
    style_counts = df["predicted_style"].value_counts(dropna=False)

    lines = []
    lines.append(f"Windows: {n}, Duration (approx.): {dur:.1f} s")
    lines.append(f"Median Regularity: {reg_med:.2f}  |  Median Off-Beat: {off_med:.2f}  |  Median Vert/Lat: {vlr_med:.2f}")
    lines.append("Predicted Style (Majority): " + (style_counts.idxmax() if n else "n/a"))
    lines.append("Style Distribution:")
    for k, v in style_counts.items():
        lines.append(f"  - {k}: {v} windows")
    
    # Quality check
    few_steps = (df.get("n_steps", pd.Series([np.nan]*n)) < 2).sum() if n else 0
    lines.append(f"Windows with <2 steps: {few_steps}")
    
    Path(out_txt).write_text("\n".join(lines), encoding="utf-8")

def plot_timeline(df, out_png):
    # Automatic color legend
    styles = df["predicted_style"].fillna("Unknown").unique().tolist()
    style_to_y = {s: i for i, s in enumerate(styles)}
    y = [style_to_y[s] for s in df["predicted_style"].fillna("Unknown")]
    
    plt.figure(figsize=(10, 1 + 0.3*len(styles)))
    for i, row in df.iterrows():
        plt.plot([row["t_start"], row["t_end"]], [y[i], y[i]], linewidth=6)
    
    plt.yticks(list(style_to_y.values()), list(style_to_y.keys()))
    plt.xlabel("Time (s)")
    plt.title("Timeline: Predicted Style per Window")
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close()

def plot_scatter_reg_off(df, out_png):
    plt.figure(figsize=(6, 5))
    for s, sub in df.groupby("predicted_style"):
        plt.scatter(sub["regularity"], sub["offbeat_index"], label=s, alpha=0.8)
    
    plt.xlabel("Regularity (0..1)")
    plt.ylabel("Off-Beat Ratio (0..1)")
    plt.title("Regularity vs. Off-Beat (by Style)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close()

def plot_hist_vlr(df, out_png):
    plt.figure(figsize=(6, 4))
    vals = df["vert_lat_ratio"].replace([np.inf, -np.inf], np.nan).dropna().to_numpy()
    if vals.size == 0:
        vals = np.array([0.0])
        
    plt.hist(vals, bins=min(12, max(5, len(vals)//2)), edgecolor='black')
    plt.xlabel("Vertical/Lateral Ratio")
    plt.ylabel("Frequency")
    plt.title("Distribution: Vertical vs. Lateral")
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--infile", default="out_viz/features_windows.csv")
    ap.add_argument("--outdir", default="out_viz")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    df = load_features(Path(args.infile))

    # Sort by time and select relevant columns for output
    show_cols = ["t_start", "t_end", "regularity", "offbeat_index", "vert_lat_ratio",
                 "wrist_jerk_median" if "wrist_jerk_median" in df.columns else None,
                 "n_steps" if "n_steps" in df.columns else None,
                 "regularity_label" if "regularity_label" in df.columns else None,
                 "offbeat_label" if "offbeat_label" in df.columns else None,
                 "vert_lat_label" if "vert_lat_label" in df.columns else None,
                 "predicted_style",
                 "techno_score" if "techno_score" in df.columns else None,
                 "hiphop_score" if "hiphop_score" in df.columns else None]
    show_cols = [c for c in show_cols if c is not None and c in df.columns]

    dfo = df.sort_values("t_start").reset_index(drop=True).copy()
    
    # Round numerical values for better readability
    float_cols = ["regularity", "offbeat_index", "vert_lat_ratio", "wrist_jerk_median", "techno_score", "hiphop_score"]
    for c in float_cols:
        if c in dfo.columns:
            dfo[c] = dfo[c].astype(float).round(3)

    dfo.to_csv(outdir/"features_interpreted.csv", index=False)
    write_summary(dfo, out_txt=outdir/"features_summary.txt")

    plot_timeline(dfo, outdir/"timeline_style.png")
    plot_scatter_reg_off(dfo, outdir/"scatter_reg_off.png")
    plot_hist_vlr(dfo, outdir/"hist_vert_lat.png")

    print(f"Success -> Output generated in {outdir}")

if __name__ == "__main__":
    main()