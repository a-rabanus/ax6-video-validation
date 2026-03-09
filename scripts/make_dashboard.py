#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
03_make_dashboard.py
Erzeugt ein kompaktes Dashboard (PNG) plus Einzelplots für:
- BPM-Timeline (aus Intervall-BPM)
- Stil-Timeline (aus features_windows.csv)
- Regularität vs. Off-Beat (Scatter)
- Vertikal/Lateral (Histogramm)
- Phasen-Histogramm der Schritte relativ zum Beat (EXTRA)
- Wrist-Jerk-Boxplot pro Clip (EXTRA; nutzt Fenster-Medianwerte)

Nutzung (Beispiel):
  python scripts/03_make_dashboard.py \
    --features out_viz/features_windows.csv \
    --steps out/step_report.json \
    --bpm_csv out_viz/bpm_estimate.csv \
    --summary out_viz/summary.txt \
    --outdir out_viz \
    --tag P03_Techno_122BPM_1012
"""
import argparse, json, re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ---------- Loader ----------
def load_features(path):
    df = pd.read_csv(path)
    # Minimal:
    need = ["t_start","t_end","regularity","offbeat_index","vert_lat_ratio"]
    for c in need:
        if c not in df.columns:
            raise ValueError(f"Spalte '{c}' fehlt in {path}.")
    return df

def load_steps(path):
    p = Path(path)
    if p.suffix.lower() == ".json":
        data = json.loads(p.read_text())
        if isinstance(data, dict):
            for k in ("step_timestamps","steps","times"):
                if k in data: return np.asarray(data[k], dtype=float)
        if isinstance(data, list):
            return np.asarray(data, dtype=float)
        raise ValueError("Unerwartetes JSON-Format für Schritte.")
    else:
        df = pd.read_csv(p)
        col = "step_time_s" if "step_time_s" in df.columns else df.columns[0]
        return df[col].to_numpy(float)

def read_beat_bpm(summary_txt, fallback_bpm=None):
    """Versucht beat_bpm aus summary.txt zu lesen; fällt sonst auf fallback zurück."""
    if summary_txt and Path(summary_txt).exists():
        txt = Path(summary_txt).read_text()
        m = re.search(r"inferred_beat_bpm=([0-9.]+)", txt)
        if m: 
            try: return float(m.group(1))
            except: pass
    return fallback_bpm

# ---------- Plots ----------
def plot_bpm_timeline(bpm_csv, ax=None):
    if bpm_csv is None or not Path(bpm_csv).exists():
        if ax: ax.text(0.5,0.5,"keine bpm_estimate.csv", ha="center", va="center")
        return
    df = pd.read_csv(bpm_csv)
    if "bpm_from_interval" not in df.columns:
        if ax: ax.text(0.5,0.5,"bpm_from_interval fehlt", ha="center", va="center")
        return
    y = df["bpm_from_interval"].to_numpy()
    x = np.arange(len(y))
    if ax is None: 
        plt.figure(figsize=(6,3)); ax = plt.gca()
    ax.plot(x, y)
    ax.set_title("BPM-Timeline (Intervall-BPM)")
    ax.set_xlabel("Intervall-Index"); ax.set_ylabel("BPM")

def plot_style_timeline(feat_df, ax=None, style_col="predicted_style"):
    if style_col not in feat_df.columns:
        if ax: ax.text(0.5,0.5,"predicted_style fehlt", ha="center", va="center")
        return
    df = feat_df.sort_values("t_start")
    styles = df[style_col].fillna("Unbekannt").unique().tolist()
    mapping = {s:i for i,s in enumerate(styles)}
    y = [mapping[s] for s in df[style_col].fillna("Unbekannt")]
    if ax is None:
        plt.figure(figsize=(10,1+0.3*len(styles))); ax = plt.gca()
    for i, row in df.iterrows():
        ax.plot([row["t_start"], row["t_end"]], [y[i], y[i]], linewidth=6)
    ax.set_yticks(list(mapping.values())); ax.set_yticklabels(list(mapping.keys()))
    ax.set_xlabel("Zeit (s)"); ax.set_title("Timeline: vorhergesagter Stil je Fenster")

def plot_scatter_reg_off(feat_df, ax=None):
    if ax is None: plt.figure(figsize=(5,4)); ax = plt.gca()
    col = "predicted_style" if "predicted_style" in feat_df.columns else None
    if col:
        for s, sub in feat_df.groupby(col):
            ax.scatter(sub["regularity"], sub["offbeat_index"], label=s, alpha=0.9)
        ax.legend()
    else:
        ax.scatter(feat_df["regularity"], feat_df["offbeat_index"], alpha=0.9)
    ax.set_xlabel("Regularität (0..1)"); ax.set_ylabel("Off-Beat-Anteil (0..1)")
    ax.set_title("Regularität vs. Off-Beat")

def plot_hist_vlr(feat_df, ax=None):
    vals = feat_df["vert_lat_ratio"].replace([np.inf,-np.inf], np.nan).dropna().to_numpy()
    if ax is None: plt.figure(figsize=(5,3)); ax = plt.gca()
    if vals.size == 0: 
        ax.text(0.5,0.5,"keine Daten", ha="center", va="center"); return
    bins = min(12, max(5, len(vals)//2))
    ax.hist(vals, bins=bins, edgecolor="black")
    ax.set_xlabel("Vertikal/Lateral-Verhältnis"); ax.set_ylabel("Häufigkeit")
    ax.set_title("Verteilung Vertikal/Lateral")

def plot_phase_hist(step_ts, beat_bpm, ax=None):
    if beat_bpm is None or step_ts.size == 0:
        if ax: ax.text(0.5,0.5,"keine Schritte/kein Beat-BPM", ha="center", va="center")
        return
    T = 60.0 / beat_bpm
    phi = (np.mod(step_ts, T))/T  # 0..1
    if ax is None: plt.figure(figsize=(5,3)); ax = plt.gca()
    ax.hist(phi, bins=12, range=(0,1), edgecolor="black")
    ax.set_xlabel("Schrittphase relativ zum Beat (0..1)")
    ax.set_ylabel("Häufigkeit")
    ax.set_title("Phasen-Histogramm der Schritte")

def plot_wrist_jerk_box(feat_df, ax=None):
    if "wrist_jerk_median" not in feat_df.columns:
        if ax: ax.text(0.5,0.5,"wrist_jerk_median fehlt", ha="center", va="center")
        return
    vals = feat_df["wrist_jerk_median"].replace([np.inf,-np.inf], np.nan).dropna().to_numpy()
    if ax is None: plt.figure(figsize=(4,3)); ax = plt.gca()
    if vals.size == 0:
        ax.text(0.5,0.5,"keine Wrist-Daten", ha="center", va="center"); return
    ax.boxplot(vals, vert=True, labels=["Wrist-Jerk"])
    ax.set_title("Wrist-Jerk (Fenster-Median)")

# ---------- Main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="out_viz/features_windows.csv")
    ap.add_argument("--steps", default="out/step_report.json")
    ap.add_argument("--bpm_csv", default="out_viz/bpm_estimate.csv")
    ap.add_argument("--summary", default="out_viz/summary.txt")
    ap.add_argument("--outdir", default="out_viz")
    ap.add_argument("--tag", default="", help="Suffix für Dateinamen, z. B. P03_Techno_122BPM_1012")
    args = ap.parse_args()

    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    tag = f"_{args.tag}" if args.tag else ""

    # Daten laden
    feat = load_features(args.features).sort_values("t_start")
    step_ts = load_steps(args.steps) if Path(args.steps).exists() else np.array([])
    # Beat-BPM: erst summary, sonst Median der Intervall-BPM
    bpm_df = pd.read_csv(args.bpm_csv) if Path(args.bpm_csv).exists() else None
    bpm_point = float(np.median(bpm_df["bpm_from_interval"])) if bpm_df is not None and len(bpm_df) else None
    beat_bpm = read_beat_bpm(args.summary, fallback_bpm=bpm_point)

    # Einzeldiagramme speichern
    # 1) Phase-Histogramm
    plt.figure(figsize=(5,3))
    plot_phase_hist(step_ts, beat_bpm, plt.gca())
    plt.tight_layout(); plt.savefig(outdir/f"phase_hist{tag}.png"); plt.close()

    # 2) Wrist-Jerk-Boxplot
    plt.figure(figsize=(4,3))
    plot_wrist_jerk_box(feat, plt.gca())
    plt.tight_layout(); plt.savefig(outdir/f"wrist_jerk_box{tag}.png"); plt.close()

    # Dashboard (2×3 Subplots)
    fig, axes = plt.subplots(2, 3, figsize=(14,7))
    plot_bpm_timeline(args.bpm_csv, ax=axes[0,0])
    plot_style_timeline(feat, ax=axes[0,1])
    plot_scatter_reg_off(feat, ax=axes[0,2])
    plot_hist_vlr(feat, ax=axes[1,0])
    plot_phase_hist(step_ts, beat_bpm, ax=axes[1,1])
    plot_wrist_jerk_box(feat, ax=axes[1,2])
    fig.suptitle("Dance Recognition – Dashboard", y=0.98)
    plt.tight_layout(rect=[0,0,1,0.96])
    fig.savefig(outdir/f"dashboard{tag}.png")
    plt.close(fig)

    # Kurzfazit
    lines = []
    lines.append(f"Fenster: {len(feat)}   Zeitbereich: {feat['t_start'].min():.2f}s–{feat['t_end'].max():.2f}s")
    lines.append(f"Beat-BPM: {beat_bpm if beat_bpm is not None else 'n/a'}")
    if "predicted_style" in feat.columns:
        good = (feat.get("n_steps", 0) >= 3) & (feat["regularity"].fillna(0) >= 0.20)
        counts = feat.loc[good, "predicted_style"].value_counts()
        lines.append(f"Stil-Mehrheit (gute Fenster): {counts.idxmax() if len(counts) else 'Unbekannt'}")
    (outdir/f"dashboard_summary{tag}.txt").write_text("\n".join(lines), encoding="utf-8")

    print("OK →", outdir/f"dashboard{tag}.png")

if __name__ == "__main__":
    main()