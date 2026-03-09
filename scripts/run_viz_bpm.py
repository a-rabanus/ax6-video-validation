#!/usr/bin/env python3
"""
Visualisiert Knöchel-Zeitreihen mit Schrittmarken, schätzt BPM (mit Oktaven-Check)
und exportiert interpretierbare Features pro Fenster (Labels, n_steps, Scores).

Inputs (Standardpfade):
- out/step_report.json  -> {"step_timestamps":[...]}  (oder .csv mit Spalte step_time_s)
- out/left_ankle.csv    -> t,x,y,z  (falls nicht vorhanden, nutzt --right)
- out/right_ankle.csv   -> t,x,y,z  (optional/als Fallback)
- out/left_wrist.csv    -> t,x,y,z  (optional)
- out/right_wrist.csv   -> t,x,y,z  (optional)

Outputs (Standard: out_viz/):
- plot_ankle.png
- bpm_estimate.csv
- summary.txt
- features_windows.csv  (inkl. Labels, n_steps, techno/hiphop Scores, predicted_style)

CLI:
  python scripts/run_viz_bpm.py \
    --steps out/step_report.json \
    --right out/right_ankle.csv \
    --left_wrist out/left_wrist.csv --right_wrist out/right_wrist.csv \
    --outdir out_viz --win 2.0 --hop 1.0
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ---------- Load & Helper ----------

def load_step_timestamps(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text())
        if isinstance(data, dict):
            for k in ("step_timestamps","steps","times"):
                if k in data: 
                    return np.asarray(data[k], dtype=float)
        if isinstance(data, list):
            return np.asarray(data, dtype=float)
        raise ValueError(f"Unerwartetes JSON-Format in {path}")
    else:
        df = pd.read_csv(path)
        col = "step_time_s" if "step_time_s" in df.columns else df.columns[0]
        return df[col].to_numpy(dtype=float)

def load_joint_csv_xyz(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    cols = {c.lower(): c for c in df.columns}
    t = cols.get("t") or cols.get("time") or cols.get("timestamp")
    x = cols.get("x"); y = cols.get("y"); z = cols.get("z")
    if not t or not y:
        raise ValueError(f"{path} benötigt Spalten t/time/timestamp und y (x/z empfohlen).")
    out = pd.DataFrame({
        "t": df[t].astype(float),
        "x": df[x].astype(float) if x else np.nan,
        "y": df[y].astype(float),
        "z": df[z].astype(float) if z else np.nan,
    }).sort_values("t").reset_index(drop=True)
    return out

def plot_ankle(df: pd.DataFrame, step_ts: np.ndarray, out_png: Path, title="Knöchel (y) mit Schrittmarken"):
    plt.figure(figsize=(10,4))
    plt.plot(df["t"], df["y"])
    for st in step_ts:
        plt.axvline(st, linestyle="--", alpha=0.6)
    plt.title(title); plt.xlabel("Zeit (s)"); plt.ylabel("vertikal y")
    plt.tight_layout(); plt.savefig(out_png); plt.close()

# ---------- BPM-Schätzer ----------

def robust_bpm(step_ts: np.ndarray):
    if step_ts.size < 2:
        return None, pd.DataFrame(columns=["interval_s","bpm_from_interval"])
    iv = np.diff(step_ts)
    med = np.median(iv)
    keep = (iv > 0) & (iv > 0.25*med) & (iv < 4*med)
    clean = iv[keep] if keep.any() else iv
    bpms = 60.0 / clean if clean.size else np.array([])
    bpm_point = float(np.median(bpms)) if bpms.size else None
    return bpm_point, pd.DataFrame({"interval_s": clean, "bpm_from_interval": bpms})

def infer_beat_bpm_from_steps(step_ts, ratios=(0.5,1.0,2.0,1/3,3.0), bpm_min=60, bpm_max=200):
    """Wählt das Beattempo, auf dessen Raster die Schritte am besten einrasten (Oktaven-Check)."""
    if len(step_ts) < 2: return None
    step_bpm, _ = robust_bpm(step_ts)
    if step_bpm is None: return None

    def circ_dist(phi, grid):
        d = []
        for p in phi:
            d.append(min(min(abs(p-g), 1-abs(p-g)) for g in grid))
        return np.array(d)

    def score_for(beat_bpm):
        T = 60.0 / beat_bpm
        phi = (np.mod(step_ts, T)) / T
        grid = sorted({0.0, 0.5, 1/3, 2/3, 0.25, 0.75})  # Beat + Off-Beat-Punkte
        d = circ_dist(phi, grid)
        return 1.0 - 2.0*np.median(d)  # grob 0..1

    cands = []
    for r in ratios:
        bb = step_bpm * r
        if bpm_min <= bb <= bpm_max:
            cands.append((bb, score_for(bb), r))
    if not cands: return None
    best = max(cands, key=lambda x: x[1])
    return {"step_bpm": step_bpm, "beat_bpm": best[0], "ratio": best[2], "score": float(best[1])}

# ---------- Feature-Berechnung ----------

def window_pairs(t, win_s=2.0, hop_s=1.0):
    if t.size == 0: return []
    t0, tN = float(np.min(t)), float(np.max(t))
    starts = np.arange(t0, tN - win_s + 1e-9, hop_s)
    return [(s, s+win_s) for s in starts]

def mask_interval(t, ts, te):
    return (t >= ts) & (t < te)

def autocorr_regularity(y, fs, min_T=0.3, max_T=1.0):
    """Regularität 0..1 aus normalisierter Autokorrelation (Peak im plausiblen Perioden-Bereich)."""
    y = y - np.mean(y)
    if np.allclose(y, 0) or len(y) < 4: return 0.0
    n = len(y)
    f = np.fft.rfft(y, n=n*2)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    ac = ac / (ac[0] + 1e-12)
    lags = np.arange(n) / fs
    m = (lags >= min_T) & (lags <= max_T)
    return float(np.clip(np.max(ac[m]) if np.any(m) else 0.0, 0.0, 1.0))

def offbeat_index(step_ts_win, beat_bpm):
    """Anteil der Schritte, die 'zwischen' den Beats liegen (grob)."""
    if beat_bpm is None or len(step_ts_win) == 0: return np.nan
    T = 60.0 / beat_bpm
    phi = (np.mod(step_ts_win, T)) / T  # 0..1
    off = ((phi >= 0.20) & (phi <= 0.45)) | ((phi >= 0.55) & (phi <= 0.80))
    return float(np.mean(off))

def vert_lateral_ratio(x, y, z):
    """Verhältnis vertikale/laterale Energie (RMS). y ~ vertikal, lateral ~ sqrt(x^2+z^2)."""
    m = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    if not np.any(m): return np.nan
    xv, yv, zv = x[m], y[m], z[m]
    vert = np.sqrt(np.mean(yv**2))
    lat  = np.sqrt(np.mean(xv**2 + zv**2))
    return float(vert / (lat + 1e-12))

def wrist_jerk_median(t, x, y, z):
    """Median der zeitlichen Änderung der Handgelenk-Bewegungsstärke (|d|/dt)."""
    m = np.isfinite(t) & np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    if m.sum() < 3: return np.nan
    t = t[m]; x=x[m]; y=y[m]; z=z[m]
    mag = np.sqrt(x*x + y*y + z*z)
    dt  = np.diff(t)
    dm  = np.abs(np.diff(mag))
    v = dm / (dt + 1e-12)
    return float(np.median(v)) if v.size else np.nan

def clip01(x):
    return 0.0 if not np.isfinite(x) else max(0.0, min(1.0, x))

# ---------- Main ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", default="out/step_report.json")
    ap.add_argument("--left",  default="out/left_ankle.csv",  help="Knöchel links (t,x,y,z)")
    ap.add_argument("--right", default="out/right_ankle.csv", help="Knöchel rechts (t,x,y,z)")
    ap.add_argument("--left_wrist",  default="out/left_wrist.csv",  help="optional (t,x,y,z)")
    ap.add_argument("--right_wrist", default="out/right_wrist.csv", help="optional (t,x,y,z)")
    ap.add_argument("--outdir", default="out_viz")
    ap.add_argument("--win", type=float, default=2.0, help="Fensterlänge [s]")
    ap.add_argument("--hop", type=float, default=1.0, help="Schrittweite [s]")
    args = ap.parse_args()

    steps_path = Path(args.steps)
    if not steps_path.exists():
        csv_fallback = steps_path.with_suffix(".csv")
        if csv_fallback.exists():
            steps_path = csv_fallback
        else:
            raise FileNotFoundError(f"Schrittdatei fehlt: {args.steps}")
    step_ts = load_step_timestamps(steps_path)

    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)

    # Ankle wählen: links bevorzugt, sonst rechts
    left_path, right_path = Path(args.left), Path(args.right)
    ankle_path = left_path if left_path.exists() else right_path
    if not ankle_path.exists():
        raise FileNotFoundError("Weder out/left_ankle.csv noch out/right_ankle.csv gefunden.")
    ankle = load_joint_csv_xyz(ankle_path)

    # Optional: Wrists laden
    lw_path, rw_path = Path(args.left_wrist), Path(args.right_wrist)
    lw = load_joint_csv_xyz(lw_path) if lw_path.exists() else None
    rw = load_joint_csv_xyz(rw_path) if rw_path.exists() else None

    # Plot & BPM
    title = "Linker Knöchel – y mit Schrittmarken" if ankle_path == left_path else "Rechter Knöchel – y mit Schrittmarken"
    plot_ankle(ankle, step_ts, outdir / "plot_ankle.png", title=title)

    bpm_point, bpm_df = robust_bpm(step_ts)
    ratio_res = infer_beat_bpm_from_steps(step_ts)
    beat_bpm = ratio_res["beat_bpm"] if ratio_res else bpm_point
    if bpm_df is not None: 
        bpm_df.to_csv(outdir / "bpm_estimate.csv", index=False)

    summary = [
        f"steps_count={step_ts.size}",
        f"step_bpm_median={bpm_point if bpm_point is not None else 'n/a'}",
        f"inferred_beat_bpm={None if beat_bpm is None else round(beat_bpm,2)}"
    ]
    (outdir / "summary.txt").write_text("\n".join(summary), encoding="utf-8")

    # ---------- Features pro Fenster (mit Labels, n_steps, Scores) ----------
    t = ankle["t"].to_numpy()
    pairs = window_pairs(t, args.win, args.hop)
    fs_est = (1.0 / np.median(np.diff(t))) if t.size >= 2 else 30.0

    rows = []
    for ts, te in pairs:
        m = mask_interval(t, ts, te)
        if not np.any(m): 
            continue

        # Kern-Features
        reg = autocorr_regularity(ankle.loc[m,"y"].to_numpy(), fs_est, 0.3, 1.0)
        step_win = step_ts[(step_ts >= ts) & (step_ts < te)]
        n_steps = int(step_win.size)
        obi = offbeat_index(step_win, beat_bpm) if n_steps >= 2 else np.nan
        vlr = vert_lateral_ratio(ankle.loc[m,"x"].to_numpy(),
                                 ankle.loc[m,"y"].to_numpy(),
                                 ankle.loc[m,"z"].to_numpy())

        # Wrist-Jerk (Median) – nimm links, sonst rechts, sonst NaN
        jerk = np.nan
        for wrist in (lw, rw):
            if wrist is None: 
                continue
            mw = mask_interval(wrist["t"].to_numpy(), ts, te)
            if np.any(mw):
                jerk = wrist_jerk_median(wrist.loc[mw,"t"].to_numpy(),
                                         wrist.loc[mw,"x"].to_numpy(),
                                         wrist.loc[mw,"y"].to_numpy(),
                                         wrist.loc[mw,"z"].to_numpy())
                break

        # -------- Labels (Mini-Patch) --------
        def label_reg(r):
            if r < 0.20: return "niedrig"
            if r < 0.50: return "mittel"
            return "hoch"

        def label_off(o):
            if not np.isfinite(o): return "n/a"
            if o < 0.25: return "gering"
            if o < 0.50: return "mittel"
            return "hoch"

        def label_vlr(v):
            if not np.isfinite(v): return "n/a"
            if v < 0.90: return "lateral"
            if v <= 1.20: return "balanciert"
            return "vertikal"

        jerk_label = "n/a"  # optional später per Clip-Statistik in high/low übersetzen

        # -------- Heuristik-Scores (0..1) + Stil-Prediction (Mini-Patch) --------
        techno_score = 0.4*clip01(reg) \
                     + 0.3*(1.0 - clip01(obi if np.isfinite(obi) else 0.5)) \
                     + 0.3*clip01(min(vlr/1.5, 1.0))
        hiphop_score = 0.3*clip01(obi if np.isfinite(obi) else 0.5) \
                     + 0.3*clip01(min((1.2/max(vlr,1e-9)), 1.0)) \
                     + 0.4*clip01(jerk if np.isfinite(jerk) else 0.0)
        pred_style = "Techno" if techno_score >= hiphop_score else "Hip-Hop"

        rows.append(dict(
            t_start=ts, t_end=te,
            step_bpm=bpm_point, beat_bpm=beat_bpm,
            regularity=reg, regularity_label=label_reg(reg),
            offbeat_index=obi, offbeat_label=label_off(obi),
            vert_lat_ratio=vlr, vert_lat_label=label_vlr(vlr),
            wrist_jerk_median=jerk, wrist_jerk_label=jerk_label,
            n_steps=n_steps,
            techno_score=round(techno_score,3),
            hiphop_score=round(hiphop_score,3),
            predicted_style=pred_style
        ))

    pd.DataFrame(rows).to_csv(outdir / "features_windows.csv", index=False)

    print("OK →", outdir/"plot_ankle.png", outdir/"bpm_estimate.csv", outdir/"summary.txt", outdir/"features_windows.csv")

if __name__ == "__main__":
    main()