#!/usr/bin/env python3
"""
Segments a long AX6 session (LA/RA/LW/RW) into individual clips
using clap detection on the wrists. Outputs standardized CSVs (t,x,y,z),
a step_report.json for each clip, and a global clips_index.csv.

Usage:
  python scripts/02_segment_by_claps.py --map ax6_map.json \
    --outroot data/processed/P02/2025-11-05/session_01 \
    --labels calib,techno_120_1,hiphop_95_1

Note:
- Labels are optional; defaults to clip_01, clip_02, etc.
- Uses only Pandas/Numpy. Clap coincidence window is ±120 ms.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

def load_ax6_csv_headerflex(path: Path):
    import re
    try:
        df = pd.read_csv(path, sep=None, engine="python")
    except UnicodeDecodeError:
        df = pd.read_csv(path, sep=None, engine="python", encoding="latin-1")

    cols = {c.lower(): c for c in df.columns}
    tcol = cols.get("time") or cols.get("t") or cols.get("timestamp") \
        or cols.get("time (s)") or cols.get("time(s)")
        
    if tcol is None:  # Likely headerless
        df = pd.read_csv(path, header=None, sep=None, engine="python")
        if df.shape[1] < 4:
            raise ValueError(f"Too few columns in {path}")
        first = str(df.iloc[0,0])
        if re.match(r"\d{4}-\d{2}-\d{2} ", first):
            tt = pd.to_datetime(df.iloc[:,0], errors="coerce")
            ts = (tt.astype("int64")/1e9).to_numpy()
            ts -= np.nanmin(ts)
            ax, ay, az = [df.iloc[:,i].astype(float).to_numpy() for i in (1,2,3)]
        else:
            ts = df.iloc[:,0].astype(float).to_numpy()
            ts -= np.nanmin(ts)
            ax, ay, az = [df.iloc[:,i].astype(float).to_numpy() for i in (1,2,3)]
    else:
        t = df[cols[tcol]]
        if np.issubdtype(t.dtype, np.number):
            ts = t.astype(float).to_numpy()
        else:
            tt = pd.to_datetime(t, errors="coerce")
            ts = (tt.astype("int64")/1e9).to_numpy()
        ts -= np.nanmin(ts)
        
        # Guess axes
        def pick(*names):
            for n in names:
                if n in cols: return df[cols[n]].astype(float).to_numpy()
            return None
            
        ax = pick("x","ax","accelerometer x","acc x")
        ay = pick("y","ay","accelerometer y","acc y")
        az = pick("z","az","accelerometer z","acc z")
        
        if ax is None or ay is None or az is None:
            num = df.drop(columns=[cols[tcol]]).select_dtypes(include=[float,int]).to_numpy()
            if num.shape[1] < 3: raise ValueError(f"{path} requires x/y/z columns")
            ax, ay, az = num[:,0], num[:,1], num[:,2]

    # Heuristic normalization to g (handles mg, m/s^2, or g)
    mag_med = np.nanmedian(np.sqrt(ax**2 + ay**2 + az**2))
    if mag_med > 200:      # mg
        ax, ay, az = ax/1000.0, ay/1000.0, az/1000.0
    elif mag_med > 20:     # m/s²
        ax, ay, az = ax/9.80665, ay/9.80665, az/9.80665

    out = pd.DataFrame({"t": ts, "x": ax, "y": ay, "z": az}).sort_values("t").reset_index(drop=True)
    return out

def estimate_fs(t):
    dt = np.diff(t)
    dt = dt[(dt>0) & np.isfinite(dt)]
    return (1.0/np.median(dt)) if dt.size else 100.0

def detrend_movavg(y, fs, win_s=0.8):
    n = max(1, int(fs*win_s))
    ker = np.ones(n)/n
    base = np.convolve(y, ker, mode="same")
    return y - base

def step_times_from_ankle(df, prefer_axis="y"):
    t = df["t"].to_numpy()
    fs = estimate_fs(t)
    sig = df[prefer_axis].to_numpy() if prefer_axis in df.columns else np.sqrt(df["x"]**2+df["y"]**2+df["z"]**2).to_numpy()
    
    s = detrend_movavg(sig, fs, win_s=0.8)
    med = np.median(s)
    mad = np.median(np.abs(s-med)) + 1e-12
    thr = med + 1.5*mad
    
    min_dist = int(fs*0.25)
    idx = []
    last = -min_dist
    for i in range(1, len(s)-1):
        if i-last < min_dist: continue
        if s[i] > thr and s[i] > s[i-1] and s[i] > s[i+1]:
            idx.append(i); last = i
    return t[idx]

def wrist_clap_times(df_wrist, window_s=None):
    if df_wrist is None or df_wrist.empty: return np.array([])
    t = df_wrist["t"].to_numpy()
    mag = np.sqrt(df_wrist["x"]**2 + df_wrist["y"]**2 + df_wrist["z"]**2).to_numpy()
    
    # Jerk proxy
    jerk = np.zeros_like(mag)
    dt = np.diff(t)
    dm = np.abs(np.diff(mag))
    jerk[1:] = dm/(dt+1e-12)
    
    # Adaptive threshold
    med = np.median(jerk)
    mad = np.median(np.abs(jerk-med)) + 1e-12
    thr = med + 6.0*mad  # Strict threshold for large clap peaks
    
    # Local maxima
    peaks = []
    for i in range(1, len(jerk)-1):
        if jerk[i] > thr and jerk[i] > jerk[i-1] and jerk[i] > jerk[i+1]:
            peaks.append(i)
    
    ts = t[peaks]
    if window_s is not None:
        ts = ts[(ts <= t.min() + window_s) | (ts >= t.max() - window_s)]
    return ts

def merge_coincident(a, b, tol=0.120):
    """Merge time lists a and b; events within ±tol s are averaged."""
    if a.size == 0: return b
    if b.size == 0: return a
    
    all_times = np.sort(np.concatenate([a, b]))
    used = np.zeros(all_times.size, dtype=bool)
    merged = []
    for i, t in enumerate(all_times):
        if used[i]: continue
        close = np.where(np.abs(all_times - t) <= tol)[0]
        merged.append(float(np.mean(all_times[close])))
        used[close] = True
    return np.array(merged)

def cut_df(df, t0, t1):
    m = (df["t"] >= t0) & (df["t"] <= t1)
    out = df.loc[m].copy()
    out["t"] = out["t"] - t0
    return out.reset_index(drop=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True, help="ax6_map.json (LA/RA/LW/RW -> CSV)")
    ap.add_argument("--outroot", required=True, help="Root folder for clips")
    ap.add_argument("--labels", default="", help="Comma-separated clip names")
    ap.add_argument("--min_clip_s", type=float, default=15.0, help="Discard segments shorter than this")
    args = ap.parse_args()

    mapping = json.loads(Path(args.map).read_text(encoding="utf-8"))
    outroot = Path(args.outroot)
    outroot.mkdir(parents=True, exist_ok=True)

    LA = load_ax6_csv_headerflex(Path(mapping.get("LA"))) if mapping.get("LA") else None
    RA = load_ax6_csv_headerflex(Path(mapping.get("RA"))) if mapping.get("RA") else None
    LW = load_ax6_csv_headerflex(Path(mapping.get("LW"))) if mapping.get("LW") else None
    RW = load_ax6_csv_headerflex(Path(mapping.get("RW"))) if mapping.get("RW") else None

    # Detect claps
    cl_l = wrist_clap_times(LW) if LW is not None else np.array([])
    cl_r = wrist_clap_times(RW) if RW is not None else np.array([])
    claps = merge_coincident(cl_l, cl_r, tol=0.12)
    claps = np.sort(claps)

    if claps.size < 2 or claps.size % 2 == 1:
        print(f"Warning: unusual number of claps ({claps.size}). Forming consecutive pairs.")

    # Form pairs: (0,1), (2,3), ...
    pairs = []
    for i in range(0, claps.size - 1, 2):
        t0, t1 = float(claps[i]), float(claps[i+1])
        if t1 - t0 >= args.min_clip_s:
            pairs.append((t0, t1))

    labels = [s.strip() for s in args.labels.split(",") if s.strip()]
    if labels and len(labels) != len(pairs):
        print(f"Warning: {len(labels)} labels provided for {len(pairs)} segments.")

    rows = []
    for idx, (t0, t1) in enumerate(pairs, start=1):
        name = labels[idx-1] if idx-1 < len(labels) else f"clip_{idx:02d}"
        clip_dir = outroot / name
        (clip_dir/"out").mkdir(parents=True, exist_ok=True)

        # Cut and save sensor data
        if LA is not None:
            cut = cut_df(LA, t0, t1)
            cut.to_csv(clip_dir/"out"/"left_ankle.csv", index=False)
            steps = step_times_from_ankle(cut, prefer_axis="y")
        else:
            steps = np.array([])
            
        if RA is not None:
            cut_df(RA, t0, t1).to_csv(clip_dir/"out"/"right_ankle.csv", index=False)
        if LW is not None:
            cut_df(LW, t0, t1).to_csv(clip_dir/"out"/"left_wrist.csv", index=False)
        if RW is not None:
            cut_df(RW, t0, t1).to_csv(clip_dir/"out"/"right_wrist.csv", index=False)

        # Generate step_report.json
        (clip_dir/"out"/"step_report.json").write_text(
            json.dumps({"step_timestamps": (steps).tolist()}), encoding="utf-8"
        )

        rows.append({
            "clip": name,
            "t_start_s": round(t0, 3),
            "t_end_s": round(t1, 3),
            "duration_s": round(t1 - t0, 3),
            "outdir": str(clip_dir)
        })

    idx_df = pd.DataFrame(rows)
    idx_df.to_csv(outroot/"clips_index.csv", index=False)
    print(f"Done: {len(rows)} clips created. Index saved to {outroot/'clips_index.csv'}")

if __name__ == "__main__":
    main()