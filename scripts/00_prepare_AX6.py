"""
Loads raw AX6 CSV files, converts them into a standardized joint format
(t, x, y, z), detects step timestamps from ankle signals, and optionally
crops the recording to the interval between start and end claps using wrist data.
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd

def load_ax6_csv(path: Path):
    import pandas as pd, numpy as np, re
    # 1) Attempt: Is a header present?
    try:
        df = pd.read_csv(path, sep=None, engine="python")
    except UnicodeDecodeError:
        df = pd.read_csv(path, sep=None, engine="python", encoding="latin-1")

    cols = {c.lower(): c for c in df.columns}
    tcol = cols.get("time") or cols.get("t") or cols.get("timestamp") \
        or cols.get("time (s)") or cols.get("time(s)")
    if tcol:
        t = df[tcol]
        if not np.issubdtype(t.dtype, np.number):
            t = pd.to_datetime(t, errors="coerce").astype("int64")/1e9
        ts = t.to_numpy().astype(float)
        ts -= np.nanmin(ts)
        # Guessing axes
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
    else:
        # 2) Headerless: first column is time string, followed by ax, ay, az, (gx, gy, gz)
        df = pd.read_csv(path, header=None, sep=None, engine="python")
        if df.shape[1] < 4:
            raise ValueError(f"CSV {path} has too few columns")
        first = str(df.iloc[0,0])
        if not re.match(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}", first):
            # Fallback: first column is time in seconds
            ts = df.iloc[:,0].astype(float).to_numpy()
            ts -= np.nanmin(ts)
            ax, ay, az = df.iloc[:,1].astype(float).to_numpy(), df.iloc[:,2].astype(float).to_numpy(), df.iloc[:,3].astype(float).to_numpy()
        else:
            tt = pd.to_datetime(df.iloc[:,0], errors="coerce")
            ts = (tt.astype("int64")/1e9).to_numpy()
            ts -= np.nanmin(ts)
            ax, ay, az = df.iloc[:,1].astype(float).to_numpy(), df.iloc[:,2].astype(float).to_numpy(), df.iloc[:,3].astype(float).to_numpy()

    # Units heuristic → normalize to g
    mag_med = np.nanmedian(np.sqrt(ax**2 + ay**2 + az**2))
    if mag_med > 200:          # mg → g
        ax, ay, az = ax/1000.0, ay/1000.0, az/1000.0
    elif mag_med > 20:         # m/s² → g
        ax, ay, az = ax/9.80665, ay/9.80665, az/9.80665

    out = pd.DataFrame({"t": ts, "x": ax, "y": ay, "z": az}).sort_values("t").reset_index(drop=True)
    return out

def save_joint_csv(df: pd.DataFrame, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

def estimate_fs(t):
    dt = np.diff(t)
    dt = dt[np.isfinite(dt) & (dt>0)]
    return (1.0 / np.median(dt)) if dt.size else 100.0

def detrend_movavg(y, fs, win_s=1.0):
    n = max(1, int(fs*win_s))
    ker = np.ones(n)/n
    base = np.convolve(y, ker, mode="same")
    return y - base

def step_times_from_ankle(df, prefer_axis="y"):
    """
    Simple step detection on the ankle:
    1) use vertical axis (or magnitude), 
    2) remove gravity via moving average,
    3) dynamic threshold + minimum distance.
    """
    t = df["t"].to_numpy()
    fs = estimate_fs(t)

    # Select signal
    if prefer_axis in df.columns:
        sig = df[prefer_axis].to_numpy()
    else:
        sig = np.sqrt(df["x"]**2 + df["y"]**2 + df["z"]**2).to_numpy()

    # De-gravitation
    s = detrend_movavg(sig, fs, win_s=0.8)

    # Dynamic threshold (MAD)
    med = np.median(s)
    mad = np.median(np.abs(s - med)) + 1e-12
    thr = med + 1.5*mad

    # Find peaks (without scipy): simple local maxima search with minimum distance
    min_dist = int(fs*0.25)  # ≥250 ms
    idx = []
    last = -min_dist
    for i in range(1, len(s)-1):
        if i - last < min_dist: 
            continue
        if s[i] > thr and s[i] > s[i-1] and s[i] > s[i+1]:
            idx.append(i); last = i

    return t[idx]

def auto_clap_crop(step_ts, wrist_df_L=None, wrist_df_R=None, window_s=5.0, coinc_ms=120):
    import numpy as np
    if wrist_df_L is None and wrist_df_R is None or step_ts.size == 0:
        return step_ts

    def jerk_times(df):
        t = df["t"].to_numpy()
        mag = np.sqrt(df["x"]**2 + df["y"]**2 + df["z"]**2).to_numpy()
        v = np.zeros_like(mag); dt = np.diff(t); dm = np.abs(np.diff(mag))
        v[1:] = dm / (dt + 1e-12)
        return t, v

    def best_peak_time(t, v, start=True):
        if start:
            m = t <= (t.min() + window_s)
        else:
            m = t >= (t.max() - window_s)
        if not np.any(m): return None
        i = np.argmax(v * m)
        return float(t[i])

    # Candidates per wrist
    cand = []
    for df in (wrist_df_L, wrist_df_R):
        if df is None or df.empty: 
            cand.append((None,None)); continue
        t, v = jerk_times(df)
        cand.append((best_peak_time(t,v,True), best_peak_time(t,v,False)))

    (L0, L1), (R0, R1) = (cand[0], cand[1]) if len(cand)==2 else (cand[0], (None,None))
    def coincide(a,b):
        if a is None or b is None: return None
        return abs(a-b) <= (coinc_ms/1000.0)

   # Start/End: if both wrists coincide → average, else take whichever is available
    if coincide(L0,R0): t_start = 0.5*(L0+R0)
    else: t_start = L0 if (L0 is not None) else R0

    if coincide(L1,R1): t_end = 0.5*(L1+R1)
    else: t_end = L1 if (L1 is not None) else R1

    # Plausibility check
    if t_start is None or t_end is None or not np.isfinite(t_start) or not np.isfinite(t_end) or t_end <= t_start:
        return step_ts  # crop nothing

    return step_ts[(step_ts >= t_start) & (step_ts <= t_end)]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True, help="Path to ax6_map.json (LA/RA/LW/RW → CSV)")
    ap.add_argument("--outdir", default="out", help="Target folder (default: out)")
    ap.add_argument("--auto_claps", action="store_true", help="Crop to Clap window per wrist")
    args = ap.parse_args()

    mapping = json.loads(Path(args.map).read_text())
    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)

    # Load & standardize CSV files
    df_LA = load_ax6_csv(Path(mapping["LA"])) if "LA" in mapping else None
    df_RA = load_ax6_csv(Path(mapping["RA"])) if "RA" in mapping else None
    df_LW = load_ax6_csv(Path(mapping["LW"])) if "LW" in mapping else None
    df_RW = load_ax6_csv(Path(mapping["RW"])) if "RW" in mapping else None

    if df_LA is None and df_RA is None:
        raise SystemExit("Error: At least one ankle CSV (LA or RA) is required.")

    # Save in expected format
    if df_LA is not None: save_joint_csv(df_LA, outdir/"left_ankle.csv")
    if df_RA is not None: save_joint_csv(df_RA, outdir/"right_ankle.csv")
    if df_LW is not None: save_joint_csv(df_LW, outdir/"left_wrist.csv")
    if df_RW is not None: save_joint_csv(df_RW, outdir/"right_wrist.csv")

    # Step times from ankle (preferred left, otherwise right)
    dfA = df_LA if df_LA is not None else df_RA
    steps = step_times_from_ankle(dfA, prefer_axis="y")

    # Optional crop to Clap window
    if args.auto_claps:
        steps = auto_clap_crop(steps, df_LW, df_RW)

    # Save as step_report.json
    step_report = {"step_timestamps": steps.tolist()}
    (outdir/"step_report.json").write_text(json.dumps(step_report), encoding="utf-8")

    print(f"Success → Data saved to {outdir} (including step_report.json)")

if __name__ == "__main__":
    main()