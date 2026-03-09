import pandas as pd
import numpy as np
from pathlib import Path
import json
from scipy.signal import find_peaks
from sklearn.linear_model import RANSACRegressor

# --- CONFIG ---
# Search for many peaks in the sensor to ensure the correct ones are included
PEAK_HEIGHT_STD = 2.5   
MIN_DIST_SEC = 2.0      

def load_clean_ax6(csv_path):
    """Proven loader code for AX6 CSV files."""
    try:
        df = pd.read_csv(csv_path, header=None, nrows=5)
        if isinstance(df.iloc[0, 1], str): 
            df = pd.read_csv(csv_path, header=0)
        else: 
            df = pd.read_csv(csv_path, header=None)
        
        raw_time = df.iloc[:, 0]
        acc = df.iloc[:, 1:4].values.astype(float)
        
        t_series = pd.to_datetime(raw_time, errors='coerce')
        valid_times = t_series.dropna()
        if len(valid_times) < len(df) * 0.9:
            t = np.arange(len(df)) / 200.0
        else:
            t = t_series.values.astype(np.int64) / 1e9
            if (t[-1]-t[0]) < 60 and len(df) > 10000: 
                t = np.arange(len(df)) / 200.0
            
        valid_mask = ~np.isnan(acc).any(axis=1)
        if np.sum(valid_mask) > 0:
            mag = np.linalg.norm(acc[valid_mask], axis=1)
            if 0.5 < np.median(mag) < 1.5: 
                acc *= 9.81
        return t, acc
    except Exception: 
        return None, None

def get_peaks(t, signal, fps, label="Signal"):
    """Detects peaks in a signal based on median + std threshold."""
    y = np.abs(np.diff(signal, prepend=signal[0]))
    thresh = np.median(y) + PEAK_HEIGHT_STD * np.std(y)
    dist = int(MIN_DIST_SEC * fps)
    peaks_idx, _ = find_peaks(y, height=thresh, distance=dist)
    return t[peaks_idx]

def robust_match(vid_peaks, sens_peaks):
    """
    Attempts to find video peaks within the sensor peak list.
    Model assumption: t_vid = scale * t_sens + offset (scale ~ 1.0).
    """
    # Offset Calculation:
    # We calculate offset = t_vid[i] - t_sens[j] for all combinations.
    # The 'correct' offset will appear most frequently.
    offsets = []
    for v in vid_peaks:
        for s in sens_peaks:
            offsets.append(v - s)
            
    offsets = np.array(offsets)
    if offsets.size == 0:
        return None, None, 0
    
    # Histogram analysis (Bin size = 0.5 seconds tolerance)
    hist, edges = np.histogram(offsets, bins=int((offsets.max() - offsets.min()) / 0.5) + 1)
    best_bin_idx = np.argmax(hist)
    best_offset_rough = (edges[best_bin_idx] + edges[best_bin_idx+1]) / 2
    
    # Filter pairs that match this rough offset
    matched_sens = []
    matched_vid = []
    tolerance = 2.0 # seconds
    
    for v in vid_peaks:
        # Find sensor peak closest to (v - rough_offset)
        target_s = v - best_offset_rough
        idx = (np.abs(sens_peaks - target_s)).argmin()
        closest_s = sens_peaks[idx]
        
        if abs(closest_s - target_s) < tolerance:
            matched_sens.append(closest_s)
            matched_vid.append(v)
            
    matched_sens = np.array(matched_sens).reshape(-1, 1)
    matched_vid = np.array(matched_vid)
    
    if len(matched_vid) < 3:
        print(f"    Error: Too few matches found ({len(matched_vid)}). Histogram matching failed.")
        return None, None, 0
    
    # Fine-tuning using RANSAC linear regression
    ransac = RANSACRegressor()
    ransac.fit(matched_sens, matched_vid)
    
    scale = ransac.estimator_.coef_[0]
    offset = ransac.estimator_.intercept_
    
    # Sanity Check: Scale must be near 1.0 (drift/frequency variation tolerance)
    if not (0.9 < scale < 1.1):
        print(f"    Error: Invalid scale ({scale:.4f}). Sync discarded.")
        return None, None, 0
        
    return scale, offset, len(matched_vid)

def sync_subject_robust(subj_raw_path, subj_processed_path):
    print(f"\n--- Robust Sync: {subj_raw_path.name} ---")
    
    # 1. Load Video Peaks
    gt_path = subj_processed_path / "ground_truth_3d.csv"
    if not gt_path.exists(): 
        return
    df_gt = pd.read_csv(gt_path)
    t_vid = df_gt['time'].values
    cols = [c for c in ['j27_y', 'j28_y'] if c in df_gt.columns]
    y_vid = df_gt[cols].mean(axis=1).values
    fps_vid = 1.0 / np.mean(np.diff(t_vid[:100]))
    
    vid_peaks = get_peaks(t_vid, y_vid, fps_vid)
    print(f"  VIDEO: {len(vid_peaks)} jumps detected.")

    sensors = ["LW", "RW", "LA", "RA"]
    aligned_data = {}
    
    for loc in sensors:
        files = [f for f in subj_raw_path.iterdir() if loc.lower() in f.name.lower() and f.suffix.lower() == '.csv']
        if not files: 
            continue
        
        t_sens, acc = load_clean_ax6(files[0])
        if t_sens is None: 
            continue
        
        # 2. Detect Sensor Peaks
        fps_sens = 200.0
        mag = np.linalg.norm(acc, axis=1)
        sens_peaks = get_peaks(t_sens, mag, fps_sens)
        
        print(f"  [{loc}] {len(sens_peaks)} sensor peaks -> Attempting robust matching...")
        
        # 3. Robust Matching
        scale, offset, n_matches = robust_match(vid_peaks, sens_peaks)
        
        if scale is None:
            print(f"    ERROR: Could not find synchronization.")
            continue
            
        print(f"    OK! {n_matches} matches found.")
        print(f"    Scale={scale:.6f} | Offset={offset:.2f}s")
        
        # 4. Save Aligned Data
        t_aligned = t_sens * scale + offset
        df_out = pd.DataFrame(acc, columns=["x", "y", "z"])
        df_out["t"] = t_aligned
        df_out = df_out[["t", "x", "y", "z"]]
        
        name_map = {
            "LW": "left_wrist_aligned.csv", "RW": "right_wrist_aligned.csv",
            "LA": "left_ankle_aligned.csv", "RA": "right_ankle_aligned.csv"
        }
        df_out.to_csv(subj_processed_path / name_map[loc], index=False)
        aligned_data[loc] = True
        
    if aligned_data:
        with open(subj_processed_path / "sync_meta.json", "w") as f:
            json.dump({"method": "robust_histogram", "scale": scale}, f)

def main():
    raw_root = Path("data/raw")
    proc_root = Path("data/processed")
    for subj in raw_root.iterdir():
        if subj.is_dir():
            proc = proc_root / subj.name
            if proc.exists(): 
                sync_subject_robust(subj, proc)

if __name__ == "__main__":
    main()