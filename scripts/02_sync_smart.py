import pandas as pd
import numpy as np
from pathlib import Path
import json

# --- CONFIGURATION ---
# Jump time in the VIDEO (in seconds)
VIDEO_JUMP_TIMES = {
    "subject_1": 20.8,
    "subject_2": 13.3
}

# Window to search for the jump in the SENSORS (relative to recording start)
SEARCH_WINDOW_START = 0
SEARCH_WINDOW_END = 60 

def load_clean_ax6(csv_path):
    """Robust loader for AX6 sensor data."""
    try:
        # Header detection
        df = pd.read_csv(csv_path, header=None, nrows=5)
        has_header = isinstance(df.iloc[0, 1], str)
        
        if has_header:
            df = pd.read_csv(csv_path, header=0)
        else:
            df = pd.read_csv(csv_path, header=None)

        raw_time = df.iloc[:, 0]
        acc = df.iloc[:, 1:4].values.astype(float)

        # Time parsing
        t_series = pd.to_datetime(raw_time, errors='coerce')
        valid_times = t_series.dropna()

        # Fallback logic: reconstruct frequency
        if len(valid_times) < len(df) * 0.9:
            FREQ = 200.0 
            t = np.arange(len(df)) / FREQ
        else:
            t = t_series.values.astype(np.int64) / 1e9
            if (t[-1] - t[0]) < 60 and len(df) > 10000:
                 t = np.arange(len(df)) / 200.0

        # Unit Check (g -> m/s²)
        valid_mask = ~np.isnan(acc).any(axis=1)
        if np.sum(valid_mask) > 0:
            mag = np.linalg.norm(acc[valid_mask], axis=1)
            if 0.5 < np.median(mag) < 1.5: 
                acc *= 9.81
            
        return t, acc
    except Exception as e:
        print(f"Error in {csv_path.name}: {e}")
        return None, None

def find_peak_in_window(t, acc, start_sec, end_sec):
    """Searches for the jerk peak ONLY within the specified time window."""
    # 1. Make time relative to start for searching
    t_rel = t - t[0]
    
    # 2. Mask for the window
    mask = (t_rel >= start_sec) & (t_rel <= end_sec)
    
    if not np.any(mask):
        print("  WARNING: Search window empty! File too short?")
        mask = np.ones(len(t), dtype=bool)

    acc_window = acc[mask]
    t_window = t[mask]
    
    if len(acc_window) == 0: return 0.0

    # 3. Calculate magnitude & Jerk
    mag = np.linalg.norm(acc_window, axis=1)
    jerk = np.diff(mag, prepend=mag[0])
    
    # 4. Find maximum jerk in the window
    local_idx = np.argmax(np.abs(jerk))
    return t_window[local_idx]

def sync_subject(subj_raw_path, subj_processed_path, video_jump_time):
    print(f"\n--- Smart Sync: {subj_raw_path.name} ---")
    print(f"  Target (Video): {video_jump_time}s")
    print(f"  Searching sensor peak in the first {SEARCH_WINDOW_END} seconds...")
    
    aligned_data = {}
    sensors = ["LW", "RW", "LA", "RA"]
    
    for loc in sensors:
        files = [f for f in subj_raw_path.iterdir() if loc.lower() in f.name.lower() and f.suffix.lower() == '.csv']
        if not files: continue
            
        t, acc = load_clean_ax6(files[0])
        if t is None: continue
            
        # The Trick: Only search within the specified window
        sensor_jump_time = find_peak_in_window(t, acc, SEARCH_WINDOW_START, SEARCH_WINDOW_END)
        
        t_rel_found = sensor_jump_time - t[0]
        print(f"    [{loc}] Peak found at second {t_rel_found:.2f} of recording")
        
        # Align
        t_aligned = (t - sensor_jump_time) + video_jump_time
        
        # Save
        df_out = pd.DataFrame(acc, columns=["x", "y", "z"])
        df_out["t"] = t_aligned
        df_out = df_out[["t", "x", "y", "z"]]
        
        name_map = {
            "LW": "left_wrist_aligned.csv", "RW": "right_wrist_aligned.csv",
            "LA": "left_ankle_aligned.csv", "RA": "right_ankle_aligned.csv"
        }
        out_path = subj_processed_path / name_map[loc]
        df_out.to_csv(out_path, index=False)
        aligned_data[loc] = True

    if aligned_data:
        meta = {"sync_method": "smart_window", "video_jump": video_jump_time}
        with open(subj_processed_path / "sync_meta.json", "w") as f:
            json.dump(meta, f)

def main():
    raw_root = Path("data/raw")
    proc_root = Path("data/processed")
    proc_root.mkdir(parents=True, exist_ok=True)
    
    for subj_name, vid_time in VIDEO_JUMP_TIMES.items():
        raw_path = raw_root / subj_name
        if not raw_path.exists(): continue
        
        proc_path = proc_root / subj_name
        proc_path.mkdir(parents=True, exist_ok=True)
        
        sync_subject(raw_path, proc_path, vid_time)

if __name__ == "__main__":
    main()