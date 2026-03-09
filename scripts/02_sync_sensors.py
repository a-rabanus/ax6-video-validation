import pandas as pd
import numpy as np
from pathlib import Path
import json

# --- CONFIGURATION ---
# Enter your noted jump times from the video here
MANUAL_SYNC_TIMES = {
    "subject_1": 20.8,
    "subject_2": 13.3
}

def load_clean_ax6(csv_path):
    """
    Robustly loads AX6 CSV.
    If timestamp parsing fails, time is reconstructed based on frequency.
    """
    try:
        # 1. Read without header
        df = pd.read_csv(csv_path, header=None)
        
        # Map columns (Columns 1, 2, 3 are X, Y, Z)
        raw_time = df.iloc[:, 0]
        acc = df.iloc[:, 1:4].values.astype(float)

        # 2. Attempt: Parse timestamps
        # Using 'coerce' so errors result in NaT instead of crashing
        t_series = pd.to_datetime(raw_time, errors='coerce')
        
        # Check if parsing was successful
        valid_times = t_series.dropna()
        if len(valid_times) < len(df) * 0.9: # If >10% fail
            print(f"  WARNING: Broken timestamps in {csv_path.name}. Using fallback...")
            use_fallback = True
        else:
            # Calculate Unix timestamp
            t = t_series.values.astype(np.int64) / 1e9
            
            # Check duration (Sanity Check)
            duration = t[-1] - t[0]
            # If duration is impossibly short (e.g., < 60s for > 10,000 rows)
            if duration < 60 and len(df) > 10000:
                print(f"  ERROR DETECTED: Duration {duration:.2f}s is illogical for {len(df)} rows.")
                use_fallback = True
            else:
                use_fallback = False

        # 3. Fallback: Reconstruct timeline (Index-based)
        if use_fallback:
            print("  -> Reconstructing timeline based on 200Hz frequency...")
            # Data showed 0.005s steps -> 200 Hz
            FREQ = 200.0 
            n_samples = len(df)
            t = np.arange(n_samples) / FREQ
        else:
            # Normalize time if using real timestamps to keep numbers manageable
            pass

        # 4. Unit Check (g vs m/s²)
        valid_mask = ~np.isnan(acc).any(axis=1)
        if np.sum(valid_mask) > 0:
            mag = np.linalg.norm(acc[valid_mask], axis=1)
            median_mag = np.median(mag)
            
            # If average is ~1.0 -> likely in 'g', so convert to m/s²
            if 0.5 < median_mag < 1.5: 
                acc *= 9.81
        
        return t, acc

    except Exception as e:
        print(f"Error loading {csv_path}: {e}")
        return None, None

def find_jump_spike(t, acc):
    """Finds the jump event using maximum jerk."""
    valid = ~np.isnan(acc).any(axis=1)
    acc_clean = acc[valid]
    t_clean = t[valid]
    
    if len(acc_clean) == 0: return 0.0

    mag = np.linalg.norm(acc_clean, axis=1)
    # Jerk = change in acceleration
    jerk = np.diff(mag, prepend=mag[0])
    
    # Index of the largest jerk
    jump_idx = np.argmax(np.abs(jerk))
    return t_clean[jump_idx]

def sync_subject(subj_raw_path, subj_processed_path, video_jump_time_sec):
    print(f"\nSynchronizing: {subj_raw_path.name}")
    print(f"  -> Video jump time: {video_jump_time_sec}s")
    
    aligned_data = {}
    sensors = ["LW", "RW", "LA", "RA"]
    
    for loc in sensors:
        files = [f for f in subj_raw_path.iterdir() if loc.lower() in f.name.lower() and f.suffix.lower() == '.csv']
        if not files:
            continue
            
        t, acc = load_clean_ax6(files[0])
        if t is None: continue
            
        # 1. Find jump in sensor
        sensor_jump_time = find_jump_spike(t, acc)
        print(f"    [{loc}] Sensor peak at t={sensor_jump_time:.2f}s")
        
        # 2. Align data
        t_aligned = (t - sensor_jump_time) + video_jump_time_sec
        
        # 3. Save aligned CSV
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
        # Save metadata
        with open(subj_processed_path / "sync_meta.json", "w") as f:
            json.dump({"video_jump": video_jump_time_sec}, f)
        print(f"  Success! Aligned data saved.")

def main():
    raw_root = Path("data/raw")
    proc_root = Path("data/processed")
    proc_root.mkdir(parents=True, exist_ok=True)
    
    for subj_name, vid_time in MANUAL_SYNC_TIMES.items():
        raw_path = raw_root / subj_name
        if not raw_path.exists(): continue
            
        proc_path = proc_root / subj_name
        proc_path.mkdir(parents=True, exist_ok=True)
        
        sync_subject(raw_path, proc_path, vid_time)

if __name__ == "__main__":
    main()