import pandas as pd
import numpy as np
from pathlib import Path
import concurrent.futures
import os

# MediaPipe Target Bases
# Rows correspond to target X, Y, Z. Columns correspond to local X, Y, Z.
TARGET_BASIS_RIGHT = np.array([
    [0, 1, 0],
    [1, 0, 0],
    [0, 0, -1]
])

TARGET_BASIS_LEFT = np.array([
    [0, -1, 0],
    [1, 0, 0],
    [0, 0, -1]
])

def extract_calibration_window(dfs: dict, fps: float, subj_id: str, duration_sec: int = 5) -> dict:
    """
    Finds the 5-second window where total variance across all IMUs is minimized based on shared time.
    
    Args:
        dfs (dict): Dictionary mapping location to IMU DataFrame.
        fps (float): Sampling rate.
        subj_id (str): Subject identifier for tracing logs.
        duration_sec (int): Length of the static window.
        
    Returns:
        dict: Mapping of location to a tuple of (start_idx, end_idx) for that specific DataFrame.
    """
    print(f"[DEBUG] [PID:{os.getpid()}] [{subj_id}] Extracting optimal calibration window based on shared time ('t' column).")
    
    t_min = max(df['t'].min() for df in dfs.values())
    t_max = min(df['t'].max() for df in dfs.values())
    
    t_common = np.arange(t_min, t_max, 1.0 / fps)
    total_variance = np.zeros_like(t_common)
    
    for loc, df in dfs.items():
        acc = df[['acc_x', 'acc_y', 'acc_z']].values
        mag = np.linalg.norm(acc, axis=1)
        var = pd.Series(mag).rolling(window=int(fps), center=True).var().fillna(np.inf).values
        
        var_interp = np.interp(t_common, df['t'].values, var)
        total_variance += var_interp
        
    block_size = int(fps * duration_sec)
    if len(total_variance) < block_size:
        raise ValueError(f"[{subj_id}] Overlapping time across all sensors is shorter than the requested calibration duration.")
        
    rolling_total_var = pd.Series(total_variance).rolling(window=block_size, center=True).mean().fillna(np.inf)
    best_center_idx = np.argmin(rolling_total_var.values)
    t_best_center = t_common[best_center_idx]
    
    print(f"[DEBUG] [PID:{os.getpid()}] [{subj_id}] Best calibration center time: {t_best_center:.3f}s")
    
    indices = {}
    t_start_calib = t_best_center - (duration_sec / 2.0)
    t_end_calib = t_best_center + (duration_sec / 2.0)
    
    for loc, df in dfs.items():
        t_vals = df['t'].values
        start_idx = np.searchsorted(t_vals, t_start_calib)
        end_idx = np.searchsorted(t_vals, t_end_calib)
        indices[loc] = (start_idx, end_idx)
        print(f"[DEBUG] [PID:{os.getpid()}] [{subj_id}] {loc} mapped to index window: {start_idx} -> {end_idx}")
        
    return indices

def compute_calibration_matrix(acc_calib: np.ndarray, loc: str, subj_id: str) -> tuple:
    """
    Constructs the static basis transformation matrix from local to MediaPipe coordinates.
    
    Args:
        acc_calib (np.ndarray): Nx3 array of raw acceleration data during calibration window.
        loc (str): Sensor location ('left_wrist', 'right_ankle', etc.).
        subj_id (str): Subject identifier for tracing logs.
        
    Returns:
        tuple: (3x3 transformation matrix, boolean indicating if sensor was flipped).
    """
    print(f"[DEBUG] [PID:{os.getpid()}] [{subj_id}] Computing calibration matrix for {loc}.")
    
    mean_acc = np.mean(acc_calib, axis=0)
    u_X = mean_acc / np.linalg.norm(mean_acc)
    
    flipped = False
    if u_X[0] < 0:
        print(f"[DEBUG] [PID:{os.getpid()}] [{subj_id}] Sensor {loc} detected as flipped (X-axis inverted). Correcting.")
        flipped = True
        u_X[0] *= -1
        u_X[2] *= -1

    v_Z = np.array([0, 0, 1])
    
    u_Y = np.cross(u_X, v_Z)
    u_Y_norm = np.linalg.norm(u_Y)
    if u_Y_norm < 1e-6:
        print(f"[DEBUG] [PID:{os.getpid()}] [{subj_id}] WARNING: {loc} normal vector collinear with Z. Using fallback Y.")
        u_Y = np.array([0, 1, 0])
    else:
        u_Y = u_Y / u_Y_norm
        
    u_Z = np.cross(u_X, u_Y)
    u_Z = u_Z / np.linalg.norm(u_Z)
    
    R_imu = np.column_stack((u_X, u_Y, u_Z))
    
    R_target = TARGET_BASIS_LEFT if "left" in loc else TARGET_BASIS_RIGHT
    R_calib = R_target @ R_imu.T
    
    print(f"[DEBUG] [PID:{os.getpid()}] [{subj_id}] R_calib computed for {loc}:\n{R_calib}")
    return R_calib, flipped

def process_subject(subject_dir: Path):
    """
    Reads IMU files, computes transformations, and saves standardized outputs.
    Execution isolated for parallel processing.
    """
    subj_id = subject_dir.name
    print(f"\n[DEBUG] [PID:{os.getpid()}] [{subj_id}] Processing subject directory.")
    csv_files = list(subject_dir.glob("*_aligned.csv"))
    imu_files = {f.stem.replace('_aligned', ''): f for f in csv_files if "video" not in f.name}
    
    if len(imu_files) != 4:
        print(f"[DEBUG] [PID:{os.getpid()}] [{subj_id}] Missing sensors. Found {len(imu_files)}/4. Skipping.")
        return

    dfs = {}
    fps = 200.0
    for loc, path in imu_files.items():
        print(f"[DEBUG] [PID:{os.getpid()}] [{subj_id}] Loading {loc} from {path.name}")
        df = pd.read_csv(path)
        dfs[loc] = df
        
        if len(df) > 1:
            fps = 1.0 / np.mean(np.diff(df['t'].values[:100]))
            
    try:
        window_indices = extract_calibration_window(dfs, fps, subj_id)
    except ValueError as e:
        print(f"[ERROR] [PID:{os.getpid()}] [{subj_id}] Extraction failed: {e}")
        return
    
    for loc, df in dfs.items():
        start_idx, end_idx = window_indices[loc]
        
        acc_calib = df.iloc[start_idx:end_idx][['acc_x', 'acc_y', 'acc_z']].values
        R_calib, flipped = compute_calibration_matrix(acc_calib, loc, subj_id)
        
        acc = df[['acc_x', 'acc_y', 'acc_z']].values
        gyr = df[['gyr_x', 'gyr_y', 'gyr_z']].values
        
        if flipped:
            acc[:, 0] *= -1
            acc[:, 2] *= -1
            gyr[:, 0] *= -1
            gyr[:, 2] *= -1
            
        acc_transformed = (R_calib @ acc.T).T
        gyr_transformed = (R_calib @ gyr.T).T
        
        df[['acc_x', 'acc_y', 'acc_z']] = acc_transformed
        df[['gyr_x', 'gyr_y', 'gyr_z']] = gyr_transformed
        
        out_path = subject_dir / f"{loc}_mp_spatial.csv"
        df.to_csv(out_path, index=False)
        print(f"[DEBUG] [PID:{os.getpid()}] [{subj_id}] Saved transformed data to {out_path.name}")

if __name__ == "__main__":
    processed_root = Path("./data/processed")
    if not processed_root.exists():
        print("[DEBUG] [MAIN] Directory data/processed not found. Aborting.")
        exit(1)
        
    subject_dirs = [d for d in processed_root.iterdir() if d.is_dir()]
    print(f"[DEBUG] [MAIN] Found {len(subject_dirs)} subject directories. Dispatching to ProcessPoolExecutor.")
    
    MAX_CORES = 10
    
    with concurrent.futures.ProcessPoolExecutor(max_workers=MAX_CORES) as executor:
        futures = {executor.submit(process_subject, subj): subj for subj in subject_dirs}
        
        for future in concurrent.futures.as_completed(futures):
            subj = futures[future]
            try:
                future.result()
                print(f"[DEBUG] [MAIN] Completed: {subj.name}")
            except Exception as exc:
                print(f"[ERROR] [MAIN] Subject {subj.name} generated an exception: {exc}")
