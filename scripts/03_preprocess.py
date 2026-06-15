import pandas as pd
import numpy as np
from pathlib import Path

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

def extract_calibration_window(dfs: dict, fps: float, duration_sec: int = 5) -> dict:
    """
    Finds the 5-second window where total variance across all IMUs is minimized based on shared time.
    
    Args:
        dfs (dict): Dictionary mapping location to IMU DataFrame.
        fps (float): Sampling rate.
        duration_sec (int): Length of the static window.
        
    Returns:
        dict: Mapping of location to a tuple of (start_idx, end_idx) for that specific DataFrame.
    """
    print("[DEBUG] Extracting optimal calibration window based on shared time ('t' column).")
    
    # 1. Find the overlapping time range where all sensors have data
    t_min = max(df['t'].min() for df in dfs.values())
    t_max = min(df['t'].max() for df in dfs.values())
    
    # 2. Create a common time grid to evaluate total variance
    t_common = np.arange(t_min, t_max, 1.0 / fps)
    total_variance = np.zeros_like(t_common)
    
    for loc, df in dfs.items():
        acc = df[['acc_x', 'acc_y', 'acc_z']].values
        mag = np.linalg.norm(acc, axis=1)
        # Compute 1-second rolling variance for this sensor
        var = pd.Series(mag).rolling(window=int(fps), center=True).var().fillna(np.inf).values
        
        # Interpolate this sensor's variance onto the shared time grid
        var_interp = np.interp(t_common, df['t'].values, var)
        total_variance += var_interp
        
    # 3. Find the center of the 5-second block with the lowest combined variance
    block_size = int(fps * duration_sec)
    if len(total_variance) < block_size:
        raise ValueError("The overlapping time across all sensors is shorter than the requested calibration duration.")
        
    rolling_total_var = pd.Series(total_variance).rolling(window=block_size, center=True).mean().fillna(np.inf)
    best_center_idx = np.argmin(rolling_total_var.values)
    t_best_center = t_common[best_center_idx]
    
    print(f"[DEBUG] Best calibration center time: {t_best_center:.3f}s")
    
    # 4. Map this optimal time window back to the specific row indices for each dataframe
    indices = {}
    t_start_calib = t_best_center - (duration_sec / 2.0)
    t_end_calib = t_best_center + (duration_sec / 2.0)
    
    for loc, df in dfs.items():
        t_vals = df['t'].values
        start_idx = np.searchsorted(t_vals, t_start_calib)
        end_idx = np.searchsorted(t_vals, t_end_calib)
        indices[loc] = (start_idx, end_idx)
        print(f"[DEBUG] {loc} mapped to index window: {start_idx} -> {end_idx}")
        
    return indices

def compute_calibration_matrix(acc_calib: np.ndarray, loc: str) -> tuple:
    """
    Constructs the static basis transformation matrix from local to MediaPipe coordinates.
    
    Args:
        acc_calib (np.ndarray): Nx3 array of raw acceleration data during calibration window.
        loc (str): Sensor location ('left_wrist', 'right_ankle', etc.).
        
    Returns:
        tuple: (3x3 transformation matrix, boolean indicating if sensor was flipped).
    """
    print(f"[DEBUG] Computing calibration matrix for {loc}.")
    
    mean_acc = np.mean(acc_calib, axis=0)
    u_X = mean_acc / np.linalg.norm(mean_acc)
    
    flipped = False
    if u_X[0] < 0:
        print(f"[DEBUG] Sensor {loc} detected as flipped (X-axis inverted). Correcting.")
        flipped = True
        u_X[0] *= -1
        u_X[2] *= -1

    v_Z = np.array([0, 0, 1])
    
    u_Y = np.cross(u_X, v_Z)
    u_Y_norm = np.linalg.norm(u_Y)
    if u_Y_norm < 1e-6:
        print(f"[DEBUG] WARNING: {loc} normal vector collinear with Z. Using fallback Y.")
        u_Y = np.array([0, 1, 0])
    else:
        u_Y = u_Y / u_Y_norm
        
    u_Z = np.cross(u_X, u_Y)
    u_Z = u_Z / np.linalg.norm(u_Z)
    
    R_imu = np.column_stack((u_X, u_Y, u_Z))
    
    R_target = TARGET_BASIS_LEFT if "left" in loc else TARGET_BASIS_RIGHT
    R_calib = R_target @ R_imu.T
    
    print(f"[DEBUG] R_calib computed for {loc}:\n{R_calib}")
    return R_calib, flipped

def process_subject(subject_dir: Path):
    """
    Reads IMU files, computes transformations, and saves standardized outputs.
    """
    print(f"\n[DEBUG] Processing subject directory: {subject_dir.name}")
    csv_files = list(subject_dir.glob("*_aligned.csv"))
    imu_files = {f.stem.replace('_aligned', ''): f for f in csv_files if "video" not in f.name}
    
    if len(imu_files) != 4:
        print(f"[DEBUG] Missing sensors for {subject_dir.name}. Found {len(imu_files)}/4. Skipping.")
        return

    dfs = {}
    fps = 200.0
    for loc, path in imu_files.items():
        print(f"[DEBUG] Loading {loc} from {path.name}")
        df = pd.read_csv(path)
        dfs[loc] = df
        
        if len(df) > 1:
            fps = 1.0 / np.mean(np.diff(df['t'].values[:100]))
            
    # Now returns a dictionary of indices per sensor
    window_indices = extract_calibration_window(dfs, fps)
    
    for loc, df in dfs.items():
        # Retrieve the specific indices for this sensor
        start_idx, end_idx = window_indices[loc]
        
        acc_calib = df.iloc[start_idx:end_idx][['acc_x', 'acc_y', 'acc_z']].values
        R_calib, flipped = compute_calibration_matrix(acc_calib, loc)
        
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
        print(f"[DEBUG] Saved transformed data to {out_path.name}")

if __name__ == "__main__":
    processed_root = Path("./data/processed")
    if not processed_root.exists():
        print("[DEBUG] Directory data/processed not found. Aborting.")
        exit(1)
        
    subject_dirs = [d for d in processed_root.iterdir() if d.is_dir()]
    print(f"[DEBUG] Found {len(subject_dirs)} subject directories.")
    
    for subj in subject_dirs:
        process_subject(subj)