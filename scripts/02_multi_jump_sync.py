import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from pathlib import Path
import json
from scipy.signal import butter, filtfilt, correlate, correlation_lags
from scipy.interpolate import interp1d
from scipy.spatial.transform import Rotation as R

# Target frequency reduced to 50 Hz to match video and prevent interpolation bloat
COMMON_HZ = 50.0
DT = 1.0 / COMMON_HZ
LPF_CUTOFF = 3.0
STATIC_GYRO_VAR_THRESH = 0.05
STATIC_WINDOW_SEC = 5.0

def apply_lpf(data, fps):
    # Low-pass filter to extract signal envelope for synchronization
    nyq = 0.5 * fps
    normal_cutoff = LPF_CUTOFF / nyq
    b, a = butter(4, normal_cutoff, btype='low', analog=False)
    return filtfilt(b, a, data)

def resample_signal(t, y):
    # Maps variable-rate signals to the fixed 50 Hz temporal grid
    t_rel = t - t[0]
    t_uniform = np.arange(0, t_rel[-1], DT)
    f = interp1d(t_rel, y, kind='cubic', bounds_error=False, fill_value=0)
    y_uniform = f(t_uniform)
    return t_uniform, y_uniform, t[0]

def normalize_kinematics(df_gt):
    # Root-centering and anatomical scaling function
    df_norm = df_gt.copy()
    
    # 1. Identify root (mid-hip) and isolate global translation
    j23 = df_norm[['j23_x', 'j23_y', 'j23_z']].values
    j24 = df_norm[['j24_x', 'j24_y', 'j24_z']].values
    root_pos = (j23 + j24) / 2.0
    
    # 2. Identify torso length for depth-distortion scaling
    j11 = df_norm[['j11_x', 'j11_y', 'j11_z']].values
    j12 = df_norm[['j12_x', 'j12_y', 'j12_z']].values
    mid_shoulder = (j11 + j12) / 2.0
    torso_length = np.linalg.norm(mid_shoulder - root_pos, axis=1, keepdims=True)
    torso_length[torso_length < 1e-5] = 1.0 # Prevent division by zero
    
    # 3. Apply transformations to all 33 joints
    for i in range(33):
        cols = [f'j{i}_x', f'j{i}_y', f'j{i}_z']
        # Subtract root translation
        df_norm[cols] = df_norm[cols].values - root_pos
        # Scale by anatomical metric
        df_norm[cols] = df_norm[cols].values / torso_length
        
    return df_norm

def extract_video_envelope(df_gt, loc):
    # Computes velocity magnitudes from target joints to correlate with IMU acceleration
    t_vid = df_gt['time'].values
    fps = 1.0 / np.mean(np.diff(t_vid[:100]))
    
    if loc == "LW":
        cols = [c for c in ['j15_x', 'j15_y', 'j15_z'] if c in df_gt.columns]
    elif loc == "RW":
        cols = [c for c in ['j16_x', 'j16_y', 'j16_z'] if c in df_gt.columns]
    else:
        cols = [c for c in ['j27_y', 'j28_y', 'j29_y', 'j30_y'] if c in df_gt.columns]
        
    if len(cols) >= 3 and loc in ["LW", "RW"]:
        pos = df_gt[cols].values
        vel = np.linalg.norm(np.diff(pos, axis=0, prepend=pos[0:1, :]), axis=1)
    elif cols:
        pos = df_gt[cols].mean(axis=1).values
        vel = np.abs(np.diff(pos, prepend=pos[0]))
    else:
        vel = np.zeros(len(t_vid))
            
    y_env = apply_lpf(vel, fps)
    return resample_signal(t_vid, y_env)

def load_and_extract_imu_envelope(csv_path):
    # Parses raw IMU CSV and generates acceleration envelope
    df_head = pd.read_csv(csv_path, header=None, nrows=5)
    has_header = isinstance(df_head.iloc[0, 1], str) and any(c in df_head.iloc[0,1] for c in [':','-'])
    df = pd.read_csv(csv_path, header=0 if has_header else None)
    
    raw_time = df.iloc[:, 0]
    acc = df.iloc[:, 1:4].values.astype(float)
    
    t_series = pd.to_datetime(raw_time, errors='coerce')
    valid_times = t_series.dropna()
    
    if len(valid_times) < len(df) * 0.9 or (len(valid_times) > 0 and (valid_times.iloc[-1] - valid_times.iloc[0]).total_seconds() < 60 and len(df) > 10000):
        t = np.arange(len(df)) / 200.0
    else:
        t = t_series.values.astype(np.int64) / 1e9
        
    valid_mask = ~np.isnan(acc).any(axis=1)
    if np.sum(valid_mask) == 0:
        return None, None, None, None, None, None
        
    t = t[valid_mask]
    acc_sync = acc[valid_mask].copy()
    raw_sensor_data = df.iloc[valid_mask, 1:].values
    
    mag = np.linalg.norm(acc_sync, axis=1)
    if 0.5 < np.median(mag) < 1.5: 
        mag *= 9.81
        raw_sensor_data[:, :3] *= 9.81 
        
    fps = 1.0 / np.mean(np.diff(t[:100])) if len(t) > 100 else 200.0
    
    mag_dynamic = np.abs(mag - np.median(mag))
    y_env = apply_lpf(mag_dynamic, fps)
    
    t_uniform, y_uniform, t_start = resample_signal(t, y_env)
    return t_uniform, y_uniform, t_start, raw_sensor_data, t, fps

def compute_rigid_offset(y_vid, y_imu):
    # Cross-correlation to determine temporal offset between video and IMU domains
    y_vid_norm = (y_vid - np.mean(y_vid)) / (np.std(y_vid) + 1e-8)
    y_imu_norm = (y_imu - np.mean(y_imu)) / (np.std(y_imu) + 1e-8)
    
    corr = correlate(y_vid_norm, y_imu_norm, mode='full')
    lags = correlation_lags(len(y_vid_norm), len(y_imu_norm), mode='full')
    
    best_lag_idx = np.argmax(corr)
    best_lag = lags[best_lag_idx]
    max_corr = corr[best_lag_idx] / min(len(y_vid_norm), len(y_imu_norm))
    
    return best_lag * DT, max_corr

def compute_6dof_alignment(acc, gyr, fps, expected_forward_axis=2):
    # Resolves pitch, roll, AND yaw based on static calibration window
    gyr_norm = (gyr - np.min(gyr, axis=0)) / (np.max(gyr, axis=0) - np.min(gyr, axis=0) + 1e-8)
    gyr_var = pd.DataFrame(gyr_norm).rolling(window=int(fps * STATIC_WINDOW_SEC), min_periods=1).var().mean(axis=1).values
    
    static_mask = gyr_var < STATIC_GYRO_VAR_THRESH
    
    if not np.any(static_mask):
        print("    [!] No static phases detected. Identity transform applied.")
        return np.eye(3), np.array([0, 0, 0]), 0.0

    # 1. Pitch/Roll Alignment (Gravity to +Y)
    v_g = np.mean(acc[static_mask], axis=0)
    v_g_norm = v_g / np.linalg.norm(v_g)
    target_g = np.array([0, 1, 0])
    
    v = np.cross(v_g_norm, target_g)
    c = np.dot(v_g_norm, target_g)
    s = np.linalg.norm(v)
    
    if s < 1e-8:
        rot_mat_y = np.eye(3) if c > 0 else -np.eye(3)
    else:
        kmat = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        rot_mat_y = np.eye(3) + kmat + kmat.dot(kmat) * ((1 - c) / (s ** 2))

    # 2. Yaw Alignment (Local forward to Global +Z)
    # Extract baseline axes after gravity rotation
    local_axes = rot_mat_y @ np.eye(3) 
    forward_vector = local_axes[:, expected_forward_axis]
    
    # Project to X-Z plane to isolate yaw
    forward_xz = np.array([forward_vector[0], 0, forward_vector[2]])
    forward_xz_norm = forward_xz / (np.linalg.norm(forward_xz) + 1e-8)
    target_z = np.array([0, 0, 1])
    
    yaw_angle = np.arctan2(forward_xz_norm[0], forward_xz_norm[2]) 
    rot_mat_yaw = R.from_euler('y', -yaw_angle).as_matrix()
    
    # Combine rotations
    final_rot_mat = rot_mat_yaw @ rot_mat_y
    
    aligned_v_g = final_rot_mat @ v_g_norm
    error = np.arccos(np.clip(np.dot(aligned_v_g, target_g), -1.0, 1.0)) * (180.0 / np.pi)
    
    return final_rot_mat, v_g_norm, error

def process_and_plot_subject(subj_folder, raw_root):
    subj_id = subj_folder.name
    print(f"\n[TARGET] {subj_id}")
    
    gt_files = list(subj_folder.glob(f"{subj_id}*_gt_3d.csv"))
    if not gt_files:
        print(f"  [!] Missing GT.")
        return

    # Load and normalize ground truth
    gt_path = gt_files[0]
    df_gt = pd.read_csv(gt_path)
    df_gt_norm = normalize_kinematics(df_gt)
    
    norm_gt_path = subj_folder / f"{gt_path.stem}_normalized.csv"
    df_gt_norm.to_csv(norm_gt_path, index=False)
    
    t_vid_raw = df_gt_norm['time'].values
    
    sensors = {"LW": "left_wrist", "RW": "right_wrist", "LA": "left_ankle", "RA": "right_ankle"}
    sync_metrics = {}
    plot_data = {}
    vid_envelopes = {}
    gravity_vectors = {}
    
    for loc, name in sensors.items():
        files = list((raw_root / subj_id).glob(f"*{subj_id}*_{loc}*.csv"))
        if not files:
            print(f"  [{loc}] Missing source CSV.")
            continue
            
        res = load_and_extract_imu_envelope(files[0])
        if res[0] is None:
            print(f"  [{loc}] Parse failure.")
            continue
            
        t_imu_uni, y_imu_uni, t_imu_start, raw_sensor_data, t_imu_raw, fps = res
        
        t_vid_uni, y_vid_uni, t_vid_start = extract_video_envelope(df_gt_norm, loc)
        vid_envelopes[loc] = (t_vid_uni, y_vid_uni, t_vid_start)
        
        lag_sec, confidence = compute_rigid_offset(y_vid_uni, y_imu_uni)
        
        global_offset = lag_sec + t_vid_start - t_imu_start
        t_aligned = t_imu_raw + global_offset
        
        acc_raw = raw_sensor_data[:, :3]
        gyr_raw = raw_sensor_data[:, 3:6] if raw_sensor_data.shape[1] >= 6 else np.zeros_like(acc_raw)
        
        # Apply 6-DOF alignment including yaw
        rot_mat, v_g_norm, align_error = compute_6dof_alignment(acc_raw, gyr_raw, fps)
        print(f"  [{loc}] Shift: {global_offset:+.3f}s | Sync Conf: {confidence:.3f} | Grav Align Err: {align_error:.3f} deg")
        
        # Transform kinematics to unified global frame
        acc_aligned = (rot_mat @ acc_raw.T).T
        raw_sensor_data[:, :3] = acc_aligned
        if raw_sensor_data.shape[1] >= 6:
            gyr_aligned = (rot_mat @ gyr_raw.T).T
            raw_sensor_data[:, 3:6] = gyr_aligned
            
        gravity_vectors[loc] = {
            'raw': v_g_norm,
            'aligned': rot_mat @ v_g_norm,
            'error': align_error
        }
        
        num_cols = raw_sensor_data.shape[1]
        col_names = ["acc_x", "acc_y", "acc_z", "gyr_x", "gyr_y", "gyr_z"][:num_cols]
        if num_cols > 6: col_names += [f"col_{i}" for i in range(7, num_cols+1)]
        
        # Decimate aligned IMU data to exactly 50 Hz to match GT tensor dimensions
        df_out_high_res = pd.DataFrame(raw_sensor_data, columns=col_names)
        df_out_high_res.insert(0, "t", t_aligned)
        
        f_interp = interp1d(t_aligned, raw_sensor_data, axis=0, bounds_error=False, fill_value="extrapolate")
        t_50hz = np.arange(t_vid_raw[0], t_vid_raw[-1], DT)
        data_50hz = f_interp(t_50hz)
        
        df_out_50hz = pd.DataFrame(data_50hz, columns=col_names)
        df_out_50hz.insert(0, "t", t_50hz)
        
        out_filename = subj_folder / f"{name}_aligned_50hz.csv"
        df_out_50hz.to_csv(out_filename, index=False)
        
        sync_metrics[loc] = {
            "offset_seconds": global_offset, 
            "correlation_confidence": confidence,
            "alignment_error_deg": align_error
        }
        plot_data[loc] = {"t": t_aligned, "mag": np.linalg.norm(raw_sensor_data[:, :3], axis=1)}

    if sync_metrics:
        with open(subj_folder / "sync_manifest.json", "w") as f:
            json.dump({"source_gt": gt_path.name, "metrics": sync_metrics}, f, indent=4)
            
    # Sync Verification Plotting
    fig, axes = plt.subplots(4, 1, figsize=(15, 10), sharex=True)
    vid_start, vid_end = t_vid_raw.min(), t_vid_raw.max()
    
    for i, (loc, name) in enumerate(sensors.items()):
        ax = axes[i]
        
        if loc in vid_envelopes:
            t_vid_uni, y_vid_uni, t_vid_start = vid_envelopes[loc]
            y_vid_plot = y_vid_uni / (np.max(y_vid_uni) + 1e-8)
            t_vid_plot = t_vid_uni + t_vid_start
            ax.plot(t_vid_plot, y_vid_plot, color='#1f77b4', alpha=0.7, label=f'Video {loc} LPF Env')
        
        if loc in plot_data:
            t_a = plot_data[loc]["t"]
            mag_a = plot_data[loc]["mag"]
            
            mask = (t_a >= vid_start - 2.0) & (t_a <= vid_end + 2.0)
            t_a_crop = t_a[mask]
            mag_a_crop = mag_a[mask]
            
            if len(t_a_crop) > 0:
                mag_dyn = np.abs(mag_a_crop - np.median(mag_a_crop))
                fps_plot = 1.0 / np.mean(np.diff(t_a_crop[:100])) if len(t_a_crop) > 100 else 200.0
                y_imu_plot = apply_lpf(mag_dyn, fps_plot)
                y_imu_plot = y_imu_plot / (np.max(y_imu_plot) + 1e-8)
                
                ax.plot(t_a_crop, y_imu_plot, color='#ff7f0e', alpha=0.7, label=f'IMU {loc} LPF Env')
                ax.set_title(f"Sensor: {loc} (Conf: {sync_metrics[loc]['correlation_confidence']:.2f})")
            else:
                ax.set_title(f"Sensor: {loc} (TIMING ERROR)")
        else:
            ax.set_title(f"Sensor: {loc} (DATA MISSING)")
            
        ax.grid(True, alpha=0.3)
        ax.set_xlim(vid_start, vid_end)
        if i == 0: ax.legend(loc='upper right')

    plt.xlabel("Time (seconds)")
    plt.suptitle(f"Continuous Sync Verification: {subj_id}", fontsize=16)
    plt.tight_layout()
    plt.savefig(subj_folder / "sync_verification_plot.png", dpi=150)
    plt.close()

    # Gravity Alignment Plotting
    if gravity_vectors:
        fig = plt.figure(figsize=(12, 10))
        for i, (loc, vecs) in enumerate(gravity_vectors.items(), 1):
            ax = fig.add_subplot(2, 2, i, projection='3d')
            ax.quiver(0, 0, 0, vecs['raw'][0], vecs['raw'][1], vecs['raw'][2], color='r', label='Raw Grav')
            ax.quiver(0, 0, 0, vecs['aligned'][0], vecs['aligned'][1], vecs['aligned'][2], color='g', label='Aligned Grav')
            ax.quiver(0, 0, 0, 0, 1, 0, color='b', linestyle='dashed', label='Target (+Y)')
            
            ax.set_xlim([-1.1, 1.1])
            ax.set_ylim([-1.1, 1.1])
            ax.set_zlim([-1.1, 1.1])
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
            ax.set_zlabel('Z')
            ax.set_title(f"{loc} | Error: {vecs['error']:.3f} deg")
            ax.legend()
            
        plt.suptitle(f"Gravity Vector Alignment Verification: {subj_id}", fontsize=16)
        plt.tight_layout()
        plt.savefig(subj_folder / "gravity_alignment_plot.png", dpi=150)
        plt.close()

if __name__ == "__main__":
    raw_root = Path("./data/raw")
    processed_root = Path("./data/processed")
    
    if processed_root.exists() and raw_root.exists():
        for subj in processed_root.iterdir():
            if subj.is_dir():
                process_and_plot_subject(subj, raw_root)