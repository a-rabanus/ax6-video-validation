import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import argparse

def calculate_video_energy(gt_path):
    """
    Calculates a 'motion energy' curve from the video skeleton 
    to make it comparable with the accelerometer data.
    Uses the velocity of wrists and ankles.
    """
    df = pd.read_csv(gt_path)
    
    # We focus on vertical movement (y-axis) as it is dominant during jumps.
    # Velocity is calculated as v = dx/dt.
    y_cols = [c for c in df.columns if c.endswith('_y') and not c.endswith('_vis')]
    
    # Sum of absolute differences (Proxy for motion energy)
    energy = df[y_cols].diff().abs().mean(axis=1)
    
    # Smoothing for better visualization
    energy = energy.rolling(window=5, center=True).mean().fillna(0)
    
    # Normalize to 0..1 for plotting
    if energy.max() > 0:
        energy = energy / energy.max()
        
    return df['time'].values, energy.values

def load_imu_energy(csv_path):
    """
    Loads IMU data and calculates the acceleration magnitude.
    Formula: $\sqrt{x^2 + y^2 + z^2}$
    """
    df = pd.read_csv(csv_path)
    
    # Calculate magnitude
    mag = np.sqrt(df['x']**2 + df['y']**2 + df['z']**2)
    
    # Remove static gravity (~9.81) so that rest equals 0.
    # Using a simple high-pass filter substitute: subtracting the moving average.
    mag_dynamic = mag - mag.rolling(window=50, center=True).mean()
    mag_dynamic = mag_dynamic.abs().fillna(0)
    
    # Normalize
    if mag_dynamic.max() > 0:
        mag_dynamic = mag_dynamic / mag_dynamic.max()
        
    return df['t'].values, mag_dynamic.values

def verify_subject(subj_folder):
    print(f"Verifying {subj_folder.name}...")
    
    gt_path = subj_folder / "ground_truth_3d.csv"
    if not gt_path.exists():
        print(f"  Missing Ground Truth for {subj_folder.name}")
        return

    # Plot 4 subplots (one per sensor location)
    fig, axes = plt.subplots(4, 1, figsize=(15, 10), sharex=True)
    
    # Load video reference
    t_vid, y_vid = calculate_video_energy(gt_path)
    
    sensors = {
        "LW": "left_wrist_aligned.csv",
        "RW": "right_wrist_aligned.csv",
        "LA": "left_ankle_aligned.csv",
        "RA": "right_ankle_aligned.csv"
    }
    
    for i, (loc, filename) in enumerate(sensors.items()):
        ax = axes[i]
        imu_path = subj_folder / filename
        
        # Plot video reference (blue) in the background
        ax.plot(t_vid, y_vid, color='blue', alpha=0.5, label='Video Motion (Jump Peaks)', linewidth=1)
        
        if imu_path.exists():
            # Plot aligned IMU data (orange)
            t_imu, y_imu = load_imu_energy(imu_path)
            ax.plot(t_imu, y_imu, color='orange', alpha=0.7, label=f'IMU {loc}', linewidth=1)
            ax.set_title(f"Sensor: {loc}")
        else:
            ax.text(0.5, 0.5, f"Missing {filename}", ha='center')
            
        ax.grid(True, alpha=0.3)
        if i == 0: ax.legend(loc='upper right')

    plt.xlabel("Time (seconds)")
    plt.suptitle(f"Sync Verification: {subj_folder.name}\n", fontsize=16)
    plt.tight_layout()
    
    out_file = subj_folder / "sync_verification_plot.png"
    plt.savefig(out_file, dpi=150)
    print(f"  Saved plot to {out_file}")
    plt.close()

if __name__ == "__main__":
    processed_root = Path("./data/processed")
    
    for subj in processed_root.iterdir():
        if subj.is_dir():
            verify_subject(subj)