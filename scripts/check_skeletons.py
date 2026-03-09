import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np

CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16), 
    (11, 23), (12, 24), (23, 24), (23, 25), (24, 26), 
    (25, 27), (26, 28), (27, 29), (28, 30), (29, 31), (30, 32)
]

def plot_skeleton(csv_path):
    print(f"Checking: {csv_path.parent.name}")
    try:
        df = pd.read_csv(csv_path)
    except:
        return

    # Look for the first frame that has valid data for the shoulder (j11_x)
    valid_rows = df[df['j11_x'].notna()]
    
    if valid_rows.empty:
        print("  ERROR: File contains only NaNs (no valid skeleton data)!")
        return
        
    # Pick a frame from the middle of the valid data sequence
    mid_idx = len(valid_rows) // 2
    row = valid_rows.iloc[mid_idx]
    
    print(f"  Plotting Frame {int(row['frame'])} (Time: {row['time']:.2f}s)")

    x_vals, y_vals = [], []
    joints = {}
    
    for i in range(33):
        if f'j{i}_x' in row and not np.isnan(row[f'j{i}_x']):
            jx, jy = row[f'j{i}_x'], row[f'j{i}_y']
            # Plotting world landmarks as provided; invert y if necessary for visual orientation
            joints[i] = (jx, -jy) 
            x_vals.append(jx)
            y_vals.append(-jy)
            
    plt.figure(figsize=(4, 6))
    plt.scatter(x_vals, y_vals, s=20, c='red')
    
    for start, end in CONNECTIONS:
        if start in joints and end in joints:
            p1, p2 = joints[start], joints[end]
            plt.plot([p1[0], p2[0]], [p1[1], p2[1]], 'k-')
            
    plt.title(f"Skeleton Check: {csv_path.parent.name}")
    plt.axis('equal')
    plt.tight_layout()
    plt.savefig(csv_path.parent / "skeleton_check.png")
    plt.close()
    print("  Check-image saved.")

if __name__ == "__main__":
    processed_dir = Path("data/processed")
    for f in processed_dir.glob("**/ground_truth_3d.csv"):
        plot_skeleton(f)