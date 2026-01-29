import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg') # Force headless backend to fix your display error
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
import os

# CONFIG
# Adjust paths if necessary
CSV_FILES = {
    "Wrist_L": "recording_2/LW1.csv",
    "Wrist_R": "recording_2/RW1.csv",
    "Ankle_L": "recording_2/LA1.csv",
    "Ankle_R": "recording_2/RA1.csv"
}

# THRESHOLDS
PEAK_HEIGHT = 3.0   # Min g-force to count as a jump (Standard walking is ~1.5g)
MIN_DIST = 100      # Min frames between jumps (100 frames = 1 second at 100Hz)

def load_and_find_peaks(path, name):
    print(f"--- Processing {name} ---")
    try:
        # Load columns 1,2,3 (Accel X,Y,Z)
        df = pd.read_csv(path, header=None, skiprows=100, usecols=[1, 2, 3])
        acc = df.values # Data is likely in 'g' based on your snippet
        norm = np.linalg.norm(acc, axis=1)
    except Exception as e:
        print(f"Failed to load {path}: {e}")
        return None, None, None

    # Find Peaks
    peaks, properties = find_peaks(norm, height=PEAK_HEIGHT, distance=MIN_DIST)
    
    # Calculate Gaps
    if len(peaks) > 1:
        gaps = np.diff(peaks)
        print(f"Peaks found at frames: {peaks}")
        print(f"Gaps between peaks (frames): {gaps}")
        print(f"Gaps in seconds (@100Hz): {gaps / 100.0}")
    else:
        print(f"Found {len(peaks)} peaks. (Need at least 2 to calculate gaps)")
    
    return norm, peaks, properties

def main():
    fig, axes = plt.subplots(4, 1, figsize=(12, 12), sharex=True)
    
    for i, (loc, path) in enumerate(CSV_FILES.items()):
        norm, peaks, _ = load_and_find_peaks(path, loc)
        
        ax = axes[i]
        if norm is not None:
            # Plot Signal
            ax.plot(norm, label=f"{loc} Norm", color='black', linewidth=0.8)
            
            # Plot Peaks
            ax.plot(peaks, norm[peaks], "x", color='red', markersize=10, label='Detected Spike')
            
            # Label Peaks with Frame Number
            for p in peaks:
                ax.text(p, norm[p] + 0.5, str(p), fontsize=8, color='red', ha='center')

            ax.set_ylabel("g-force")
            ax.set_title(f"{loc} - {len(peaks)} Jumps Detected")
            ax.grid(True, alpha=0.3)
            ax.legend(loc='upper right')

    plt.xlabel("Frame Number")
    plt.tight_layout()
    
    outfile = "sync_peaks.png"
    plt.savefig(outfile)
    print(f"\n[DONE] Visualization saved to {outfile}")

if __name__ == "__main__":
    main()