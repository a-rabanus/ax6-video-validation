import cv2
import mediapipe as mp
import pandas as pd
import numpy as np
from pathlib import Path
from scipy.signal import butter, filtfilt
from tqdm import tqdm
import argparse

# CONFIG
mp_pose = mp.solutions.pose

def butter_lowpass_filter(data, cutoff, fs, order=4):
    """
    Smoothes the data using a Butterworth filter. 
    Note: Does not handle NaNs (interpolate data before calling!).
    """
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    
    # Protect boundaries (padlen)
    n = len(data)
    if n < 15: 
        return data
    padlen = min(n // 2, 10)
    
    try:
        return filtfilt(b, a, data, padlen=padlen)
    except Exception as e:
        print(f"  Warning: Filter failed ({e}), using raw data.")
        return data

def process_subject_video(video_path, output_dir):
    print(f"Processing Video: {video_path.name}")
    cap = cv2.VideoCapture(str(video_path))
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    # Using model_complexity=2 for maximum accuracy
    with mp_pose.Pose(min_detection_confidence=0.5, 
                      min_tracking_confidence=0.5, 
                      model_complexity=2) as pose:
        data = []
        
        with tqdm(total=total_frames, unit="frames") as pbar:
            frame_idx = 0
            while cap.isOpened():
                success, frame = cap.read()
                if not success: 
                    break
                
                # Process every frame for high quality
                img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = pose.process(img)
                
                row = {'frame': frame_idx, 'time': frame_idx / fps}
                
                if results.pose_world_landmarks:
                    # Save all 33 landmark joints
                    for i, lm in enumerate(results.pose_world_landmarks.landmark):
                        row[f'j{i}_x'] = lm.x
                        row[f'j{i}_y'] = lm.y
                        row[f'j{i}_z'] = lm.z
                        row[f'j{i}_vis'] = lm.visibility
                else:
                    # No detection -> coordinates remain NaN (interpolated later)
                    pass
                
                data.append(row)
                frame_idx += 1
                pbar.update(1)
            
    cap.release()
    df = pd.DataFrame(data)
    
    if df.empty:
        print("  WARNING: No data extracted!")
        return

    # --- REPAIR & SMOOTHING ---
    print("  Repairing gaps (interpolation) & smoothing data...")
    
    # 1. Interpolation: Fill small gaps (NaNs) linearly
    # limit=30 means: if more than 30 frames (approx. 1s) are missing, leave empty (too uncertain)
    df = df.interpolate(method='linear', limit=30, limit_direction='both')
    
    # 2. Filtering (only columns that are populated)
    cols_to_filter = [c for c in df.columns if c.startswith('j') and not c.endswith('vis')]
    
    for col in cols_to_filter:
        # Check if NaNs persist after interpolation (large gaps)
        if df[col].isnull().any():
            # Fill remaining NaNs with backfill/forwardfill to prevent filter crash
            df[col] = df[col].fillna(method='bfill').fillna(method='ffill').fillna(0)
            
        # Apply lowpass filter
        df[col] = butter_lowpass_filter(df[col].values, cutoff=6, fs=fps)
    
    out_path = output_dir / "ground_truth_3d.csv"
    df.to_csv(out_path, index=False)
    print(f"  Success! Saved to {out_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="./data/raw", help="Root folder containing subject folders")
    args = parser.parse_args()
    
    root = Path(args.root)
    subjects = [d for d in root.iterdir() if d.is_dir()]
    
    for subj in subjects:
        vids = list(subj.glob("*.mp4"))
        if not vids: 
            continue
        
        out_dir = Path("./data/processed") / subj.name
        out_dir.mkdir(parents=True, exist_ok=True)
        
        process_subject_video(vids[0], out_dir)