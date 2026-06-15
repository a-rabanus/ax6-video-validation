import cv2
import pandas as pd
import numpy as np
from pathlib import Path

# --- CONFIGURATION ---
SUBJECT_NAME = "subject_2" 
SCALE = 300 
OFFSET_X = 300
OFFSET_Y = 400

# MediaPipe Pose Connections
CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24), (23, 25), (24, 26),
    (25, 27), (26, 28), (27, 29), (28, 30), (29, 31), (30, 32)
]

def on_trackbar(val):
    """Required dummy function for OpenCV trackbar."""
    pass

def run_visualization():
    # --- PATH CHECK ---
    base_dir = Path("./data")
    raw_dir = base_dir / "raw" / SUBJECT_NAME
    csv_path = base_dir / "processed" / SUBJECT_NAME / "ground_truth_3d.csv"
    
    if not raw_dir.exists():
        print(f"ERROR: Directory not found: {raw_dir}")
        return

    # Check for various video formats
    video_files = list(raw_dir.glob("*.mp4")) + list(raw_dir.glob("*.MP4")) + list(raw_dir.glob("*.mov"))
    if not video_files:
        print(f"ERROR: No video file found in {raw_dir}")
        return
    
    video_path = video_files[0]
    
    if not csv_path.exists():
        print(f"ERROR: Missing CSV file: {csv_path}")
        return

    print(f"Starting visualization for: {SUBJECT_NAME}")
    print("CONTROLS:")
    print(" [SPACE]     : Play/Pause")
    print(" [d] / [->]  : Forward 1 second")
    print(" [a] / [<-]  : Backward 1 second")
    print(" [w]         : Forward 10 seconds")
    print(" [s]         : Backward 10 seconds")
    print(" [q]         : Quit")
    print(" -> Use the slider below to scroll manually!")

    # Initialization
    cap = cv2.VideoCapture(str(video_path))
    df = pd.read_csv(csv_path)
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    wait_time = int(1000 / fps)
    
    window_name = f"Verification Overlay: {SUBJECT_NAME}"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    
    # Create Trackbar for manual frame seeking
    cv2.createTrackbar("Frame", window_name, 0, total_frames, on_trackbar)

    frame_idx = 0
    paused = False
    last_slider_val = -1

    while True:
        # 1. Check Slider Position
        slider_val = cv2.getTrackbarPos("Frame", window_name)
        
        # If user moved the slider manually
        if abs(slider_val - frame_idx) > 1 and slider_val != last_slider_val:
            frame_idx = slider_val
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)

        # 2. Read Frame
        if not paused:
            ret, frame = cap.read()
            if not ret:
                # Loop back to start
                frame_idx = 0
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            
            # Update trackbar without triggering redundant events
            cv2.setTrackbarPos("Frame", window_name, frame_idx)
            last_slider_val = frame_idx
            frame_idx += 1
        else:
            # Refresh frame display during pause (allows seeking while paused)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret: break

        # 3. Skeleton Overlay
        h, w, _ = frame.shape
        skeleton_img = np.zeros((h, w, 3), dtype=np.uint8)
        
        # Draw skeleton data
        if frame_idx < len(df):
            row = df.iloc[frame_idx]
            joints_2d = {}
            
            # Points
            for i in range(33):
                col_x, col_y = f"j{i}_x", f"j{i}_y"
                if col_x in row and not pd.isna(row[col_x]):
                    x_m, y_m = row[col_x], row[col_y]
                    # Projection parameters (Scale/Offset)
                    px = int(x_m * SCALE + OFFSET_X)
                    py = int(y_m * SCALE + OFFSET_Y)
                    joints_2d[i] = (px, py)
                    cv2.circle(skeleton_img, (px, py), 4, (0, 0, 255), -1)
            
            # Connection Lines
            for start, end in CONNECTIONS:
                if start in joints_2d and end in joints_2d:
                    cv2.line(skeleton_img, joints_2d[start], joints_2d[end], (0, 255, 0), 2)
            
            # Status Text
            status = "PAUSE" if paused else "PLAY"
            time_sec = frame_idx / fps
            cv2.putText(skeleton_img, f"{status} | {time_sec:.1f}s", (20, 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        else:
             cv2.putText(skeleton_img, "No Data Available", (50, h//2), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        # Merge original frame and skeleton view side-by-side
        combined = np.hstack((frame, skeleton_img))
        cv2.imshow(window_name, combined)

        # 4. Input Handling
        key_delay = wait_time if not paused else 30
        key = cv2.waitKey(key_delay) & 0xFF
        
        if key == ord('q'):
            break
        elif key == 32: # SPACE key
            paused = not paused
        
        # Navigation
        new_idx = frame_idx
        if key == ord('d'): # Forward 1s
            new_idx += int(fps)
        elif key == ord('a'): # Backward 1s
            new_idx -= int(fps)
        elif key == ord('w'): # Forward 10s
            new_idx += int(fps * 10)
        elif key == ord('s'): # Backward 10s
            new_idx -= int(fps * 10)
            
        if new_idx != frame_idx:
            frame_idx = max(0, min(new_idx, total_frames - 1))
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            cv2.setTrackbarPos("Frame", window_name, frame_idx)

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_visualization()