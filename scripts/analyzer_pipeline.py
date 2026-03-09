"""
Core video analysis pipeline that extracts pose skeletons from video frames,
supports interactive synchronization event marking, and exports landmark-based
ground-truth data for downstream comparison with sensor signals.
"""

import cv2
import mediapipe as mp
import numpy as np
import glob
import json

# --- Constants ---
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
# We only track specific joints for the "Silver Standard" comparison
# but we will export ALL landmarks just in case.

def prep_videos(dir_path):
    """Finds all .mp4 files in a directory."""
    return glob.glob(f"{dir_path}/*.mp4")

def process_video_and_detect_skeleton(video_path, resize_height=720):
    """
    PASS 1: Processes the entire video non-interactively to extract 3D skeletons.
    """
    print(f"Starting Pass 1: Extracting skeletons from {video_path}...")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return None, None, None
        
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Resize config
    orig_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    orig_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    scale = resize_height / orig_height
    resize_width = int(orig_width * scale)

    world_landmarks_list = []  # 3D (meters)
    screen_landmarks_list = [] # 2D (normalized)
    
    # Complexity 2 = Higher accuracy for ground truth
    with mp_pose.Pose(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
        model_complexity=2, 
        smooth_landmarks=True) as pose:
        
        frame_num = 0
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                break

            if frame_num % 100 == 0:
                print(f"  Processing frame {frame_num} / {total_frames}")

            # MediaPipe requires RGB
            frame_resized = cv2.resize(frame, (resize_width, resize_height))
            image_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
            
            results = pose.process(image_rgb)
            
            # Store results (handle frames where no person is found)
            if results.pose_world_landmarks:
                world_landmarks_list.append(results.pose_world_landmarks)
                screen_landmarks_list.append(results.pose_landmarks)
            else:
                world_landmarks_list.append(None)
                screen_landmarks_list.append(None)
            
            frame_num += 1

    cap.release()
    print("Pass 1 Complete.")
    return world_landmarks_list, screen_landmarks_list, fps

def get_clap_frames_interactively(video_path, screen_landmarks_list, resize_height=720):
    """
    PASS 2: Interactive GUI to find the synchronization 'Spike'.
    """
    print("Starting Pass 2: Interactive Sync Selection...")
    print("Controls: 'd'=Next, 'a'=Prev, 'w'=+10, 's'=-10, SPACE=Play/Pause")
    print("CRITICAL: Press 'c' at the EXACT frame of the first Clap/Jump.")
    print("Press 'q' when done.")

    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Reuse resize logic for consistent display
    orig_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale = resize_height / orig_height
    resize_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) * scale)

    current_frame = 0
    marked_claps = []
    is_paused = True 

    window_name = "Sync Tool: Find the Clap"
    cv2.namedWindow(window_name)

    while True:
        cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame)
        success, frame = cap.read()
        
        if not success:
            current_frame = total_frames - 1 
            continue

        frame_resized = cv2.resize(frame, (resize_width, resize_height))

        # Overlay Pre-computed Skeleton
        if current_frame < len(screen_landmarks_list):
            landmarks = screen_landmarks_list[current_frame]
            if landmarks:
                mp_drawing.draw_landmarks(
                    frame_resized, landmarks, mp_pose.POSE_CONNECTIONS)

        # UI Text
        status = "PAUSED" if is_paused else "PLAYING"
        cv2.putText(frame_resized, f"Frame: {current_frame} | {status}", (20, 40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame_resized, f"Marked Claps: {marked_claps}", (20, 70), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        cv2.imshow(window_name, frame_resized)

        # Input Handling
        key = cv2.waitKey(1 if not is_paused else 0) & 0xFF

        if key == ord('q'):
            break
        elif key == ord(' '):
            is_paused = not is_paused
        elif key == ord('c'):
            print(f"*** CLAP MARKED: Frame {current_frame} ***")
            marked_claps.append(current_frame)
        
        # Navigation
        if is_paused:
            if key == ord('d'): current_frame += 1
            elif key == ord('a'): current_frame -= 1
            elif key == ord('w'): current_frame += 10
            elif key == ord('s'): current_frame -= 10
        else:
            current_frame += 1

        current_frame = max(0, min(current_frame, total_frames - 1))

    cap.release()
    cv2.destroyAllWindows()
    return marked_claps

class VideoSyncPipeline:
    def __init__(self, video_path):
        self.video_path = video_path
        self.world_landmarks = None
        self.screen_landmarks = None
        self.fps = None
        self.sync_frame = None

    def run_preprocessing(self):
        """Pass 1: Extract Skeletons"""
        self.world_landmarks, self.screen_landmarks, self.fps = \
            process_video_and_detect_skeleton(self.video_path)

    def find_sync_events(self):
        """Pass 2: Interactive Sync"""
        if self.screen_landmarks is None:
            raise Exception("Run preprocessing first!")
            
        claps = get_clap_frames_interactively(self.video_path, self.screen_landmarks)
        if not claps:
            print("WARNING: No clap marked. Defaulting to frame 0.")
            self.sync_frame = 0
        else:
            self.sync_frame = claps[0] # Use the first mark as the start point
            print(f"Sync Frame set to: {self.sync_frame}")

    def export_ground_truth(self, output_path="ground_truth.json"):
        """
        Exports the 3D landmarks relative to the sync frame.
        Useful for validating your IMU model later.
        """
        if self.sync_frame is None:
            raise Exception("Run find_sync_events first!")

        # Convert MediaPipe landmarks to a simple list of dicts
        # We only export frames AFTER the sync clap
        export_data = []
        
        for i, landmarks in enumerate(self.world_landmarks):
            if i < self.sync_frame: 
                continue # Skip pre-calibration frames
            
            frame_data = {"time_sec": (i - self.sync_frame) / self.fps}
            
            if landmarks:
                # Extract key joints (MediaPipe indices)
                # 11=L_Shoulder, 12=R_Shoulder, 23=L_Hip, 24=R_Hip
                # 15=L_Wrist, 16=R_Wrist, 27=L_Ankle, 28=R_Ankle
                joints = {
                    "left_wrist": [landmarks.landmark[15].x, landmarks.landmark[15].y, landmarks.landmark[15].z],
                    "right_wrist": [landmarks.landmark[16].x, landmarks.landmark[16].y, landmarks.landmark[16].z],
                    "left_ankle": [landmarks.landmark[27].x, landmarks.landmark[27].y, landmarks.landmark[27].z],
                    "right_ankle": [landmarks.landmark[28].x, landmarks.landmark[28].y, landmarks.landmark[28].z],
                }
                frame_data.update(joints)
            
            export_data.append(frame_data)

        # Save
        with open(output_path, 'w') as f:
            json.dump({
                "meta": {"fps": self.fps, "sync_frame": self.sync_frame},
                "frames": export_data
            }, f)
        
        print(f"Ground Truth exported to {output_path}")