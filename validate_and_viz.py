import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import smplx
import trimesh
import pyrender
import matplotlib.pyplot as plt
import os
from scipy.spatial.transform import Rotation as R


# --- CONFIGURATION ---
MODEL_PATH = "../transformer-pose-ml/model_epoch_50.pth" # Updated path
SMPL_MODEL = "../isaac-synth-gen/models" # Ensure this points to the folder containing SMPL_NEUTRAL.pkl
DATA_DIR = "data/processed_mvp"
SEQ_LEN = 20


# Rendering Ranges
RENDER_RANGES = [
    (301, 371),
    (477, 580)
]

CALIB_START = 36
CALIB_END = 170

# --- MODEL ---
class PoseTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Linear(12, 256)
        self.pos_encoder = nn.Parameter(torch.randn(1, SEQ_LEN, 256))
        encoder_layer = nn.TransformerEncoderLayer(d_model=256, nhead=4, dim_feedforward=512, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=3)
        self.head = nn.Linear(256 * SEQ_LEN, 72)

    def forward(self, x):
        x = self.embedding(x) + self.pos_encoder
        x = self.transformer(x)
        x = x.reshape(x.size(0), -1)
        return self.head(x)

# --- UTILS ---

def get_lookat_matrix(eye, target, up=np.array([0, 1, 0])):
    z_axis = eye - target
    z_axis = z_axis / np.linalg.norm(z_axis)
    x_axis = np.cross(up, z_axis)
    x_axis = x_axis / np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    mat = np.eye(4)
    mat[:3, 0] = x_axis
    mat[:3, 1] = y_axis
    mat[:3, 2] = z_axis
    mat[:3, 3] = eye
    return mat

def load_processed_csv(filepath):
    try:
        df = pd.read_csv(filepath)
        return df.values 
    except Exception:
        return None

def compute_calibration_matrix(data_segment):
    # Keep target [0,0,1] because Model expects Gravity on Z
    mean_acc = np.mean(data_segment, axis=0)
    mean_acc = mean_acc / np.linalg.norm(mean_acc)
    target = np.array([0, 0, 1.0]) 
    
    axis = np.cross(mean_acc, target)
    axis_len = np.linalg.norm(axis)
    if axis_len < 1e-6: return np.eye(3)
    
    axis = axis / axis_len
    angle = np.arccos(np.dot(mean_acc, target))
    return R.from_rotvec(axis * angle).as_matrix()

def rotate_data_yaw(data, degrees):
    r = R.from_euler('z', degrees, degrees=True).as_matrix()
    flat_data = data.reshape(-1, 3)
    rotated_flat = flat_data @ r.T
    return rotated_flat.reshape(data.shape)

def calibrate_and_align(wl, wr, al, ar):
    min_len = min(len(wl), len(wr), len(al), len(ar))
    raw_data = np.stack([wl[:min_len], wr[:min_len], al[:min_len], ar[:min_len]], axis=1)
    
    calibrated_data = np.zeros_like(raw_data)
    print(f"Calibrating gravity frames {CALIB_START}-{CALIB_END}...")
    
    for s_idx in range(4): 
        tpose_seg = raw_data[CALIB_START:CALIB_END, s_idx, :]
        calib_R = compute_calibration_matrix(tpose_seg)
        calibrated_data[:, s_idx, :] = raw_data[:, s_idx, :] @ calib_R.T

    return calibrated_data

def run_inference(model, data):
    model.eval()
    inputs = []
    for i in range(len(data) - SEQ_LEN):
        inputs.append(data[i:i+SEQ_LEN])
    inputs = torch.FloatTensor(np.array(inputs)).flatten(2).to("cuda") 
    with torch.no_grad():
        preds = model(inputs) 
    return preds.cpu().numpy()

def auto_find_best_yaw(model, data):
    print("\n--- AUTO-YAW SEARCH (Step 5°) ---")
    best_std = 0
    best_angle = 0
    best_preds = None
    
    for angle in range(0, 360, 5):
        rot_data = rotate_data_yaw(data, angle)
        preds = run_inference(model, rot_data)
        motion_score = np.std(preds) 
        
        if motion_score > best_std:
            best_std = motion_score
            best_angle = angle
            best_preds = preds
            # print(f"New Best: {angle}° ({best_std:.4f})")
            
    print(f"SELECTED YAW: {best_angle}°")
    print("-----------------------\n")
    return best_preds

def render_ranges(pred_pose, valid_ranges):
    try:
        smpl = smplx.create(SMPL_MODEL, model_type='smpl', gender='neutral').to("cuda")
    except Exception as e:
        print(f"SMPL Load Error: {e}")
        return

    pose_tensor = torch.tensor(pred_pose, dtype=torch.float32).to("cuda")
    scene = pyrender.Scene(bg_color=[0.0, 0.0, 0.0])
    
    # --- CAMERA SETUP ---
    # Look from Front/Side: (0, 1.2, 3.5)
    # Height 1.2m = Chest height
    camera_pos = np.array([0.0, 1.2, 3.5])
    target_pos = np.array([0.0, 0.9, 0.0]) # Look at mid-body
    
    camera_pose = get_lookat_matrix(camera_pos, target_pos)
    camera = pyrender.PerspectiveCamera(yfov=np.pi / 3.0)
    node = pyrender.Node(camera=camera, matrix=camera_pose)
    scene.add_node(node)
    
    scene.add(pyrender.DirectionalLight(color=[1.0, 1.0, 1.0], intensity=2.0))

    # --- COORDINATE FIX MATRIX ---
    # Rotate -90 degrees around X to turn Z-Up into Y-Up
    fix_rotation = R.from_euler('x', -90, degrees=True).as_matrix()

    renderer = pyrender.OffscreenRenderer(800, 600)
    os.makedirs("output_frames", exist_ok=True)
    
    print("Rendering...")
    for (start, end) in valid_ranges:
        print(f"Section {start} -> {end}")
        for frame_idx in range(start, end):
            if frame_idx >= len(pred_pose): break

            output = smpl(
                body_pose=pose_tensor[frame_idx:frame_idx+1, 3:], 
                global_orient=pose_tensor[frame_idx:frame_idx+1, :3]
            )
            
            verts = output.vertices[0].detach().cpu().numpy()
            
            # --- APPLY COORDINATE FIX ---
            # Vertices are (N, 3). Multiply by R.T
            verts = verts @ fix_rotation.T
            
            mesh = trimesh.Trimesh(verts, smpl.faces)
            mesh.visual.vertex_colors = [0.8, 0.2, 0.2, 1.0] 
            mesh_node = pyrender.Mesh.from_trimesh(mesh)
            
            node_ref = scene.add(mesh_node)
            color, _ = renderer.render(scene)
            scene.remove_node(node_ref)
            
            plt.imsave(f"output_frames/frame_{frame_idx:04d}.png", color)

    print("Done.")

def main():
    wl = load_processed_csv(f"{DATA_DIR}/wrist_l_trimmed.csv")
    wr = load_processed_csv(f"{DATA_DIR}/wrist_r_trimmed.csv")
    al = load_processed_csv(f"{DATA_DIR}/ankle_l_trimmed.csv")
    ar = load_processed_csv(f"{DATA_DIR}/ankle_r_trimmed.csv")
    if wl is None: return

    data = calibrate_and_align(wl, wr, al, ar)
    model = PoseTransformer().to("cuda")
    try:
        model.load_state_dict(torch.load(MODEL_PATH))
    except FileNotFoundError:
        print(f"Model not found at {MODEL_PATH}")
        return
    
    preds = auto_find_best_yaw(model, data)
    render_ranges(preds, RENDER_RANGES)

if __name__ == "__main__":
    main()