import os
import argparse
import glob
from pathlib import Path
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# -----------------------------------------------------------------------------
# Configuration and Constants
# -----------------------------------------------------------------------------

# MediaPipe skeletal connections for structural loss (subset of major bones)
# Format: (Joint_A_idx, Joint_B_idx)
MAJOR_BONES = [
    (11, 13), (13, 15), # Left arm
    (12, 14), (14, 16), # Right arm
    (23, 25), (25, 27), # Left leg
    (24, 26), (26, 28), # Right leg
    (11, 12), (23, 24), # Shoulders, Hips
    (11, 23), (12, 24)  # Torso vertical
]

SENSORS = ["left_wrist", "right_wrist", "left_ankle", "right_ankle"]
FEATURES_PER_SENSOR = 6 # acc_x, acc_y, acc_z, gyr_x, gyr_y, gyr_z
TOTAL_INPUT_FEATURES = len(SENSORS) * FEATURES_PER_SENSOR
TARGET_JOINTS = 33
TOTAL_OUTPUT_TARGETS = TARGET_JOINTS * 3 # X, Y, Z per joint

# -----------------------------------------------------------------------------
# Data Loading & Processing
# -----------------------------------------------------------------------------

class IMUPoseDataset(Dataset):
    """
    PyTorch Dataset for loading aligned IMU and Ground Truth video pose data.
    Creates sliding context windows for temporal sequence modeling.
    """
    def __init__(self, data_dirs, window_size, stride):
        """
        Args:
            data_dirs (list): List of pathlib.Path objects pointing to valid subject directories.
            window_size (int): Number of time steps in a single sequence window.
            stride (int): Step size to advance the sliding window.
        """
        self.window_size = window_size
        self.stride = stride
        self.sequences_x = []
        self.sequences_y = []
        
        for d in data_dirs:
            print(f"[DEBUG] [Dataset] Parsing directory: {d.name}")
            self._process_directory(d)
            
        if not self.sequences_x:
            raise ValueError("[ERROR] No valid sequence data found across provided directories.")
            
        self.x = torch.cat(self.sequences_x, dim=0)
        self.y = torch.cat(self.sequences_y, dim=0)
        print(f"[DEBUG] [Dataset] Total sequences initialized: {self.x.shape[0]}")

    def _process_directory(self, d: Path):
        """Merges 4 IMU files and 1 GT file based on nearest timestamps."""
        # Load GT
        gt_files = list(d.glob("*_gt_3d.csv"))
        if not gt_files:
            print(f"[DEBUG] [Dataset] Missing GT in {d.name}. Skipping.")
            return
            
        df_gt = pd.read_csv(gt_files[0])
        # Extract X, Y, Z columns, ignore visibility
        gt_cols = [c for c in df_gt.columns if c.startswith('j') and not c.endswith('vis')]
        if len(gt_cols) != TOTAL_OUTPUT_TARGETS:
            print(f"[DEBUG] [Dataset] GT columns mismatch in {d.name}. Expected {TOTAL_OUTPUT_TARGETS}, got {len(gt_cols)}. Skipping.")
            return
            
        # Rename time col for merging
        df_gt = df_gt.rename(columns={'time': 't'}).sort_values('t')
        
        # Load IMUs
        df_merged = df_gt[['t'] + gt_cols].copy()
        for loc in SENSORS:
            imu_file = d / f"{loc}_mp_spatial.csv"
            if not imu_file.exists():
                print(f"[DEBUG] [Dataset] Missing {loc} IMU in {d.name}. Skipping.")
                return
            df_imu = pd.read_csv(imu_file).sort_values('t')
            
            # Prefix columns to avoid collisions
            rename_dict = {c: f"{loc}_{c}" for c in df_imu.columns if c != 't'}
            df_imu = df_imu.rename(columns=rename_dict)
            
            # Merge asof to align IMU 500Hz sampling with closest video frame time
            df_merged = pd.merge_asof(df_merged, df_imu, on='t', direction='nearest')
            
        # Drop rows with NaNs resulting from misaligned bounds
        df_merged = df_merged.dropna()
        
        # Extract matrices
        imu_cols = [c for c in df_merged.columns if any(s in c for s in SENSORS) and c != 't']
        X_raw = df_merged[imu_cols].values
        Y_raw = df_merged[gt_cols].values
        
        # Standardize IMU data (Z-score normalization could be extracted to global scope for inference)
        X_raw = (X_raw - np.mean(X_raw, axis=0)) / (np.std(X_raw, axis=0) + 1e-8)
        
        # Windowing
        num_frames = X_raw.shape[0]
        for start_idx in range(0, num_frames - self.window_size + 1, self.stride):
            end_idx = start_idx + self.window_size
            x_window = torch.tensor(X_raw[start_idx:end_idx], dtype=torch.float32)
            y_window = torch.tensor(Y_raw[start_idx:end_idx], dtype=torch.float32)
            
            # y_window shape: (window_size, 99). Reshape to (window_size, 33, 3)
            y_window = y_window.view(self.window_size, TARGET_JOINTS, 3)
            
            self.sequences_x.append(x_window.unsqueeze(0))
            self.sequences_y.append(y_window.unsqueeze(0))

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]

# -----------------------------------------------------------------------------
# Model Architecture
# -----------------------------------------------------------------------------

class TemporalPoseNetwork(nn.Module):
    """
    Recurrent architecture designed to process sequential IMU data and output
    3D joint coordinates. Uses GRU layers to mitigate vanishing gradients over long windows.
    """
    def __init__(self, input_dim, hidden_dim, num_layers, output_dim):
        super().__init__()
        print(f"[DEBUG] [Model] Initializing TemporalPoseNetwork. Input: {input_dim}, Hidden: {hidden_dim}, Layers: {num_layers}")
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2 if num_layers > 1 else 0
        )
        self.fc_out = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        """
        Args:
            x: Tensor of shape (Batch, Sequence, Features)
        Returns:
            Tensor of shape (Batch, Sequence, Joints, 3)
        """
        out, _ = self.gru(x)
        out = self.fc_out(out)
        # Reshape to explicitly separate joints and spatial dimensions
        batch_size, seq_len, _ = out.shape
        out = out.view(batch_size, seq_len, TARGET_JOINTS, 3)
        return out

# -----------------------------------------------------------------------------
# Loss Formulation
# -----------------------------------------------------------------------------

class CompositeKinematicLoss(nn.Module):
    """
    Computes MSE against absolute position coordinates while adding a 
    penalty for structural instability (bone length variance over time).
    """
    def __init__(self, structural_weight=0.1):
        super().__init__()
        self.mse = nn.MSELoss()
        self.structural_weight = structural_weight
        self.bones = MAJOR_BONES
        print(f"[DEBUG] [Loss] Initialized CompositeKinematicLoss (Structural Weight: {structural_weight})")

    def forward(self, pred, target):
        """
        Args:
            pred: Tensor (Batch, Seq, Joints, 3)
            target: Tensor (Batch, Seq, Joints, 3)
        """
        # 1. Base positional error
        loss_pos = self.mse(pred, target)
        
        # 2. Temporal Structural Consistency (Scale-Invariant Constraint)
        # We calculate the distance between connected joints and penalize the variance of this distance across the time sequence.
        loss_struct = torch.tensor(0.0, device=pred.device)
        if self.structural_weight > 0:
            for (j_a, j_b) in self.bones:
                # Get vectors for the specific joints: (Batch, Seq, 3)
                p_a = pred[:, :, j_a, :]
                p_b = pred[:, :, j_b, :]
                
                # Calculate Euclidean distance (bone length): (Batch, Seq)
                bone_lengths = torch.norm(p_a - p_b, dim=2)
                
                # Calculate variance across the temporal sequence dimension
                # If variance is high, the skeleton is expanding/collapsing.
                bone_length_variance = torch.var(bone_lengths, dim=1)
                
                loss_struct += torch.mean(bone_length_variance)
                
            loss_struct /= len(self.bones)
            
        return loss_pos + (self.structural_weight * loss_struct), loss_pos, loss_struct

# -----------------------------------------------------------------------------
# Training Execution
# -----------------------------------------------------------------------------

def find_highest_index_subject(data_dir: Path) -> Path:
    """Scans processed directory and returns the subject path with the highest integer suffix."""
    dirs = [d for d in data_dir.iterdir() if d.is_dir()]
    max_idx = -1
    test_dir = None
    
    for d in dirs:
        try:
            # Assuming format like "video1", "video2" or just integer strings. 
            # Strip non-digits from the right side of the string.
            name = d.name
            numeric_part = ''.join(filter(str.isdigit, name))
            if numeric_part:
                idx = int(numeric_part)
                if idx > max_idx:
                    max_idx = idx
                    test_dir = d
        except ValueError:
            continue
            
    if test_dir is None:
        raise FileNotFoundError(f"[ERROR] Could not isolate a numeric test directory in {data_dir}.")
        
    print(f"[DEBUG] [Setup] Selected test holdout directory: {test_dir.name} (Index: {max_idx})")
    return test_dir

def train_model(args):
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[DEBUG] [Setup] Target device: {device}")
    
    data_root = Path(args.data_dir)
    if not data_root.exists():
        print(f"[ERROR] Directory {data_root} not found.")
        return
        
    test_subj = find_highest_index_subject(data_root)
    train_subjs = [d for d in data_root.iterdir() if d.is_dir() and d != test_subj]
    
    print(f"[DEBUG] [Setup] Training subjects: {[d.name for d in train_subjs]}")
    
    train_ds = IMUPoseDataset(train_subjs, args.window_size, args.stride)
    test_ds = IMUPoseDataset([test_subj], args.window_size, args.stride)
    
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)
    
    model = TemporalPoseNetwork(
        input_dim=TOTAL_INPUT_FEATURES, 
        hidden_dim=args.hidden_dim, 
        num_layers=args.num_layers, 
        output_dim=TOTAL_OUTPUT_TARGETS
    ).to(device)
    
    criterion = CompositeKinematicLoss(structural_weight=args.struct_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    best_test_loss = float('inf')
    patience_counter = 0
    
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss_total = 0.0
        
        for batch_idx, (x, y) in enumerate(train_loader):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            
            pred = model(x)
            loss, l_pos, l_str = criterion(pred, y)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_loss_total += loss.item()
            
            if batch_idx % 10 == 0:
                print(f"[DEBUG] Epoch {epoch:03d} | Batch {batch_idx:03d}/{len(train_loader)} | Total Loss: {loss.item():.4f} | Pos: {l_pos.item():.4f} | Struct: {l_str.item():.6f}")
                
        avg_train_loss = train_loss_total / len(train_loader)
        
        # Validation Phase
        model.eval()
        test_loss_total = 0.0
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)
                pred = model(x)
                loss, _, _ = criterion(pred, y)
                test_loss_total += loss.item()
                
        avg_test_loss = test_loss_total / len(test_loader)
        print(f"[EPOCH {epoch:03d}] Train Loss: {avg_train_loss:.4f} | Test Loss: {avg_test_loss:.4f}")
        
        # Checkpointing
        if avg_test_loss < best_test_loss:
            best_test_loss = avg_test_loss
            patience_counter = 0
            model_path = Path(args.out_dir) / "best_model.pt"
            torch.save(model.state_dict(), model_path)
            print(f"[DEBUG] [Checkpoint] New best model saved to {model_path}")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"[DEBUG] [Early Stopping] Triggered after {epoch} epochs.")
                break

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Temporal Pose Model from IMU Data")
    parser.add_argument("--data-dir", type=str, default="./data/processed", help="Root directory containing preprocessed subject folders.")
    parser.add_argument("--out-dir", type=str, default="./models", help="Directory to save weights.")
    
    parser.add_argument("--window-size", type=int, default=100, help="Temporal window size in frames (e.g., 100 frames = 0.5s at 200Hz).")
    parser.add_argument("--stride", type=int, default=20, help="Stride size for sliding window sequence extraction.")
    
    parser.add_argument("--hidden-dim", type=int, default=256, help="GRU hidden dimensions.")
    parser.add_argument("--num-layers", type=int, default=3, help="Number of stacked GRU layers.")
    
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size for training.")
    parser.add_argument("--epochs", type=int, default=100, help="Maximum training epochs.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial learning rate.")
    parser.add_argument("--patience", type=int, default=15, help="Early stopping patience.")
    parser.add_argument("--struct-weight", type=float, default=0.1, help="Weight factor for structural temporal variance loss.")
    parser.add_argument("--device", type=str, default="cuda", help="Target device (cuda/cpu).")
    
    args = parser.parse_args()
    train_model(args)