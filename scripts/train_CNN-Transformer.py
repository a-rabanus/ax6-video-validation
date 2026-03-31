import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler
import h5py
import numpy as np
import pandas as pd
from tqdm import tqdm
import os
from pathlib import Path
import matplotlib.pyplot as plt
import random

# --- CONFIGURATION ---
BATCH_SIZE = 64
SEQ_LEN = 250       
IN_CHANNELS = 24    # 4 sensors * 6 axes (acc_xyz, gyr_xyz)
OUT_NODES = 33
OUT_DIMS = 3
HIDDEN_SIZE = 256   
NUM_LAYERS = 2      
DROPOUT = 0.3
EPOCHS = 50
PATIENCE = 7
STRIDE = 125        
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- MODEL ARCHITECTURE ---
class IMUPoseEstimator(nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn = nn.GRU(
            input_size=IN_CHANNELS,
            hidden_size=HIDDEN_SIZE,
            num_layers=NUM_LAYERS,
            batch_first=True,
            dropout=DROPOUT if NUM_LAYERS > 1 else 0,
            bidirectional=True
        )
        
        self.head = nn.Sequential(
            nn.Linear(HIDDEN_SIZE * 2, 256),
            nn.GELU(),
            nn.Dropout(DROPOUT),
            nn.Linear(256, OUT_NODES * OUT_DIMS)
        )

    def forward(self, x):
        out, _ = self.rnn(x)
        out = self.head(out)
        return out.view(x.size(0), x.size(1), OUT_NODES, OUT_DIMS)

# --- SUBJECT-AWARE DATA LOADER ---
class HDF5Dataset(Dataset):
    def __init__(self, h5_path, source_dir=None, subjects=None, augment=False):
        self.h5_path = h5_path
        self.augment = augment
        self.file = None
        
        if not os.path.exists(h5_path) and source_dir and subjects:
            print(f"[INFO] {h5_path} not found. Parsing {len(subjects)} subjects...")
            self._parse_processed_csvs(source_dir, h5_path, subjects)

        with h5py.File(h5_path, 'r') as f:
            self.length = f['imu'].shape[0]

    def _parse_processed_csvs(self, source_dir, export_path, subjects):
        all_imu_windows = []
        all_pose_windows = []
        all_vis_windows = []
        sensor_names = ["left_wrist", "right_wrist", "left_ankle", "right_ankle"]

        for subj_id in tqdm(subjects, desc="Processing Subjects"):
            subj_folder = Path(source_dir) / subj_id
            if not subj_folder.exists(): continue
            
            gt_file = list(subj_folder.glob("*_normalized.csv"))
            if not gt_file: continue
            df_gt = pd.read_csv(gt_file[0])
            
            sensor_dfs = []
            for name in sensor_names:
                csv_path = subj_folder / f"{name}_aligned_50hz.csv"
                if not csv_path.exists(): break 
                sensor_dfs.append(pd.read_csv(csv_path))
            
            if len(sensor_dfs) < 4: continue 

            min_len = min(len(df_gt), *[len(df) for df in sensor_dfs])
            pose_cols = [f'j{i}_{d}' for i in range(33) for d in ['x', 'y', 'z']]
            pose_data = df_gt[pose_cols].values[:min_len].reshape(-1, 33, 3)
            
            imu_cols = ["acc_x", "acc_y", "acc_z", "gyr_x", "gyr_y", "gyr_z"]
            imu_data = np.concatenate([df[imu_cols].values[:min_len] for df in sensor_dfs], axis=1)
            vis_data = np.ones((pose_data.shape[0], 33, 1))

            for start in range(0, min_len - SEQ_LEN + 1, STRIDE):
                end = start + SEQ_LEN
                all_imu_windows.append(imu_data[start:end])
                all_pose_windows.append(pose_data[start:end])
                all_vis_windows.append(vis_data[start:end])

        if not all_imu_windows:
            raise ValueError(f"No valid data found for subjects: {subjects}")

        with h5py.File(export_path, 'w') as f:
            f.create_dataset('imu', data=np.stack(all_imu_windows).astype('f4'))
            f.create_dataset('pose', data=np.stack(all_pose_windows).astype('f4'))
            f.create_dataset('vis', data=np.stack(all_vis_windows).astype('f4'))

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        if self.file is None:
            self.file = h5py.File(self.h5_path, 'r')
            self.x_data = self.file['imu']
            self.y_data = self.file['pose']
            self.vis_data = self.file['vis']
            
        x = torch.tensor(self.x_data[idx], dtype=torch.float32)
        y = torch.tensor(self.y_data[idx], dtype=torch.float32)
        vis = torch.tensor(self.vis_data[idx], dtype=torch.float32)
        
        if self.augment:
            x += torch.randn_like(x) * 0.005
            
        return x, y, vis

# --- UTILS ---
def visibility_weighted_mse(pred, target, vis):
    return ((pred - target) ** 2 * vis).mean()

def plot_inference(model, dataset, epoch):
    model.eval()
    idx = random.randint(0, len(dataset) - 1)
    with torch.no_grad():
        x, y, _ = dataset[idx]
        pred = model(x.unsqueeze(0).to(DEVICE)).cpu().squeeze(0).numpy()
        gt = y.numpy()

    # Plot Left Wrist (J15) Vertical Movement (Y-axis)
    joint_idx = 15
    plt.figure(figsize=(10, 4))
    plt.plot(gt[:, joint_idx, 1], label='GT Left Wrist Y', color='blue', linestyle='--')
    plt.plot(pred[:, joint_idx, 1], label='Pred Left Wrist Y', color='red', alpha=0.7)
    plt.title(f"Epoch {epoch} Inference Check (Subject Window {idx})")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(f"eval_epoch_{epoch}.png")
    plt.close()

# --- TRAINING ---
def train():
    processed_dir = Path("./data/processed")
    all_subjects = [d.name for d in processed_dir.iterdir() if d.is_dir()]
    
    random.shuffle(all_subjects)
    split_idx = int(len(all_subjects) * 0.8)
    train_subs = all_subjects[:split_idx]
    test_subs = all_subjects[split_idx:]
    
    print(f"[INFO] Train Subjects: {train_subs}")
    print(f"[INFO] Test Subjects: {test_subs}")

    train_dataset = HDF5Dataset("train_split.h5", source_dir=processed_dir, subjects=train_subs, augment=True)
    test_dataset = HDF5Dataset("test_split.h5", source_dir=processed_dir, subjects=test_subs, augment=False)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = IMUPoseEstimator().to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scaler = GradScaler()
    best_loss = float('inf')
    patience = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_train_loss = 0
        for x, y, vis in tqdm(train_loader, desc=f"Epoch {epoch}"):
            x, y, vis = x.to(DEVICE), y.to(DEVICE), vis.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            with autocast():
                pred = model(x)
                loss = visibility_weighted_mse(pred, y, vis)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_train_loss += loss.item()

        model.eval()
        total_test_loss = 0
        with torch.no_grad():
            for x, y, vis in test_loader:
                x, y, vis = x.to(DEVICE), y.to(DEVICE), vis.to(DEVICE)
                pred = model(x)
                total_test_loss += visibility_weighted_mse(pred, y, vis).item()
        
        avg_test_loss = total_test_loss / len(test_loader)
        print(f"Epoch {epoch} | Train Loss: {total_train_loss/len(train_loader):.4f} | Test Loss: {avg_test_loss:.4f}")
        
        if epoch % 5 == 0:
            plot_inference(model, test_dataset, epoch)

        if avg_test_loss < best_loss:
            best_loss = avg_test_loss
            torch.save(model.state_dict(), "best_model.pth")
            patience = 0
        else:
            patience += 1
            if patience >= PATIENCE: break

if __name__ == "__main__":
    train()