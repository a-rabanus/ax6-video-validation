import argparse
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
import matplotlib.animation as animation
import random
import json

MP_POSE_CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10), (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19), (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20), (11, 23), (12, 24), (23, 24), (23, 25), (24, 26), (25, 27), (26, 28), (27, 29), (28, 30), (29, 31), (30, 32), (27, 31), (28, 32)]

class IMUPoseEstimator(nn.Module):
    def __init__(self, in_channels, hidden_size, num_layers, dropout, out_nodes, out_dims):
        super().__init__()
        self.out_nodes = out_nodes
        self.out_dims = out_dims
        
        self.rnn = nn.GRU(
            input_size=in_channels,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )
        
        self.head = nn.Sequential(
            nn.Linear(hidden_size * 2, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, out_nodes * out_dims)
        )

    def forward(self, x):
        out, _ = self.rnn(x)
        out = self.head(out)
        return out.view(x.size(0), x.size(1), self.out_nodes, self.out_dims)

class HDF5Dataset(Dataset):
    def __init__(self, h5_path, source_dir=None, subjects=None, augment=False, seq_len=250, stride=125):
        self.h5_path = h5_path
        self.augment = augment
        self.seq_len = seq_len
        self.stride = stride
        self.file = None
        
        if not os.path.exists(h5_path) and source_dir and subjects:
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

            for start in range(0, min_len - self.seq_len + 1, self.stride):
                end = start + self.seq_len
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

def kinematic_loss(pred, target, vis, lambda_vel=0.1):
    pos_loss = ((pred - target) ** 2 * vis).mean()
    vel_pred = pred[:, 1:, :, :] - pred[:, :-1, :, :]
    vel_target = target[:, 1:, :, :] - target[:, :-1, :, :]
    vel_loss = ((vel_pred - vel_target) ** 2 * vis[:, 1:, :, :]).mean()
    return pos_loss + lambda_vel * vel_loss

def animate_inference(model, dataset, epoch, export_dir, device):
    model.eval()
    idx = random.randint(0, len(dataset) - 1)
    with torch.no_grad():
        x, y, _ = dataset[idx]
        pred = model(x.unsqueeze(0).to(device)).cpu().squeeze(0).numpy()
        gt = y.numpy()

    fig = plt.figure(figsize=(12, 6))
    ax_gt = fig.add_subplot(121, projection='3d')
    ax_pred = fig.add_subplot(122, projection='3d')

    def update(frame):
        ax_gt.clear()
        ax_pred.clear()

        ax_gt.set_title(f"Ground Truth | Frame {frame}")
        ax_pred.set_title(f"Prediction Epoch {epoch} | Frame {frame}")

        for ax in [ax_gt, ax_pred]:
            ax.set_xlim([-1.5, 1.5])
            ax.set_ylim([-1.5, 1.5])
            ax.set_zlim([-1.5, 1.5])
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
            ax.set_zlabel('Z')
            ax.view_init(elev=20, azim=45, roll=-90)

        ax_gt.scatter(gt[frame, :, 0], gt[frame, :, 1], gt[frame, :, 2], c='blue', s=15)
        ax_pred.scatter(pred[frame, :, 0], pred[frame, :, 1], pred[frame, :, 2], c='red', s=15)

        for start, end in MP_POSE_CONNECTIONS:
            ax_gt.plot([gt[frame, start, 0], gt[frame, end, 0]],
                       [gt[frame, start, 1], gt[frame, end, 1]],
                       [gt[frame, start, 2], gt[frame, end, 2]], 'b-', alpha=0.6)
            ax_pred.plot([pred[frame, start, 0], pred[frame, end, 0]],
                         [pred[frame, start, 1], pred[frame, end, 1]],
                         [pred[frame, start, 2], pred[frame, end, 2]], 'r-', alpha=0.6)

    ani = animation.FuncAnimation(fig, update, frames=gt.shape[0], interval=20)
    out_path = export_dir / f"eval_epoch_{epoch}.gif"
    ani.save(out_path, writer='pillow', fps=50)
    plt.close()

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    export_dir = Path(f"./model_export/seq{args.seq_len}_hid{args.hidden_size}_drop{args.dropout}_lr{args.lr}")
    export_dir.mkdir(parents=True, exist_ok=True)
    
    with open(export_dir / "config.json", "w") as f:
        json.dump(vars(args), f, indent=4)

    processed_dir = Path("./data/processed")
    all_subjects = [d.name for d in processed_dir.iterdir() if d.is_dir()]
    
    random.shuffle(all_subjects)
    split_idx = int(len(all_subjects) * 0.8)
    train_subs = all_subjects[:split_idx]
    test_subs = all_subjects[split_idx:]
    
    with open(export_dir / "split_info.json", "w") as f:
        json.dump({"train": train_subs, "test": test_subs}, f, indent=4)

    train_h5 = export_dir / "train_split.h5"
    test_h5 = export_dir / "test_split.h5"

    train_dataset = HDF5Dataset(train_h5, source_dir=processed_dir, subjects=train_subs, augment=True, seq_len=args.seq_len, stride=args.stride)
    test_dataset = HDF5Dataset(test_h5, source_dir=processed_dir, subjects=test_subs, augment=False, seq_len=args.seq_len, stride=args.stride)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    model = IMUPoseEstimator(
        in_channels=24, 
        hidden_size=args.hidden_size, 
        num_layers=args.num_layers, 
        dropout=args.dropout, 
        out_nodes=33, 
        out_dims=3
    ).to(device)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = GradScaler()
    best_loss = float('inf')
    patience_counter = 0

    log_file = open(export_dir / "training_log.csv", "w")
    log_file.write("epoch,train_loss,test_loss\n")

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_train_loss = 0
        for x, y, vis in tqdm(train_loader, desc=f"Epoch {epoch}"):
            x, y, vis = x.to(device), y.to(device), vis.to(device)
            optimizer.zero_grad(set_to_none=True)
            with autocast():
                pred = model(x)
                loss = kinematic_loss(pred, y, vis, lambda_vel=args.lambda_vel)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_train_loss += loss.item()

        model.eval()
        total_test_loss = 0
        with torch.no_grad():
            for x, y, vis in test_loader:
                x, y, vis = x.to(device), y.to(device), vis.to(device)
                pred = model(x)
                total_test_loss += kinematic_loss(pred, y, vis, lambda_vel=args.lambda_vel).item()
        
        avg_train_loss = total_train_loss / len(train_loader)
        avg_test_loss = total_test_loss / len(test_loader)
        print(f"Epoch {epoch} | Train Loss: {avg_train_loss:.4f} | Test Loss: {avg_test_loss:.4f}")
        
        log_file.write(f"{epoch},{avg_train_loss:.4f},{avg_test_loss:.4f}\n")
        log_file.flush()

        if epoch % 5 == 0:
            animate_inference(model, test_dataset, epoch, export_dir, device)

        if avg_test_loss < best_loss:
            best_loss = avg_test_loss
            torch.save(model.state_dict(), export_dir / "best_model.pth")
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= args.patience: 
                print(f"[INFO] Early stopping triggered at epoch {epoch}.")
                break

    log_file.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Bi-Directional GRU for IMU to Pose Estimation.")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--seq_len", type=int, default=250)
    parser.add_argument("--stride", type=int, default=125)
    parser.add_argument("--hidden_size", type=int, default=256)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--lambda_vel", type=float, default=0.1, help="Weight for velocity consistency loss.")
    
    args = parser.parse_args()
    train(args)