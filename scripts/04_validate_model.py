import torch
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm

# Import architecture and dataset classes from train script
from train import IMUPoseEstimator, HDF5Dataset, visibility_weighted_mse

BATCH_SIZE = 128
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "best_model.pth"
VAL_DATA_PATH = "validation_data.h5"

def validate():
    print(f"[DEBUG] Executing validation on: {DEVICE}")
    
    dataset = HDF5Dataset(VAL_DATA_PATH, augment=False)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
    
    model = IMUPoseEstimator().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    total_loss = 0.0
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for x, y, vis in tqdm(dataloader, desc="Evaluating"):
            x, y, vis = x.to(DEVICE), y.to(DEVICE), vis.to(DEVICE)
            
            pred = model(x)
            loss = visibility_weighted_mse(pred, y, vis)
            total_loss += loss.item()
            
            # Store for deeper metric analysis
            all_preds.append(pred.cpu().numpy())
            all_targets.append(y.cpu().numpy())

    avg_mse = total_loss / len(dataloader)
    rmse = np.sqrt(avg_mse)
    
    # Aggregate arrays: shape [Total_Samples, 33, 3]
    preds_arr = np.concatenate(all_preds, axis=0)
    targets_arr = np.concatenate(all_targets, axis=0)
    
    # Calculate Mean Per-Joint Position Error (MPJPE)
    # Euclidean distance per joint per frame
    l2_distances = np.linalg.norm(preds_arr - targets_arr, axis=2) 
    mpjpe = np.mean(l2_distances)
    
    print("-" * 30)
    print("VALIDATION METRICS")
    print("-" * 30)
    print(f"Overall MSE:   {avg_mse:.6f}")
    print(f"Overall RMSE:  {rmse:.6f}")
    print(f"Global MPJPE:  {mpjpe:.6f} (Euclidean distance in coordinate scale)")

if __name__ == "__main__":
    validate()