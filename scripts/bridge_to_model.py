"""
Loads standardized sensor CSV files, aligns their lengths, converts units,
and builds a ready-to-use tensor for model inference or training input.
"""
import pandas as pd
import numpy as np
import torch
import json
from pathlib import Path

# CONFIG
INPUT_DIR = Path("out") # Where 00_prepare_AX6.py saves files
OUTPUT_FILE = "real_world_tensor.pt"

def load_and_sync(sensor_files):
    # Load data
    data = {}
    min_len = float('inf')
    
    # 1. Read CSVs
    for joint, filename in sensor_files.items():
        path = INPUT_DIR / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}. Run 00_prepare_AX6.py first.")
        
        df = pd.read_csv(path)
        # Convert g to m/s^2 (The transformer was trained on m/s^2)
        # 00_prepare_AX6.py normalizes to g, so multiply by 9.81
        acc = df[['x', 'y', 'z']].values * 9.81
        data[joint] = acc
        if len(acc) < min_len:
            min_len = len(acc)

    # 2. Align lengths (Truncate to shortest stream)
    print(f"Truncating all sensors to {min_len} frames...")
    tensor_list = []
    # Order MUST match training: Wrist L, Wrist R, Ankle L, Ankle R
    order = ["left_wrist", "right_wrist", "left_ankle", "right_ankle"]
    
    for joint in order:
        tensor_list.append(data[joint][:min_len])

    # Stack: (Seq_Len, 4, 3) -> Flatten to (Seq_Len, 12)
    inputs = np.stack(tensor_list, axis=1).reshape(min_len, -1)
    
    return torch.FloatTensor(inputs)

if __name__ == "__main__":
    sensors = {
        "left_wrist": "left_wrist.csv",
        "right_wrist": "right_wrist.csv",
        "left_ankle": "left_ankle.csv",
        "right_ankle": "right_ankle.csv"
    }
    
    tensor = load_and_sync(sensors)
    torch.save(tensor, OUTPUT_FILE)
    print(f"Saved ready-to-inference tensor: {OUTPUT_FILE} {tensor.shape}")