import os
import re
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from torch.utils.data import DataLoader

import sys
import importlib

sys.path.append(os.getcwd())

# Dynamically import the module using its string name
train_module = importlib.import_module("scripts.04_train_pose_model")

# Extract the needed classes and variables
TemporalPoseNetwork = train_module.TemporalPoseNetwork
IMUPoseDataset = train_module.IMUPoseDataset
TOTAL_INPUT_FEATURES = train_module.TOTAL_INPUT_FEATURES
TOTAL_OUTPUT_TARGETS = train_module.TOTAL_OUTPUT_TARGETS

# Import architecture and dataset logic directly from training script


def find_highest_index_subject(data_dir: Path) -> Path:
    """Isolates the holdout test directory based on maximum integer suffix."""
    dirs = [d for d in data_dir.iterdir() if d.is_dir()]
    max_idx = -1
    test_dir = None
    for d in dirs:
        try:
            numeric_part = ''.join(filter(str.isdigit, d.name))
            if numeric_part:
                idx = int(numeric_part)
                if idx > max_idx:
                    max_idx = idx
                    test_dir = d
        except ValueError:
            continue
    if test_dir is None:
        raise FileNotFoundError(f"[ERROR] No test directory isolated in {data_dir}.")
    return test_dir

def parse_model_params(model_name: str):
    """Extracts network hyperparameters from the standardized directory name."""
    pattern = r"win(\d+)_str(\d+)_hid(\d+)_lay(\d+)"
    match = re.search(pattern, model_name)
    if not match:
        raise ValueError(f"Directory {model_name} does not match parameter schema.")
    return {
        "window_size": int(match.group(1)),
        "stride": int(match.group(2)),
        "hidden_dim": int(match.group(3)),
        "num_layers": int(match.group(4))
    }

def evaluate_and_plot():
    """
    Executes inference across all sweep models.
    Computes MPJPE (Mean Per Joint Position Error).
    Generates joint-specific error plots per model and a global comparison plot.
    """
    data_root = Path("./data/processed")
    sweep_root = Path("./models/sweep")
    eval_out_dir = Path("./eval_results")
    eval_out_dir.mkdir(parents=True, exist_ok=True)
    
    test_subj = find_highest_index_subject(data_root)
    print(f"[DEBUG] [Eval] Target dataset: {test_subj.name}")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_dirs = [d for d in sweep_root.iterdir() if d.is_dir()]
    
    global_model_metrics = []

    sns.set_theme(style="whitegrid")

    for mdir in model_dirs:
        model_name = mdir.name
        weights_path = mdir / "best_model.pt"
        if not weights_path.exists():
            print(f"[WARN] [Eval] Missing weights for {model_name}. Skipping.")
            continue
            
        params = parse_model_params(model_name)
        print(f"[DEBUG] [Eval] Processing: {model_name}")
        
        # Initialize Dataset and DataLoader matching training configuration
        test_ds = IMUPoseDataset([test_subj], params["window_size"], params["stride"])
        test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)
        
        # Reconstruct Model
        model = TemporalPoseNetwork(
            input_dim=TOTAL_INPUT_FEATURES,
            hidden_dim=params["hidden_dim"],
            num_layers=params["num_layers"],
            output_dim=TOTAL_OUTPUT_TARGETS
        ).to(device)
        model.load_state_dict(torch.load(weights_path, map_location=device))
        model.eval()
        
        joint_errors = []
        
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)
                pred = model(x)
                
                # Calculate Euclidean distance per joint
                # pred/y shape: (Batch, Sequence, Joints, 3)
                error_vectors = pred - y
                euclidean_distances = torch.norm(error_vectors, dim=-1) # (Batch, Sequence, Joints)
                
                # Flatten batch and sequence dimensions to pool all joint predictions
                flat_distances = euclidean_distances.view(-1, 33).cpu().numpy()
                joint_errors.append(flat_distances)
                
        # Aggregate errors for this model
        all_errors = np.vstack(joint_errors) # Shape: (Total_Frames, 33)
        mean_error_per_joint = np.mean(all_errors, axis=0)
        overall_mean_error = np.mean(all_errors)
        
        global_model_metrics.append({
            "model_name": model_name,
            "overall_error": overall_mean_error,
            "params": params
        })
        
        # ---------------------------------------------------------
        # PLOT 1: Per-Joint Error Bar Chart for Current Model
        # ---------------------------------------------------------
        plt.figure(figsize=(14, 6))
        x_pos = np.arange(33)
        sns.barplot(x=x_pos, y=mean_error_per_joint, color="steelblue")
        plt.axhline(overall_mean_error, color="red", linestyle="--", label=f"Mean Error: {overall_mean_error:.4f}")
        
        plt.title(f"Joint Prediction Error Profile: {model_name}", fontsize=14, fontweight="bold")
        plt.xlabel("MediaPipe Joint Index (0-32)", fontsize=12)
        plt.ylabel("Mean Euclidean Error (GT Scale)", fontsize=12)
        plt.xticks(x_pos, rotation=90, fontsize=8)
        plt.legend()
        plt.tight_layout()
        
        plot_path = eval_out_dir / f"{model_name}_joint_errors.png"
        plt.savefig(plot_path, dpi=150)
        plt.close()
        print(f"[DEBUG] [Eval] Saved joint profile: {plot_path.name}")

    if not global_model_metrics:
        print("[ERROR] [Eval] No models evaluated. Terminating.")
        return

    # ---------------------------------------------------------
    # PLOT 2: Cross-Model Comparison
    # ---------------------------------------------------------
    df_metrics = pd.DataFrame(global_model_metrics)
    df_metrics = df_metrics.sort_values("overall_error", ascending=True)
    
    plt.figure(figsize=(12, max(6, len(df_metrics) * 0.4)))
    ax = sns.barplot(
        x="overall_error", 
        y="model_name", 
        data=df_metrics, 
        palette="viridis"
    )
    
    plt.title("Model Architecture Performance Comparison", fontsize=16, fontweight="bold")
    plt.xlabel("Overall Mean Per Joint Position Error (MPJPE)", fontsize=12)
    plt.ylabel("Hyperparameter Configuration", fontsize=12)
    
    # Annotate bars with exact error values
    for p in ax.patches:
        ax.annotate(f"{p.get_width():.4f}", 
                    (p.get_width(), p.get_y() + p.get_height() / 2.), 
                    ha='left', va='center', 
                    xytext=(5, 0), textcoords='offset points',
                    fontsize=10)
        
    plt.tight_layout()
    comp_plot_path = eval_out_dir / "00_global_model_comparison.png"
    plt.savefig(comp_plot_path, dpi=200)
    plt.close()
    
    # Save text log
    df_metrics.to_csv(eval_out_dir / "evaluation_metrics.csv", index=False)
    print(f"\n[DEBUG] [Eval] Global comparison generated: {comp_plot_path.name}")
    print(f"[DEBUG] [Eval] Best performing model: {df_metrics.iloc[0]['model_name']} (Error: {df_metrics.iloc[0]['overall_error']:.4f})")

if __name__ == "__main__":
    evaluate_and_plot()