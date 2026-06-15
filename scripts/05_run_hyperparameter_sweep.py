import subprocess
import itertools
from pathlib import Path
import pandas as pd
import re

# Hyperparameter grid configuration
WINDOW_SIZES = range(100, 1001, 200) # [100, 300, 500, 700, 900]
STRIDES = [20, 50, 100]             # Sliding context steps
HIDDEN_DIMS = [128, 256, 512]       # GRU hidden layer width
NUM_LAYERS = [2, 3, 4]              # GRU depth stack

def parse_best_loss_from_output(stdout_text: str) -> float:
    """
    Scans the stdout lines of the training subprocess to extract the final 
    best validation (test) loss achieved before early stopping or termination.

    Args:
        stdout_text (str): Raw stdout decoded string from the executed script.

    Returns:
        float: The isolated minimum test loss value, or float('inf') if parsing fails.
    """
    # Regex targets rows matching: [EPOCH XXX] Train Loss: X.XXXX | Test Loss: X.XXXX
    pattern = r"Test Loss:\s*([0-9.]+)"
    matches = re.findall(pattern, stdout_text)
    
    if not matches:
        return float('inf')
        
    # Convert matches to floats and extract the absolute minimum observed
    losses = [float(loss_str) for loss_str in matches]
    return min(losses)

def run_sweep():
    """
    Executes a serial grid search across permutations of network architecture 
    and slicing variables. Tracks performance telemetry and exports a centralized 
    CSV manifest detailing performance across variants.
    """
    base_out_dir = Path("./models/sweep")
    base_out_dir.mkdir(parents=True, exist_ok=True)
    summary_csv_path = base_out_dir / "sweep_results_summary.csv"
    
    combinations = list(itertools.product(WINDOW_SIZES, STRIDES, HIDDEN_DIMS, NUM_LAYERS))
    print(f"[DEBUG] [Runner] Initializing hyperparameter sweep. Total target runs: {len(combinations)}")
    
    # Structure array to build performance log DataFrame
    sweep_records = []
    
    for i, (ws, st, hd, nl) in enumerate(combinations):
        model_name = f"win{ws}_str{st}_hid{hd}_lay{nl}"
        run_out_dir = base_out_dir / model_name
        
        print(f"\n[DEBUG] [Runner] [{i+1}/{len(combinations)}] Starting execution configuration: {model_name}")
        
        cmd = [
            "python3", "scripts/04_train_pose_model.py",
            "--window-size", str(ws),
            "--stride", str(st),
            "--hidden-dim", str(hd),
            "--num-layers", str(nl),
            "--out-dir", str(run_out_dir),
            "--epochs", "50",
            "--patience", "10"
        ]
        
        try:
            # Capture stdout to allow structural log parsing without altering 04_train_pose_model.py file IO
            result = subprocess.run(cmd, check=True, capture_output=True, text=True)
            best_loss = parse_best_loss_from_output(result.stdout)
            status = "COMPLETED"
            print(f"[DEBUG] [Runner] Execution successful. Extracted Best Test Loss: {best_loss:.6f}")
            
        except subprocess.CalledProcessError as e:
            print(f"[ERROR] [Runner] Execution execution crashed for configuration: {model_name}")
            print(f"[ERROR] [Subprocess Stack]: {e.stderr}")
            best_loss = float('inf')
            status = f"FAILED (Exit Code {e.returncode})"
            
        # Append parameters and tracking variables
        record = {
            "model_name": model_name,
            "window_size": ws,
            "stride": st,
            "hidden_dim": hd,
            "num_layers": nl,
            "best_test_loss": best_loss,
            "status": status
        }
        sweep_records.append(record)
        
        # Incremental saving ensures logs are preserved if the overall process collapses mid-sweep
        df_summary = pd.DataFrame(sweep_records)
        df_summary.to_csv(summary_csv_path, index=False)
        print(f"[DEBUG] [Runner] Master execution log updated at: {summary_csv_path}")

    print(f"\n[DEBUG] [Runner] Sweep sequence finalized cleanly. Comprehensive logs located at {summary_csv_path}")

if __name__ == "__main__":
    run_sweep()