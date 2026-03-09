import pandas as pd
from pathlib import Path

def check_subject(subj_name):
    print(f"\n--- DIAGNOSIS FOR: {subj_name} ---")
    
    base_dir = Path("data/processed") / subj_name
    
    # 1. Video Ground Truth Check
    gt_path = base_dir / "ground_truth_3d.csv"
    if gt_path.exists():
        df_gt = pd.read_csv(gt_path)
        t_start = df_gt['time'].min()
        t_end = df_gt['time'].max()
        print(f"VIDEO (Ground Truth):")
        print(f"  Start: {t_start:.2f}s")
        print(f"  End:   {t_end:.2f}s")
        print(f"  Duration: {t_end - t_start:.2f}s")
        print(f"  Rows: {len(df_gt)}")
    else:
        print("  ERROR: ground_truth_3d.csv not found!")

    # 2. Sensor Check
    sensors = ["left_wrist", "left_ankle"] 
    
    for loc in sensors:
        csv_path = base_dir / f"{loc}_aligned.csv"
        if csv_path.exists():
            print(f"\nSENSOR ({loc}):")
            try:
                df = pd.read_csv(csv_path)
                t_col = 't' if 't' in df.columns else df.columns[0]
                
                t_min = df[t_col].min()
                t_max = df[t_col].max()
                
                print(f"  Start: {t_min:.2f}s")
                print(f"  End:   {t_max:.2f}s")
                print(f"  Duration: {t_max - t_min:.2f}s")
                print(f"  Rows: {len(df)}")
                
                # Value check - is the data non-zero?
                x_mean = df['x'].abs().mean()
                if x_mean == 0:
                    print("  WARNING: All x-values are 0.0!")
                else:
                    print(f"  Values ok (Mean |x|: {x_mean:.2f})")
                    
            except Exception as e:
                print(f"  Error reading: {e}")
        else:
            print(f"\nSENSOR ({loc}): Not found!")

if __name__ == "__main__":
    check_subject("subject_1")