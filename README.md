# ax6-video-validation

Validation pipeline for dance and movement recordings using **video** and **AX6 sensors**.

This repository is used to:
- inspect pose extraction from video
- compare video-based movement with AX6 sensor recordings
- segment long recordings into clips using clap events
- estimate steps and BPM
- extract interpretable motion features
- generate dashboards for quick validation

The current focus is **offline validation**, not real-time inference.

---

## Repository structure

```text
ax6-video-validation/
  scripts/
    prepare_ax6.py
    run_video_pipeline.py
    analyzer_pipeline.py
    segment_by_claps.py
    run_viz_bpm.py
    interpret_features.py
    make_dashboard.py
    visualize_overlay.py
    check_skeletons.py
  configs/
    ax6_map.example.json
  data/
    raw/
    processed/
  README.md
  requirements.txt
  .gitignore
  LICENSE
```

---

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

# 1. Video validation workflow

Use this first if you want to check whether the video recording is usable and whether the extracted skeleton makes sense.

## Step 1: Run the video pipeline

```bash
python scripts/run_video_pipeline.py
```

This uses `analyzer_pipeline.py` internally to:
- process a video with MediaPipe Pose
- mark synchronization events
- export joint trajectories
- export a step report

Typical outputs:
- `out/step_report.json`
- `out/left_ankle.csv`
- `out/right_ankle.csv`
- `out/left_wrist.csv`
- `out/right_wrist.csv`

## Step 2: Check skeleton quality

```bash
python scripts/check_skeletons.py
```

Use this to confirm:
- the full body is visible
- pose extraction worked correctly
- the skeleton geometry looks plausible

## Step 3: View video and skeleton side by side

```bash
python scripts/visualize_overlay.py
```

This opens an interactive view showing:
- the original video
- the reconstructed pose skeleton

Use this for:
- qualitative validation
- checking whether pose extraction is reasonable
- visually comparing timing and movement structure

## Recommended recording conditions

For reliable video validation:
- keep the full body inside the frame
- use a stable camera position
- avoid strong occlusions
- make start and end clap events clearly visible

---

# 2. AX6 validation workflow

Use this workflow when you want to analyze AX6 recordings directly.

## Step 1: Prepare AX6 data

Create a mapping file such as:

```json
{
  "LA": "data/raw/example_left_ankle.csv",
  "RA": "data/raw/example_right_ankle.csv",
  "LW": "data/raw/example_left_wrist.csv",
  "RW": "data/raw/example_right_wrist.csv"
}
```

Save it as `configs/ax6_map.json`.

Then run:

```bash
python scripts/prepare_ax6.py \
  --map configs/ax6_map.json \
  --outdir data/processed/example_clip/out \
  --auto_claps
```

Output:
- `left_ankle.csv`
- `right_ankle.csv`
- `left_wrist.csv`
- `right_wrist.csv`
- `step_report.json`

## Step 2: Optional — segment a long session

If one recording contains multiple clips:

```bash
python scripts/segment_by_claps.py \
  --map configs/ax6_map.json \
  --outroot data/processed/example_session \
  --labels calib,clip_a,clip_b
```

Output:
- one folder per clip
- `clips_index.csv`

## Step 3: Estimate BPM and extract features

```bash
python scripts/run_viz_bpm.py \
  --steps data/processed/example_clip/out/step_report.json \
  --left  data/processed/example_clip/out/left_ankle.csv \
  --right data/processed/example_clip/out/right_ankle.csv \
  --left_wrist  data/processed/example_clip/out/left_wrist.csv \
  --right_wrist data/processed/example_clip/out/right_wrist.csv \
  --outdir data/processed/example_clip/out_viz \
  --win 3.0 --hop 1.0
```

Output:
- `plot_ankle.png`
- `bpm_estimate.csv`
- `summary.txt`
- `features_windows.csv`

## Step 4: Interpret features

```bash
python scripts/interpret_features.py \
  --infile data/processed/example_clip/out_viz/features_windows.csv \
  --outdir data/processed/example_clip/out_viz
```

## Step 5: Build a dashboard

```bash
python scripts/make_dashboard.py \
  --features data/processed/example_clip/out_viz/features_windows.csv \
  --steps   data/processed/example_clip/out/step_report.json \
  --bpm_csv data/processed/example_clip/out_viz/bpm_estimate.csv \
  --summary data/processed/example_clip/out_viz/summary.txt \
  --outdir  data/processed/example_clip/dashboard \
  --tag example_clip
```

---

## Current outputs

The current validation pipeline focuses on:
- step BPM
- inferred beat BPM
- regularity
- off-beat index
- vertical / lateral energy ratio
- wrist jerk
- visual plausibility of skeleton motion

These outputs are intended for validation and later machine learning input.

---

## What is implemented

Implemented:
- robust AX6 CSV loading
- support for headerless AX6 CSV files
- clap-based segmentation
- step and BPM estimation
- feature extraction
- dashboard generation
- MediaPipe-based video pipeline
- side-by-side video/skeleton inspection

Not yet fully implemented:
- final classifier training
- cross-subject evaluation
- real-time streaming
- full training pipeline
