# ax6-video-validation

Video- and sensor-based validation pipeline for **jump-synchronized AX6 recordings** and **future move recognition**.

This repository is designed for:
- extracting pose skeletons from video using MediaPipe
- synchronizing AX6 sensors to video using **jump events**
- visually verifying synchronization quality
- inspecting video and reconstructed skeleton **side by side**
- preparing aligned data for later **move recognition** experiments

The current focus is **offline validation and alignment**, not real-time inference.

---

## Repository structure

```text
ax6-video-validation/
  01_extract_skeleton.py
  02_multi_jump_sync.py
  02_sync_sensors.py
  02_sync_smart.py
  03_plot_sync.py
  05_visualize_overlay.py
  check_skeletons.py
  test_mp.py
  README.md
  requirements.txt
  .gitignore
  LICENSE
```

---

## Main idea

The repository currently follows this logic:

1. **Extract a skeleton from video**
2. **Use jump events to synchronize AX6 sensor data to the video**
3. **Verify whether the synchronization is plausible**
4. **Inspect the original video and reconstructed skeleton visually**
5. **Use the synchronized outputs later for move recognition**

This makes the repository especially useful as a validation layer before training any ML model.

---

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

# 1. Extract skeleton from video

## Script
- `01_extract_skeleton.py`

## Purpose
This script processes a video with **MediaPipe Pose**, extracts 3D pose landmarks,
interpolates missing data, smooths the trajectories, and exports a skeleton-based
reference file such as `ground_truth_3d.csv`.

## Usage
```bash
python 01_extract_skeleton.py
```

## Output
Typical output:
- `ground_truth_3d.csv`

Use this as your video-based reference for later synchronization and visual inspection.

---

# 2. Synchronize AX6 sensors with video using jump events

The synchronization step assumes that the participant performs **clear jump events**
that are visible in the video and detectable in the sensor data.

## Recommended main script
- `02_multi_jump_sync.py`

This is the most robust synchronization script in the current repository.
It detects multiple candidate peaks in both video and IMU signals, estimates an
initial offset, and refines alignment using a robust regression strategy.

## Usage
```bash
python 02_multi_jump_sync.py
```

## Alternative scripts
- `02_sync_sensors.py`  
  Manual jump-based synchronization using known video jump times.
- `02_sync_smart.py`  
  Window-constrained synchronization using predefined jump timing assumptions.

Use these only if the multi-jump approach does not work well for a specific recording.

---

# 3. Verify synchronization quality

After synchronization, always check whether video motion and sensor motion
are aligned well enough.

## Recommended script
- `03_plot_sync.py`

This script compares:
- motion energy derived from the video skeleton
- motion energy derived from synchronized IMU signals

## Usage
```bash
python 03_plot_sync.py
```


## Purpose
Use these verification plot to check:
- whether the global timing looks plausible
- whether jump events line up
- whether the aligned sensor traces match the expected motion structure


---

# 4. Inspect video and skeleton side by side

## Script
- `05_visualize_overlay.py`

## Purpose
This script opens an interactive visualization that shows:
- the original video
- the reconstructed skeleton representation

side by side.

## Usage
```bash
python 05_visualize_overlay.py
```

## Why this matters
This is the most important qualitative validation step.

Use it to check:
- whether MediaPipe extracted the body pose correctly
- whether the motion sequence makes sense visually
- whether the skeleton timing matches the participant's movement
- whether the video is good enough to use as a reference for move recognition

---

# 5. Quick skeleton sanity check

## Script
- `check_skeletons.py`

## Purpose
A lightweight check that loads the exported skeleton data and renders a static
frame or skeleton preview.

## Usage
```bash
python check_skeletons.py
```

Use this before doing any full synchronization if you only want to confirm that
pose extraction worked.

---

## Recommended workflow

For one new recording session, the practical workflow is:

1. Record one participant with:
   - AX6 sensors
   - one video camera
   - visible jump events for synchronization

2. Run:
   - `01_extract_skeleton.py`

3. Synchronize sensors to video:
   - preferably `02_multi_jump_sync.py`

4. Verify alignment:
   - `03_plot_sync.py`

5. Inspect side by side:
   - `05_visualize_overlay.py`

6. Only after validation:
   - use the synchronized data for feature extraction or move recognition

---

## Recording recommendations

For reliable validation:
- keep the **full body visible**
- use a **stable camera**
- avoid strong occlusions
- include **clear jump events**
- make sure AX6 placement is consistent across participants

---

## Current scope

Implemented:
- MediaPipe-based skeleton extraction
- jump-based sensor/video synchronization
- synchronization verification plots
- side-by-side video/skeleton inspection

Planned / future:
- move segmentation
- move labels
- model training for move recognition
- cross-subject evaluation
- real-time inference
