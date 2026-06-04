This repository is designed for:
- extracting pose skeletons from video using MediaPipe
- synchronizing AX6 sensors to video using **jump events**
- visually verifying synchronization quality
- inspecting video and reconstructed skeleton **side by side**
- preparing aligned data for later **move recognition** experiments

This repository is an automated data processing pipeline designed to synchronize 3D human pose data extracted from standard video with raw IMU data from AX6 wearable sensors. It relies on signal processing techniques (specifically, cross-correlation of motion envelopes) to align the two different data modalities in time.

### 1. Setup and Expected Structure

To set up the project, you will need to create a Python virtual environment and install the dependencies from `requirements.txt`.

```bash
pip install -r requirements.txt

```

Based on how the scripts traverse directories, the pipeline expects a very specific data structure to function. You will need to place your raw data like this:

```text
data/
└── raw/
    └── subject_1/
        ├── video.mp4                 # Can be .mp4, .mov, or .MOV
        ├── subject_1_LW.csv          # Left Wrist AX6 data
        ├── subject_1_RW.csv          # Right Wrist AX6 data
        ├── subject_1_LA.csv          # Left Ankle AX6 data
        └── subject_1_RA.csv          # Right Ankle AX6 data

```

### 2. The Processing Pipeline (Stage by Stage)

The workflow consists of sequential scripts that process the raw data and output aligned files into a `data/processed/<subject_name>/` directory.

#### **Stage 1: Skeleton Extraction (`01_extract_skeleton.py`)**

* **What it needs:** A raw video file in the `data/raw/<subject>/` folder.
* **What it does:** It uses a multiprocessing pool to read the video frame-by-frame and passes it through Google's MediaPipe Pose model. It extracts 33 3D joint landmarks (`x, y, z` and `visibility`) for every frame.
* **Data Science mechanics:** It handles missing frames using linear interpolation (up to 30 frames) and smooths the 3D trajectories using a Butterworth low-pass filter (6.0 Hz cutoff) to remove high-frequency jitter.
* **Output:** A `ground_truth_3d.csv` file containing the smoothed skeleton time-series data.

#### **Stage 2: Sensor Synchronization (`02_multi_jump_sync.py`)**

* **What it needs:** The `ground_truth_3d.csv` from Stage 1 and the raw AX6 sensor CSVs.
* **What it does:** This is the core alignment engine. It synchronizes the IMU data with the video data by looking for matching spikes in motion (like jumps).
* **Data Science mechanics:** 1. It calculates a "motion envelope" for the video by deriving velocity from the 3D joint positions.
2. It calculates a matching motion envelope for the IMU data using the dynamic magnitude of the acceleration.
3. Both signals are resampled to a common 500Hz frequency and low-pass filtered.
4. It uses 1D cross-correlation (`scipy.signal.correlate`) to find the optimal time lag (offset) between the video and the IMU signals.
* **Output:** Time-shifted IMU data saved as `<sensor>_aligned.csv` and a `sync_verification_plot.png` so you can visually check the cross-correlation confidence.

#### **Stage 3: Validation & Quality Assurance**

The remaining scripts are built to help you debug and verify the quality of the automated extraction and alignment.

* **`debug_check.py`**: A quick diagnostic tool that prints out the start/end times, total duration, and row counts of the extracted video and aligned IMU CSVs to ensure data isn't missing or truncated.
* **`check_skeletons.py`**: Reads the `ground_truth` CSV and plots a static 2D scatter plot of the skeleton for a single frame. It connects the 33 joints with lines so you can quickly verify that the skeleton extraction didn't output a mangled mess.
* **`05_visualize_overlay.py`**: An interactive OpenCV visualization tool. It plays the original video side-by-side with a 2D rendering of the extracted skeleton. It includes scrubbing controls (skip forward/backward) so you can visually QA the exact timing of the movements.
