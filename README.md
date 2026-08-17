# ENACT Sensor Processing Pipelines

This repository contains the three scripts used to prepare ENACT sensor data, calibrate the sensors, and train reference-free drift detectors.

## Files

| File | Purpose |
| --- | --- |
| `PlotOwnSensor.py` | Recovers timestamps, combines raw CSV files, calculates hourly averages, downloads Irceline reference data, and creates plots. |
| `Calibration_pipeline.ipynb` | Trains calibration models using the hourly sensor and reference data, then evaluates transfer to other devices. |
| `Drift_Detection_pipeline.ipynb` | Trains and evaluates reference-free drift detectors using the higher-resolution combined sensor data. |

## Setup

Install Python 3 and the required packages:

```bash
pip install pandas numpy matplotlib seaborn requests scikit-learn joblib torch jupyter
```

The scripts use paths relative to this repository. The expected directory structure is:

```text
workspace/
├── README.md
├── preprocessing/
│   ├── Preprocessing.py
├── scripts/
│   ├── Calibration_pipeline.ipynb
│   └── Drift_Detection_pipeline.ipynb
├── SensingFiles/
│   ├── Halle_1/
│   ├── Halle_2/
│   ├── Ukkel_1/
│   └── Ukkel_2/
├── results/
```

Each device directory under `SensingFiles` can contain multiple raw CSV files.

## Usage

### 1. Preprocess all devices

In `Preprocessing.py`, configure the parent directories:

```python
input_directory = '../SensingFiles/'
output_directory = '../PreprocessedFiles/'
```

Run:

```bash
python Preprocessing.py
```

The script processes every device directory separately. Halle devices use the Sint-Pieters-Leeuw reference station, while Ukkel devices use the Uccle station. Unknown device names use Uccle by default.

The main outputs for each device are:

```text
PreprocessedFiles/<device>/combined_data_all_files.csv
PreprocessedFiles/<device>/average_data_all_files.csv
```

- `combined_data_all_files.csv` contains the recovered, concatenated sensor data.
- `average_data_all_files.csv` contains hourly averages and Irceline reference measurements.

An internet connection is required when downloading Irceline data.

### 2. Run sensor calibration

Open `Calibration_pipeline.ipynb` and set:

```python
train_device = 'Halle_1'
test_placement = 'middle'       # start, middle, end, or monthly
USE_SAVED_MODELS = False       # True to reuse previously trained models
```

Run the notebook from top to bottom. It loads `average_data_all_files.csv` for every available device, trains on `train_device`, and evaluates calibration transfer to the other devices.

New model files are written under `../saved_models_temp/<device>/`. Review the results before copying approved models to the permanent `../saved_models/<device>/` directory or saving `../results/results_manager.pkl` from the final cell.

### 3. Run drift detection

Open `Drift_Detection_pipeline.ipynb` and set:

```python
device = 'Halle_1'
selected_model = 'GradientBoosting'
test_placement = 'middle'      # start, middle, end, or monthly
skip_training = False
```

Run the notebook from top to bottom for the first device. It loads and preprocesses `combined_data_all_files.csv` for all devices, then trains and optimizes detectors for the selected device.

Results accumulate in memory so they can be visualized across devices. Detector files are written under `../saved_models_noref_temp/<device>/`. Save the aggregate results only after reviewing them by enabling the save command in the final notebook cell.

## Notes

- Run the scripts from the repository directory so the `../` paths resolve correctly.
- Raw data, generated plots, models, and result files are deployment artifacts and should normally remain outside Git.
- Keep device directory names consistent, for example `Halle_1` and `Ukkel_1`, because they are used as device identifiers throughout the pipelines.
