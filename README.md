# ENACT Sensor Processing Pipelines

This repository contains the preprocessing, sensor-calibration, and reference-free drift-detection pipelines developed for the ENACT multi-modal environmental sensing platform.

## Repository Structure

| File | Purpose |
| --- | --- |
| `PlotOwnSensor.py` | Preprocesses raw device data, reconstructs timestamps, combines acquisition files, generates hourly averages, retrieves Irceline reference measurements, and creates diagnostic plots. |
| `Calibration_pipeline.ipynb` | Trains and evaluates supervised calibration models and calibration-transfer experiments. |
| `Drift_Detection_pipeline.ipynb` | Trains and evaluates reference-free drift detectors using relationships between sensing modalities. |

## Setup

Python 3 is required.

Install the main dependencies with:

```bash
pip install numpy pandas matplotlib scipy requests scikit-learn joblib torch jupyter networkx
```

A typical directory structure is:

```text
workspace/
├── PlotOwnSensor.py
├── Calibration_pipeline.ipynb
├── Drift_Detection_pipeline.ipynb
├── SensingFiles/
│   ├── Halle_1/
│   ├── Halle_2/
│   ├── Ukkel_1/
│   ├── Ukkel_2/
│   └── Ukkel_3/
├── PreprocessedFiles/
├── saved_models/
└── results/
```

Each directory under `SensingFiles` may contain multiple raw CSV files collected during separate deployment periods.

## 1. Data Preprocessing

`PlotOwnSensor.py` converts the raw device files into datasets suitable for calibration and drift detection.

Configure the input and output directories:

```python
input_directory = '../SensingFiles/'
output_directory = '../PreprocessedFiles/'
```

Run:

```bash
python PlotOwnSensor.py
```

For each device, the preprocessing pipeline loads and combines the raw CSV files, reconstructs and corrects UTC timestamps, orders measurements chronologically, performs basic cleaning of invalid sensor values, retains the high-resolution measurements for drift detection, calculates hourly averages for calibration, retrieves corresponding regulatory reference measurements from Irceline, and generates diagnostic plots.

Reference stations are selected according to deployment location. Halle devices use the corresponding Sint-Pieters-Leeuw reference station, while Ukkel devices use the Uccle reference station.

The main outputs for each device are:

```text
PreprocessedFiles/<device>/combined_data_all_files.csv
PreprocessedFiles/<device>/average_data_all_files.csv
```

`combined_data_all_files.csv` contains the concatenated high-resolution sensor measurements and is used by the drift-detection pipeline.

`average_data_all_files.csv` contains hourly-averaged sensor measurements together with the available Irceline reference measurements and is used by the calibration pipeline.

An internet connection is required when downloading Irceline reference data.

## 2. Sensor Calibration

Open `Calibration_pipeline.ipynb` and run the notebook from top to bottom after preprocessing has been completed.

The calibration pipeline uses the hourly datasets to train supervised calibration models for pollutants with available regulatory reference measurements. The implemented models include Multiple Linear Regression, Elastic Net, Random Forest, Gradient Boosting, and Domain Adversarial Neural Networks.

The notebook evaluates both source-domain calibration accuracy and model transferability between devices and deployment locations. It also provides utilities for aggregating results and generating comparison plots.

Trained models and evaluation results can be stored under the configured model and results directories.

## 3. Reference-Free Drift Detection

Open `Drift_Detection_pipeline.ipynb` and run the notebook after the high-resolution datasets have been generated.

For each target sensor, a regression model estimates its expected measurement using the remaining available sensing channels. The difference between the measured and predicted values forms a residual representing the consistency of the target sensor with the relationships learned during healthy operation.

The residuals are monitored using Z-score thresholding, CUSUM, EWMA, and rolling-mean monitoring. The detector parameters and weighted ensemble are optimized independently for each target sensor.

The notebook supports prediction-model training, synthetic fault injection, detector optimization, held-out evaluation, aggregation across devices, and visualization of sensor-level and system-wide detection performance.

Trained detector models and evaluation results can be saved under the configured output directories.

## Outputs

Depending on the selected experiments, the pipelines can generate cleaned and concatenated sensor datasets, hourly sensor and reference datasets, trained calibration models, trained drift-detection models, aggregated evaluation metrics, and analysis figures.

Generated datasets, temporary model files, figures, and result objects should normally remain outside the source repository unless intentionally included as release artifacts.

## Notes

- Keep device directory names consistent because they are used as identifiers throughout the pipelines. 
- Run preprocessing before either notebook. 
- Missing sensing channels are handled on a per-device basis rather than synthetically reconstructed. 
- Irceline reference retrieval requires an internet connection. 
- Model and result paths can be changed in the configuration cells of the corresponding notebooks.

## Data Availability

The raw and processed ENACT datasets are distributed separately from this code repository.

Regulatory reference measurements used by the calibration pipeline are obtained from Irceline, the Belgian Interregional Environment Agency.

Publication and dataset links will be added following release.