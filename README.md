# Environmental Sensor Calibration and Drift Detection

This repository contains the data processing pipelines developed for the ENACT environmental sensing platform. The project focuses on improving the reliability of low-cost environmental sensors through supervised calibration and reference-free drift detection.

## Repository Structure

```
.
├── Calibration_pipeline.ipynb
├── Drift_Detection_pipeline.ipynb
└── README.md
```

## Calibration Pipeline

The calibration pipeline is used for sensors that have reference measurements available.

### Supported sensors

- O₃
- NO₂
- PM10
- PM2.5

### Overview

The pipeline performs the following steps:

1. Import and preprocess raw sensor data.
2. Synchronize timestamps.
3. Remove invalid samples and outliers.
4. Generate engineered features.
5. Train multiple calibration models.
6. Evaluate calibration performance.
7. Test calibration transfer between devices and locations.
8. Store metrics and predictions for later analysis.

### Models

- Raw (uncalibrated baseline)
- Multiple Linear Regression
- Elastic Net
- Random Forest
- Gradient Boosting
- Domain Adversarial Neural Network (DANN)

### Evaluation Metrics

- MAE
- RMSE
- R²
- Calibration Transfer Ratio (CTR)

The pipeline supports:

- Source device evaluation
- Intra-location transfer
- Inter-location transfer

---

## Drift Detection Pipeline

The drift detection pipeline monitors sensors that do not have continuous reference measurements.

### Supported sensors

Examples include:

- PM1
- CO
- CO₂
- VOC
- Temperature
- Humidity
- Pressure
- Lux
- UVA
- UVB
- UVC

### Overview

The pipeline:

1. Trains a regression model using healthy sensor data.
2. Predicts each target sensor from the remaining sensors.
3. Computes prediction residuals.
4. Injects synthetic faults for evaluation.
5. Applies statistical drift detection methods.
6. Optimizes detector parameters.
7. Reports detection performance.

### Statistical Tests

- Z-score
- CUSUM
- EWMA
- Rolling Statistics

The individual detectors are combined using a weighted voting scheme.

### Evaluation Metrics

- True Positive Rate (TPR)
- False Positive Rate (FPR)
- Detection Delay

---

## Input Data

Both pipelines expect preprocessed CSV files containing synchronized sensor measurements.

Typical preprocessing includes:

- Timestamp synchronization
- Removal of invalid values
- Missing value handling
- Hourly averaging (calibration only)
- Feature engineering

The preprocessing stage is not included in this repository.

---

## Outputs

The calibration pipeline generates:

- Trained models
- Performance metrics
- Calibration transfer metrics
- Prediction results
- Publication-quality plots

The drift detection pipeline generates:

- Optimized detector parameters
- Residual statistics
- Detection metrics
- Performance visualizations

---

## Dependencies

Main Python packages:

- pandas
- numpy
- scipy
- scikit-learn
- matplotlib
- joblib
- torch (for DANN)
- tqdm

Additional dependencies may be required depending on the execution environment.

---

## Running the Pipelines

Open the notebooks in Jupyter Notebook or JupyterLab.

Run all cells sequentially.

Configuration options (dataset paths, selected sensors, models, etc.) are located near the beginning of each notebook.

---

## Notes

- Calibration transfer experiments can be performed using any combination of source and target devices.
- Results are stored using `ResultsManager`, allowing later aggregation and visualization without retraining the models.
- Drift detection assumes the availability of healthy baseline data for model training and detector optimization.

---

## Contact

For questions regarding the implementation or methodology, please contact the repository maintainer.
