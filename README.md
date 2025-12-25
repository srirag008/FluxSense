'# FluxSense: Industrial Sensor Anomaly Detection

![Python](https://img.shields.io/badge/Python-3.10-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)
![Learning](https://img.shields.io/badge/Type-Unsupervised-purple)

## 📌 Project Overview
FluxSense is an AI system designed for **Predictive Maintenance**. It uses an **Autoencoder Neural Network** to monitor industrial sensor data (temperature, vibration, pressure) and detect potential failures before they happen.

Unlike traditional classifiers that need "labeled" failure data, FluxSense uses **Unsupervised Learning**. It learns the pattern of "Normal" behavior and flags anything that deviates from it as an anomaly.

* **Dataset:** Real-world water pump sensor data (52 sensors).
* **Technique:** Reconstruction Error thresholding.

## 🚀 Key Features
* **Unsupervised Learning:** Can detect new, unknown types of failures.
* **High Sensitivity:** Detects subtle deviations in machine performance.
* **Visual Analytics:** Automatically generates anomaly timelines (see `anomaly_plot.png`).

## 📊 Results
The model successfully identifies pump failures by tracking the **Reconstruction Error** (MSE). When the error spikes above the threshold (Red Line), an anomaly is flagged.

![Anomaly Plot](anomaly_plot.png)

## 🛠️ How to Run This Project

### 1. Install Requirements
```bash
pip install -r requirements.txt
```
### 2. Prepare the Data
This script cleans the raw Kaggle dataset and normalizes it for the AI.
```bash
python src/prepare_data.py
```
### 3. Train the Autoencoder
The model trains ONLY on normal data to learn the "healthy" state.
```bash
python src/train.py
```
### 4. Detect Anomalies
Run the full detection suite to generate the plot and results CSV.
```bash
python src/detect.py
```
## 📂 Project Structure
```text
FluxSense/
│
├── data/
│   ├── sensor.csv             # Raw Kaggle Data
│   ├── train_cleaned.csv      # Processed Normal Data
│   └── results_with_anomalies.csv
│
├── models/
│   ├── autoencoder.keras      # Trained Neural Network
│   └── scaler.pkl             # Data Normalizer
│
├── src/
│   ├── prepare_data.py        # Data Cleaning Script
│   ├── train.py               # Model Training Script
│   └── detect.py              # Anomaly Detection Script
│
├── anomaly_plot.png           # Visualization of results
└── requirements.txt
```