# Remaining Useful Life (RUL) Prediction for Aircraft Turbofan Engines

An end-to-end Prognostics and Health Management (PHM) pipeline for predicting the Remaining Useful Life (RUL) of commercial aircraft turbofan engines using the **NASA C-MAPSS** benchmark dataset.

Developed as a B.Sc. Computer Engineering Capstone Project at Abdullah Gül University (AGU).

---

## Overview

Moving from rigid, schedule-based maintenance to dynamic **Condition-Based Maintenance (CBM)** requires accurate estimation of system degradation. This repository implements a comparative and hybrid deep learning framework to forecast turbofan engine RUL from multivariate, noisy time-series sensor telemetry.

* **Baseline Validation:** A Random Forest regressor empirically validates that a **Piecewise Linear (PwL) RUL clipping** strategy (`max_RUL = 125` cycles) outperforms raw linear RUL targets by capturing the stable early phase of a healthy engine.
* **Hybrid Deep Learning Architecture:** A dual-branch ensemble combines a **1D Convolutional Neural Network (1D-CNN)** for local temporal feature extraction with a **Long Short-Term Memory (LSTM)** network for modeling long-term degradation dependencies.
* **Safety-First Evaluation:** Models are evaluated with both **Root Mean Squared Error (RMSE)** and the asymmetric **NASA Scoring Function (PHM08)**, which penalizes late failure predictions more heavily than early maintenance alerts.

---

## Dataset: NASA C-MAPSS

The Commercial Modular Aero-Propulsion System Simulation (C-MAPSS) dataset simulates run-to-failure trajectories across 21 sensor channels and 3 operational settings (Altitude, Mach Number, Throttle Resolver Angle) under varying operating conditions and fault modes:

| Sub-Dataset | Train Trajectories | Test Trajectories | Operating Conditions | Fault Modes |
| :--- | :---: | :---: | :---: | :---: |
| **FD001** | 100 | 100 | 1 (Sea Level) | 1 (HPC Degradation) |
| **FD002** | 260 | 259 | 6 | 1 (HPC Degradation) |
| **FD003** | 100 | 100 | 1 (Sea Level) | 2 (HPC, Fan Degradation) |
| **FD004** | 248 | 249 | 6 | 2 (HPC, Fan Degradation) |

**Source:** [NASA Prognostics Data Repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/) or Kaggle (`palbha/cmapss-jet-engine-simulated-data`)

---

## Methodology & Pipeline

### 1. Data Preprocessing & Feature Engineering

* **Variance Thresholding (`threshold = 0.01`):** Removes near-constant ("dead") channels that carry no degradation signal (e.g., sensors `1, 5, 6, 10, 16, 18, 19` and `operational_setting_3` in FD001).
* **Min-Max Normalization:** Scales active features to `[0, 1]` using training-set statistics only, which prevents data leakage and keeps LSTM gate activations (Sigmoid/Tanh) out of saturation.
* **Piecewise Linear Target Clipping:** Caps RUL at **125 cycles**, reflecting the early phase in which wear is not yet visible in sensor readings.
* **Sliding Window Segmentation:** Converts trajectories into overlapping sequences of length `W = 30` cycles (`shape: (samples, 30, n_features)`).

### 2. Model Architecture

The final prediction is the average of two parallel branches:

* **1D-CNN Branch:** `Conv1D (64)` → `MaxPooling1D (2)` → `Conv1D (32)` → `Flatten` → `Dense (50)` → `Dropout (0.2)` → `Dense (1)`
* **LSTM Branch:** `LSTM (64, return_sequences=True)` → `LSTM (32)` → `Dense (32)` → `Dropout (0.2)` → `Dense (1)`
* **Ensemble Output:**

  ```text
  RUL_pred = (CNN_pred + LSTM_pred) / 2
  ```

---

## Evaluation Metrics

With prediction error `d = RUL_pred − RUL_true` over `N` test samples:

1. **Root Mean Squared Error (RMSE):**

   ```text
   RMSE = sqrt( (1/N) · Σ d_i² )
   ```

2. **NASA Asymmetric Scoring Function:**

   ```text
   S = Σ s_i

   s_i = exp(−d_i / 13) − 1    if d_i < 0    (early prediction)
   s_i = exp( d_i / 10) − 1    if d_i ≥ 0    (late prediction)
   ```

---

## Getting Started

### Prerequisites

* Python 3.11+
* TensorFlow / Keras, Scikit-learn, Pandas, NumPy, Matplotlib, Seaborn, FPDF

### Installation & Usage

1. Clone the repository:

   ```bash
   git clone https://github.com/<your-username>/<repo-name>.git
   cd <repo-name>
   ```

2. Install dependencies:

   ```bash
   pip install numpy pandas scikit-learn tensorflow matplotlib seaborn fpdf pillow kagglehub
   ```

3. Download the C-MAPSS dataset, then run the preprocessing and training pipeline via the provided Jupyter notebooks.
