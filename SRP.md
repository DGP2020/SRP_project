## Goal

Upgrade the current AWG project from a simple **XGBoost water-yield predictor** into a **Level-2 hybrid Digital Twin prototype**.

### 1. XGBoost Prediction Model

Use **XGBoost Regressor** as the primary data-driven model for the 35k-row dataset. Predict **Water Output (litres)** from the available environmental and AWG operating parameters. Report MAE, RMSE, and R².

### 2. Physics-Based AWG Model

Implement a simplified physical model based on **temperature, relative humidity, dew point, pressure, and cooling-related parameters** to estimate theoretical moisture/water yield. The model does not need detailed hardware-level simulation; it should represent the main condensation process.

### 3. Hybrid Prediction Model

Combine the physics model with XGBoost. Use XGBoost to learn the **residual/error between theoretical physics-based output and actual water output**. Final prediction:

**Hybrid Output = Physics Prediction + ML Correction**

Compare the Physics, XGBoost, and Hybrid models using the same evaluation metrics.

### 4. What-If Digital Twin Simulator

Create an interactive interface where users can modify parameters such as **temperature, humidity, solar radiation, wind speed, pressure, Tevp, Thot, and Tcold**. The system should calculate and display the resulting predicted water output, demonstrating virtual experimentation without changing the physical AWG.

### 5. Explainable AI

Use **SHAP** with XGBoost to identify which input parameters most influence water-output predictions. Include global feature importance and an explanation for individual predictions.

### 6. Anomaly Detection

Compare actual water output with the Digital Twin's predicted output. Calculate the prediction residual and flag significantly large deviations as potential **AWG performance anomalies**.

### 7. Digital Twin Dashboard

Create a simple dashboard showing:

* Current/input conditions
* Physics prediction
* XGBoost prediction
* Hybrid prediction
* Actual output
* Prediction error
* SHAP feature importance
* Anomaly status
* What-if simulation controls

### 8. Clearly Separate Current and Future Work

Current implementation should use the **historical 35k-row dataset**. Real-time sensors, ESP32/IoT connectivity, advanced time-series models, closed-loop control, and advanced optimisation should remain future extensions rather than being falsely presented as implemented.

### Final Architecture

**AWG Data → Physics Model + XGBoost → Hybrid Digital Twin → Prediction + Explainability + Anomaly Detection + What-If Simulation → Dashboard**





## 9. Residual-Based Anomaly Detection Thresholds

Define:

**Residual = Actual Water Output − Predicted Water Output**

Use the Hybrid Digital Twin prediction as the reference prediction.

### Threshold Calculation

Calculate residuals on the validation dataset:

* Mean Residual (μ)
* Residual Standard Deviation (σ)

### Anomaly Rules

#### Normal Operation

|Residual| ≤ 2σ

The AWG is operating within expected limits.

#### Warning

2σ < |Residual| ≤ 3σ

The observed output differs noticeably from expected behaviour and should be investigated.

#### Critical Anomaly

|Residual| > 3σ

The observed output deviates significantly from expected behaviour and may indicate abnormal system performance, sensor issues, or unmodelled operating conditions.

### Dashboard Output

Display:

* Actual Output
* Predicted Output
* Residual
* Residual Percentage Error
* Anomaly Status (Normal / Warning / Critical)

Example:

Predicted Output: 2.50 L

Actual Output: 1.40 L

Residual: -1.10 L

Error: -44%

Status: Critical Anomaly

### Visualisation

Include:

* Residual distribution histogram
* Residual time-series plot
* Anomaly markers on prediction graphs
* Count of Normal, Warning, and Critical observations

### Future Extension

When real-time sensor integration is available, use the same residual thresholds for continuous health monitoring of the physical AWG and automatic anomaly alerts.
