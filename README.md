# Atmospheric Water Generator (AWG) Digital Twin

An interactive, industrial-grade **Atmospheric Water Generator (AWG) Digital Twin** built with Python and Streamlit for simulating, visualizing, and validating AWG water yield across India using live meteorological telemetry, thermodynamic psychrometrics, a physics-residual LSTM model (XGBoost fallback), and Explainable AI (SHAP).

---

## Project Architecture

```text
AWG/
├── app.py                              # Entrypoint & multipage navigation
├── requirements.txt                    # Portable Python dependencies
├── README.md                           # Setup & usage guide
├── MODEL_INTEGRATION_GUIDE.md          # ML adapter, metadata & retraining guide
├── .streamlit/config.toml              # Dark SCADA theme defaults
├── assets/styles.css                   # Industrial dark-navy / cyan CSS theme
├── components/
│   ├── knob_frontend/index.html        # Custom bidirectional SVG rotary dials
│   ├── machine_knobs.py                # 4-axis interactive knob bridge
│   ├── map_component.py                # Interactive Folium India map & search
│   ├── param_cards.py                  # Parameter summary & control cards
│   ├── water_animation.py              # Animated pipe flow, droplets & tank
│   ├── weather_cards.py                # 8 telemetry & machine status cards
│   ├── charts.py                       # Plotly scientific & SHAP charts
│   └── ui_chrome.py                    # Header status pills & sidebar telemetry
├── data/
│   ├── AWG_Dataset_clean.csv           # Cleaned reference dataset (18,989 × 16)
│   ├── AWG_Dataset_audit_log.csv       # Removed-row audit log (16,867 × 21)
│   ├── clean_dataset.py                # Reproducible dataset cleaning & audit script
│   ├── koppen_global_0p5.npz           # Global Köppen-Geiger climate raster (0.5°)
│   └── preprocessing.py                # Dataset loader (prefers clean CSV, raw fallback)
├── models/
│   ├── artifacts/
│   │   ├── lstm_awg_model.keras        # LSTM residual model (created by training)
│   │   ├── lstm_scaler.joblib          # Feature scaler (created by training)
│   │   ├── lstm_metadata.json          # LSTM bounds, splits & metrics (created by training)
│   │   ├── xgb_water_yield.json        # XGBoost fallback regressor
│   │   └── scaler_metadata.json        # Feature order, bounds, splits & metrics
│   ├── model_interface.py              # LSTM, XGBoost, Teammate & Placeholder adapters
│   ├── prediction_service.py           # Feature assembly & optimization service
│   ├── reverse_optimizer.py            # Operating setpoint optimizer
│   ├── explainability.py               # SHAP explainable AI pipeline
│   ├── train_lstm_model.py             # Trains the LSTM artifacts
│   └── train_xgb_model.py              # Retrains XGBoost model on AWG_Dataset_clean.csv
├── physics/
│   └── thermodynamics.py               # SI psychrometric & energy balance engine
├── services/
│   ├── geocoding_service.py            # Open-Meteo Geocoding + Geopy reverse lookup
│   ├── india_locations.py              # Curated Indian city & coordinate lookup
│   ├── weather_service.py              # Open-Meteo Forecast API (instant W/m², mmHg)
│   └── koppen_service.py               # Coordinate-based Köppen-Geiger raster lookup
├── tests/
│   ├── test_lstm.py                    # LSTM adapter, windowing & split tests
│   └── test_trustworthiness.py         # Trustworthiness & audit verification tests
├── utils/
│   ├── config.py                       # Constants, column schemas, knob metadata
│   ├── session_state.py                # Cross-page state persistence
│   └── trustworthiness.py              # Deviation metrics & boundary warnings
└── pages/
    ├── 1_AWG_Digital_Twin.py           # Main control & animated output dashboard
    ├── 2_Regional_Intelligence.py      # Regional suitability, optimization & SHAP
    └── 3_Model_Trustworthiness.py      # Physics vs. ML validation & comparison
```

---

## Quick Setup (Windows / macOS / Linux)

1. **Install Python 3.11 or 3.12** (TensorFlow wheels may not exist for the newest Python releases).
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Reference Dataset & Model Artifacts (Included):**
   - `data/AWG_Dataset_clean.csv` (18,989 rows × 16 columns) and `data/AWG_Dataset_audit_log.csv` (16,867 removed rows × 21 columns) are committed in the repository.
   - `utils/config.py` and `data/preprocessing.py` load `AWG_Dataset_clean.csv` first (and fall back to `AWG_Dataset.csv` if present locally). The legacy raw `data/AWG_Dataset.csv` is no longer tracked in this repository.
   - The trained model artifacts (`models/artifacts/xgb_water_yield.json` and `models/artifacts/scaler_metadata.json`) are the XGBoost fallback.
   - The LSTM artifacts are **not** pre-built. Run `python models/train_lstm_model.py` once; until then the app uses XGBoost.
4. **(Optional) Geospatial Köppen-Geiger Dataset:**
   `data/koppen_global_0p5.npz` is included. Other supported formats in `data/` are `koppen_india_0p1.npz`, `Beck_KG_V1_present_0p5.tif`, and `koppen_geiger_0p5.csv`.
   If omitted, the app safely reports `"Climate classification unavailable"` rather than guessing from live weather.
5. **Run the Application:**
   ```bash
   streamlit run app.py
   ```

---

## Dataset Cleaning & Model Retraining

- **Regenerate the cleaned dataset** (requires the original raw `data/AWG_Dataset.csv` to be present locally):
  ```bash
  python data/clean_dataset.py
  ```
  Writes `data/AWG_Dataset_clean.csv`, `data/AWG_Dataset_audit_log.csv`, and a gitignored summary report at `data/AWG_Dataset_audit_summary.md` without modifying the raw file.
- **Train the physics-residual LSTM** (the active model):
  ```bash
  python models/train_lstm_model.py
  ```
- **Retrain the XGBoost fallback** from `data/AWG_Dataset_clean.csv`:
  ```bash
  python models/train_xgb_model.py
  ```
  Updates `models/artifacts/xgb_water_yield.json` and `models/artifacts/scaler_metadata.json` without modifying `physics/thermodynamics.py`.

---

## Key Engineering Principles

- **Connected Physics-Residual ML Model:** `LSTMModelAdapter` is used when its three artifacts load; otherwise `SRPModelAdapter` (XGBoost) takes over and says so in its status message. Both report `MODEL STATUS: CONNECTED`, attenuating residuals outside validated training bounds and applying condensation gating and psychrometric caps. If no ready model artifacts are present, the UI explicitly displays `MODEL STATUS: NOT INTEGRATED` via `PlaceholderAWGModelAdapter` rather than fabricating predictions.
- **Strict Thermodynamic Integrity:** Psychrometric humidity ratio, dew point margin, air density, enthalpy drop, and condensation feasibility use SI equations (Arden Buck 1981 + moist air ideal gas law). Extensive litre-scale output is never guessed using arbitrary airflow or efficiency constants.
- **Physical Unit Consistency:** Open-Meteo wind speed is requested in `m/s`, surface pressure is converted from `hPa` to `mmHg` (`× 0.75006156`), and solar radiation uses `shortwave_radiation_instant` (`W/m²`). For the SRP model adapter, pressure is converted from `mmHg` to `kPa` (`× 0.13332236842105263`).
- **Transparent Data Cleaning:** `data/clean_dataset.py` produces the audited `AWG_Dataset_clean.csv` and logs every removed row in `AWG_Dataset_audit_log.csv`. At runtime, `data/preprocessing.py` prefers `AWG_Dataset_clean.csv` (falling back to `AWG_Dataset.csv` if present), preserves raw records, safely coerces numeric fields, flags physically suspicious outliers, and logs every action.

---

## LSTM Limitations

- **No temporal memory in live use.** The app sends one operating state, so it is repeated across the 12-step window.
- **Very little usable training signal.** The physics gate forces output to 0 for about 89% of the dataset rows (`Tevp >= dew point`), although those rows record non-zero water. Only 5 of 43 curves contain condensing rows.
- **The data may be synthetic.** One daily output curve repeats across many days. Metrics measure fidelity to the dataset, not hardware accuracy.
- **Output units need confirmation.** Rows are 5-minute samples, but the target is treated as L/h (unchanged from the XGBoost pipeline).
- The "TimeSHAP" UI labels show Kernel SHAP feature attributions; no temporal attributions are computed.
