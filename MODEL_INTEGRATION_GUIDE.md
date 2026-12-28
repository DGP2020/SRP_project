# ML Model Integration Guide (Handover Documentation)

This frontend is **completely decoupled** from the trained ML model so the model developer can connect an existing model in minutes without touching any Streamlit UI code.

---

## 1. Where to Place Your Model Files

Copy your trained model artifacts into:

```text
models/artifacts/
```

The built-in `TeammateAWGModelAdapter` (`models/model_interface.py`) automatically detects:

- **Trained model:** `awg_model.joblib` (or `awg_model.pkl`, `model.joblib`, `model.pkl`)
- **Optional feature scaler:** `scaler.joblib` (or `scaler.pkl`)
- **Optional metadata:** `model_metadata.json`

Example `models/artifacts/model_metadata.json`:

```json
{
  "model_name": "XGBoost Physics-Informed AWG Regressor",
  "version": "1.0.0",
  "feature_order": [
    "Tevp",
    "Thot",
    "Tcold",
    "Th_TEC",
    "solar_radiation",
    "ambient_temp",
    "relative_humidity",
    "wind_speed",
    "pressure_mmhg",
    "dew_point"
  ]
}
```

> **Note:** Both canonical feature keys (`ambient_temp`, `relative_humidity`, ...) and the exact original `AWG_Dataset.csv` column names (`Ambient Temperature, Ta (oC)`, `Humidity, RH (%)`, ...) are automatically mapped by `TeammateAWGModelAdapter._build_dataframe`.

---

## 2. Feature & Target Contract

### Input Features Provided by the Frontend

| Canonical Key | Original Dataset Column | Unit | Source |
| :--- | :--- | :--- | :--- |
| `Tevp` | `Tevp` | °C | Knob 1 (UI) |
| `Thot` | `Thot` | °C | Knob 2 (UI) |
| `Tcold` | `Tcold` | °C | Knob 3 (UI) |
| `Th_TEC` | `Th,TEC` | °C | Knob 4 (UI) |
| `solar_radiation` | `Solar Radiation, I (W/m2)` | W/m² | Open-Meteo `shortwave_radiation_instant` |
| `ambient_temp` | `Ambient Temperature, Ta (oC)` | °C | Open-Meteo `temperature_2m` |
| `relative_humidity` | `Humidity, RH (%)` | % | Open-Meteo `relative_humidity_2m` |
| `wind_speed` | `Wind speed (m/s)` | m/s | Open-Meteo `wind_speed_10m` |
| `pressure_mmhg` | `Absolute pressure (mm of Hg)` | mmHg | Open-Meteo `surface_pressure * 0.75006156` |
| `dew_point` | `Dew point Temperature (oC)` | °C | Open-Meteo `dew_point_2m` |

### Expected Target Output

- **Variable:** `Water out put (litre)` (non-negative `float`, in litres).

---

## 3. Custom Preprocessing / Physics-Informed Wrapper (If Needed)

If your model uses custom derived features (e.g., `dew_point_margin = dew_point - Tevp`, PyTorch/Keras inference, or a multi-stage pipeline):

1. Open `models/model_interface.py`.
2. Subclass `AWGModelInterface` (or customize `TeammateAWGModelAdapter._build_dataframe` and `predict_single` / `predict_batch`).
3. Update `get_active_model_adapter()` at the bottom of `models/model_interface.py` to return your adapter when ready.

Once connected, **all three pages activate automatically**:
- **Page 1:** Top badge switches to `MODEL STATUS: CONNECTED`; animated pipe flow & tank level respond to live ML predictions.
- **Page 2:** Candidate parameter optimization across `(Tevp, Thot, Tcold, Th_TEC)` + "Apply Recommended Configuration" + Page 3 unified SHAP link activate automatically.
- **Page 3:** Side-by-side ML vs. Thermodynamic bar comparison, absolute/percentage deviation, compatibility analysis, and unified SHAP explainability activate automatically.

---

## 4. Engineering Design & Operations Backend (Page 4 & LSTM/SHAP)

Page 4 (`pages/4_Engineering_Design.py`) and the Engineering/LSTM SHAP source on Page 3 are decoupled through `EngineeringBackendInterface` in `services/engineering_service.py`:

1. **Drop-in LSTM Forecast Artifacts (`models/artifacts/`):**
   - `lstm_predictions.csv` — columns `timestamp`, `predicted_water`, and optional `time_range` (`Hourly`, `Daily`, `Weekly`, `Monthly`).
   - `lstm_metadata.json` — optional JSON with `mae`, `rmse`, `r2`, `prediction_horizon`, `model_name`, `target_unit`.
   - `lstm_shap_metadata.json` — optional JSON with `model_name`, `base_value`, `feature_names`, `narratives`, `includes_filament_length`.
2. **Full Custom Backend Integration (`services/engineering_service.py`):**
   - Subclass `EngineeringBackendInterface` to provide real `get_design_parameters`, `get_operating_limits`, `validate_design_constraints`, `get_filament_design_results`, `get_equation_results`, `get_lstm_predictions`, and `get_shap_explanations`.
   - Call `set_active_engineering_backend(YourBackend())` (or update `_ACTIVE_ENGINEERING_BACKEND` in `services/engineering_service.py`).
   - Until connected, all pending limits, constraints, LSTM forecasts, and backend SHAP values remain explicitly marked `ENGINEERING BACKEND INTEGRATION PENDING` with zero fabricated numbers.
