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
- **Page 2:** Candidate parameter optimization across `(Tevp, Thot, Tcold, Th_TEC)` + "Apply Recommended Configuration" + live SHAP charts activate automatically.
- **Page 3:** Side-by-side ML vs. Thermodynamic bar comparison, absolute/percentage deviation, and compatibility analysis activate automatically.
