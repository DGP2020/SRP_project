# Atmospheric Water Generator (AWG) Digital Twin

An interactive, industrial-grade **Atmospheric Water Generator (AWG) Digital Twin** built with Python and Streamlit for simulating, visualizing, and validating AWG water yield across India using live meteorological telemetry, thermodynamic psychrometrics, and Explainable AI (SHAP).

---

## Project Architecture

```text
AWG/
├── app.py                              # Entrypoint & multipage navigation
├── requirements.txt                    # Portable Python dependencies
├── README.md                           # Setup & usage guide
├── MODEL_INTEGRATION_GUIDE.md          # Teammate ML integration handbook
├── .streamlit/config.toml              # Dark SCADA theme defaults
├── assets/styles.css                   # Industrial dark-navy / cyan CSS theme
├── components/
│   ├── knob_frontend/index.html        # Custom bidirectional SVG rotary dials
│   ├── machine_knobs.py                # 4-axis interactive knob bridge
│   ├── map_component.py                # Interactive Folium India map & search
│   ├── water_animation.py              # Animated pipe flow, droplets & tank
│   ├── weather_cards.py                # 8 telemetry & machine status cards
│   ├── charts.py                       # Plotly scientific & SHAP charts
│   └── ui_chrome.py                    # Header status pills & sidebar telemetry
├── data/
│   └── preprocessing.py                # AWG_Dataset.csv loader & audit logger
├── models/
│   ├── artifacts/                      # Drop trained model files here
│   ├── model_interface.py              # AWGModelInterface & adapters
│   ├── prediction_service.py           # Feature assembly & optimization search
│   └── explainability.py               # SHAP explainable AI pipeline
├── physics/
│   └── thermodynamics.py               # SI psychrometric & energy balance engine
├── services/
│   ├── geocoding_service.py            # Open-Meteo Geocoding + Geopy reverse lookup
│   ├── weather_service.py              # Open-Meteo Forecast API (instant W/m², mmHg)
│   └── koppen_service.py               # Coordinate-based Köppen-Geiger raster lookup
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

1. **Ensure Python 3.11+ is installed.**
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Add the Reference Dataset (`AWG_Dataset.csv`):**
   Place `AWG_Dataset.csv` inside `data/AWG_Dataset.csv` (or project root `AWG_Dataset.csv`).
4. **(Optional) Add Geospatial Köppen-Geiger Dataset:**
   Place a coordinate-based Köppen-Geiger grid file in `data/` (supported formats: `koppen_india_0p1.npz`, `koppen_global_0p5.npz`, `Beck_KG_V1_present_0p5.tif`, or `koppen_geiger_0p5.csv`).
   If omitted, the app safely reports `"Climate classification unavailable"` rather than guessing from live weather.
5. **Run the Application:**
   ```bash
   streamlit run app.py
   ```

---

## Key Engineering Principles

- **No Fabricated Predictions:** While awaiting the trained ML model, all ML-dependent panels explicitly display `MODEL STATUS: NOT INTEGRATED` / `Awaiting Model Integration`.
- **Strict Thermodynamic Integrity:** Psychrometric humidity ratio, dew point margin, air density, enthalpy drop, and condensation feasibility use SI equations (Arden Buck 1981 + moist air ideal gas law). Extensive litre-scale output is never guessed using arbitrary airflow or efficiency constants.
- **Physical Unit Consistency:** Open-Meteo wind speed is requested in `m/s`, surface pressure is converted from `hPa` to `mmHg` (`× 0.75006156`), and solar radiation uses `shortwave_radiation_instant` (`W/m²`).
- **Transparent Data Cleaning:** `data/preprocessing.py` preserves raw records, forward-fills blank `Month`/`Day` spreadsheet cells, coerces numeric fields safely, flags physically suspicious outliers without silent deletion, and logs every action.
