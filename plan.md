# `plan.md` — Hybrid AI-Enabled Digital Twin for Atmospheric Water Generation (AWG)

## 1. System Overview & Architectural Goals
Transform the existing static XGBoost water-yield regression script into a **Software-in-the-Loop (SIL) Hybrid Digital Twin** for a Thermoelectric Cooler (TEC) solar-assisted Atmospheric Water Generator (AWG).

### Core Architectural Invariants
1. **Thermodynamic Consistency (Gray-Box Constraint):** Condensation is physically impossible when evaporator temperature exceeds dew point ($T_{\text{evp}} \ge T_{\text{dp}}$). The hybrid engine must enforce $\hat{y}_{\text{water}} = 0.0\text{ L}$ whenever $T_{\text{evp}} \ge T_{\text{dp}}$, overriding raw ML noise.
2. **Closed-Loop State Synchronization:** Telemetry flows from a Virtual Physical Asset (with fault injection) $\rightarrow$ SQLite State Store $\rightarrow$ Hybrid Twin Engine $\rightarrow$ Control Setpoint Recommendation ($T_{\text{evp}}^*, T_{\text{cold}}^*$) $\rightarrow$ back to the Virtual Asset.
3. **Lightweight Local Execution:** Zero heavy JVM/Java brokers (no Kafka/Elastic). All persistence uses **SQLite (WAL mode)**, all IPC uses **in-process async queues / FastAPI WebSockets**, and all compute uses **Python (`numpy`, `scipy`, `xgboost`, `shap`, `streamlit`)**.
4. **Canonical Feature Schema (13 Inputs):**
   - **Temporal/Solar:** `Month`, `Day`, `Solar_Hours`, `Solar_Radiation`
   - **Machine States:** `Tevp`, `Thot`, `Tcold`, `Th_TEC`
   - **Ambient Weather:** `Ambient_Temp`, `Relative_Humidity`, `Wind_Speed`, `Absolute_Pressure`, `Dew_Point_Temp`

---

## 2. Target Repository Layout
```text
awg-digital-twin/
├── data/
│   ├── raw/awg_historical.csv
│   └── processed/test_stream.parquet
├── models/
│   ├── xgb_water_yield.json
│   └── scaler_metadata.json
├── src/
│   ├── __init__.py
│   ├── schemas.py          # Pydantic models for telemetry, state, alerts, control
│   ├── physics.py          # Psychrometrics, dew-point gate, TEC energy model
│   ├── ml_engine.py        # XGBoost inference + SHAP TreeExplainer
│   ├── diagnostics.py      # Residual anomaly detector + predictive maintenance
│   ├── optimizer.py        # SciPy constrained water-energy setpoint optimizer
│   ├── weather_client.py   # Open-Meteo live & 24h forecast fetcher + fallback cache
│   ├── simulator.py        # Virtual AWG plant with Gaussian noise & fault injection
│   ├── economics.py        # KSEB tariff engine & 12-month Kerala seasonal simulation
│   ├── sandbox.py          # Thermodynamic sandbox extensions, storage, profiles, ToU
│   ├── api.py              # FastAPI + WebSocket 1-10 Hz telemetry & override API
│   ├── visuals.py          # Plotly psychrometric chart & inline SVG P&ID schematic
│   └── db.py               # SQLite state logger & telemetry ring buffer
├── app.py                  # Streamlit Digital Twin live dashboard
├── tests/
│   ├── test_physics.py
│   ├── test_diagnostics.py
│   ├── test_optimizer.py
│   ├── test_economics.py
│   ├── test_weather_and_simulator.py
│   ├── test_integration.py
│   ├── test_sandbox.py
│   ├── test_visuals.py
│   └── test_e2e_sandbox.py
├── pyproject.toml
└── plan.md

```

---

## 3. Implementation Tickets

### EPIC 1: Foundation, Schemas & Persistence

#### [TICKET-001] Project Scaffolding & Strict Data Contracts (`src/schemas.py`, `src/db.py`)

* **Priority:** P0 (Blocker)
* **Dependencies:** None
* **Context:** Establish typed data contracts between the simulator, weather client, twin core, and UI, backed by a lightweight SQLite database.
* **Tasks:**
1. Create `pyproject.toml` with dependencies: `numpy`, `pandas`, `scikit-learn`, `xgboost`, `shap`, `scipy`, `pydantic>=2.0`, `httpx`, `streamlit`, `pytest`.
2. Implement `src/schemas.py` with Pydantic v2 models:
* `TelemetryPacket`: timestamp, 13 canonical features, `actual_yield_l` (optional ground truth for replay), `fault_mode` (`normal` | `heatsink_fouling` | `tec_degradation`).
* `TwinPrediction`: `predicted_yield_l`, `psychrometric_max_l`, `condensation_active` (bool), `estimated_power_kw`, `specific_energy_kwh_per_l`, `shap_top_features` (dict).
* `DiagnosticReport`: `residual_error`, `z_score`, `is_anomaly` (bool), `anomaly_reason` (str), `health_index` (0–100 float), `rul_hours_estimate` (float), `maintenance_alert` (bool).
* `ControlSetpoint`: `recommended_tevp`, `recommended_tcold`, `expected_yield_l`, `expected_kwh_per_l`, `optimization_converged` (bool).


3. Implement `src/db.py` initializing SQLite with `PRAGMA journal_mode=WAL;` and tables `telemetry_log`, `predictions_log`, `diagnostics_log`, and `control_actions`.


* **Acceptance Criteria:**
* `pytest tests/test_db.py` verifies concurrent read/write operations without database lock errors.
* All 13 input features validate cleanly with physical bounds (e.g., `0 <= Relative_Humidity <= 100`).



---

### EPIC 2: Hybrid Physics + AI Core

#### [TICKET-002] Psychrometric Physics & TEC Energy Estimator (`src/physics.py`)

* **Priority:** P0 (Blocker)
* **Dependencies:** `TICKET-001`
* **Context:** Enforce thermodynamic laws on water condensation and estimate electrical energy draw from thermal differentials so the twin tracks both water (L) and energy (kWh).
* **Tasks:**
1. Implement `calc_saturation_vapor_pressure(temp_c: float) -> float` using the Arden Buck / Magnus-Tetens formula (in kPa).
2. Implement `calc_humidity_ratio(temp_c: float, rh_pct: float, pressure_kpa: float) -> float` ($\omega$ in $\text{kg}_{\text{water}}/\text{kg}_{\text{dry air}}$).
3. Implement `calc_dew_point(temp_c: float, rh_pct: float) -> float` and verify consistency against dataset `Dew_Point_Temp`.
4. Implement `apply_condensation_gate(raw_ml_yield: float, tevp: float, dew_point: float) -> tuple[float, bool]`: returns `(0.0, False)` if `tevp >= dew_point`, else `(max(0.0, raw_ml_yield), True)`.
5. Implement `estimate_tec_energy_kwh(thot: float, tcold: float, th_tec: float, ambient_temp: float, dt_hours: float = 1.0) -> float`: model thermoelectric power consumption proportional to thermal lift $\Delta T_{\text{TEC}} = T_{\text{hot}} - T_{\text{cold}}$ and heatsink dissipation load $(T_{\text{h\_TEC}} - T_{\text{amb}})$, plus auxiliary fan power. Compute `specific_energy_kwh_per_l = power_kwh / max(yield_l, 1e-4)`.


* **Acceptance Criteria:**
* `pytest tests/test_physics.py` confirms `apply_condensation_gate` strictly outputs `0.0` whenever `Tevp >= Dew_Point_Temp`.
* Humidity ratio matches standard psychrometric table values within $\pm 1.5\%$ at $25^\circ\text{C}, 60\%\text{ RH}, 101.325\text{ kPa}$.



#### [TICKET-003] XGBoost Model Wrapper & Live SHAP Attribution (`src/ml_engine.py`)

* **Priority:** P0 (Blocker)
* **Dependencies:** `TICKET-001`, `TICKET-002`
* **Context:** Wrap the trained XGBoost model with deterministic feature ordering, model artifact serialization, and fast single-row SHAP attribution.
* **Tasks:**
1. Provide a training/export utility `train_and_save_model(csv_path, out_dir)` that trains XGBoost on the 13 features, logs MAE/RMSE/$R^2$, and exports `xgb_water_yield.json` + feature order metadata.
2. Implement `HybridPredictor.predict(packet: TelemetryPacket) -> TwinPrediction`:
* Runs XGBoost inference on ordered feature vector.
* Passes raw output through `physics.apply_condensation_gate`.
* Computes top-5 feature contributions using `shap.TreeExplainer` in `< 15 ms` per inference.
* Attaches energy metrics from `physics.estimate_tec_energy_kwh`.




* **Acceptance Criteria:**
* Single-row `predict()` + SHAP explanation completes in `< 50 ms` on CPU.
* Output conforms strictly to `TwinPrediction` schema.



---

### EPIC 3: Diagnostics, Predictive Maintenance & Optimization

#### [TICKET-004] Dual-Layer Anomaly Detection & Predictive Maintenance (`src/diagnostics.py`)

* **Priority:** P1
* **Dependencies:** `TICKET-002`, `TICKET-003`
* **Context:** Fulfill the "Anomaly detection" and "Predictive maintenance" pillars of the Digital Twin using statistical residuals and thermal drift indicators.
* **Tasks:**
1. Implement `ResidualAnomalyDetector` maintaining a sliding window ($W = 30$ steps) of prediction residuals $e_t = y_{\text{actual}} - \hat{y}_{\text{twin}}$:
* Flag `is_anomaly = True` if $|z_t| > 3.0$, OR if `Tevp >= Dew_Point_Temp` while machine is running, OR if `Th_TEC > 75.0` (thermal runaway threshold).
* Populate human-readable `anomaly_reason` (e.g., `"Sub-dewpoint margin lost"`, `"Heatsink thermal runaway"`, `"Yield residual spike (>3σ)"`).


2. Implement `PredictiveMaintenanceTracker`:
* Track exponential moving average (EMA) of heatsink thermal resistance proxy $R_{\text{th}} = \frac{T_{\text{h\_TEC}} - T_{\text{amb}}}{\max(T_{\text{hot}} - T_{\text{cold}}, 1.0)}$.
* Compute `health_index` ($100\%$ at clean baseline $R_{\text{th},0}$, degrading toward $0\%$ at fouled threshold $R_{\text{th},\text{crit}}$).
* Estimate `rul_hours_estimate` (Remaining Useful Life until heatsink cleaning) via linear slope projection of $R_{\text{th}}$ over the last $N$ steps.




* **Acceptance Criteria:**
* `pytest tests/test_diagnostics.py` verifies synthetic step-change in `Th_TEC` triggers `is_anomaly = True` within 2 ticks and decreases `health_index` monotonically under gradual fouling drift.



#### [TICKET-005] Constrained Water-Energy Setpoint Optimizer (`src/optimizer.py`)

* **Priority:** P1
* **Dependencies:** `TICKET-002`, `TICKET-003`
* **Context:** Close the Digital Twin loop by finding optimal controllable machine setpoints ($T_{\text{evp}}^*, T_{\text{cold}}^*$) that minimize Specific Energy Consumption ($\text{kWh/L}$) under current ambient weather.
* **Tasks:**
1. Partition inputs into fixed exogenous weather (`Ambient_Temp`, `Relative_Humidity`, `Wind_Speed`, `Solar_Radiation`, `Absolute_Pressure`, `Dew_Point_Temp`, `Month`, `Day`, `Solar_Hours`) and decision variables $x = [T_{\text{evp}}, T_{\text{cold}}]$.
2. Model coupled hot-side response $T_{\text{hot}}(T_{\text{cold}}, T_{\text{amb}})$ and $T_{\text{h\_TEC}}(T_{\text{hot}}, \text{Wind\_Speed})$ so the optimizer cannot cheat by lowering $T_{\text{cold}}$ without paying thermal lift energy penalties.
3. Use `scipy.optimize.minimize` (method `Nelder-Mead` or `Powell` with bound penalties) to minimize:

$$J(T_{\text{evp}}, T_{\text{cold}}) = \frac{\text{Energy}_{\text{kWh}}(x)}{\max(\hat{y}_{\text{water}}(x), 10^{-3})} + \lambda_{\text{thermal}} \max(0, T_{\text{h\_TEC}}(x) - 65^\circ\text{C})$$



subject to $0^\circ\text{C} \le T_{\text{cold}} \le T_{\text{evp}} \le T_{\text{dp}} - 0.5^\circ\text{C}$.
4. Return `ControlSetpoint` comparing baseline vs. optimized $\text{kWh/L}$.


* **Acceptance Criteria:**
* `pytest tests/test_optimizer.py` proves optimizer converges in `< 250 ms` and achieves lower or equal $\text{kWh/L}$ than unoptimized baseline across 10 test weather profiles while obeying $T_{\text{h\_TEC}} \le 65^\circ\text{C}$.



---

### EPIC 4: Virtual Asset Simulator, Live Weather & Dashboard

#### [TICKET-006] Live Weather Client & Virtual AWG Plant Simulator (`src/weather_client.py`, `src/simulator.py`)

* **Priority:** P1
* **Dependencies:** `TICKET-001`, `TICKET-005`
* **Context:** Supply live environmental forecasts (Open-Meteo) and a real-time virtual AWG telemetry stream with toggleable fault modes and closed-loop setpoint actuation.
* **Tasks:**
1. Implement `OpenMeteoClient` (`src/weather_client.py`) fetching hourly `temperature_2m`, `relative_humidity_2m`, `wind_speed_10m`, `shortwave_radiation`, `surface_pressure`, and `dew_point_2m` for configurable coordinates (default: Kollam/Thiruvananthapuram `8.8932, 76.6141`), with local JSON caching so demos never fail offline.
2. Implement `VirtualAWGPlant` (`src/simulator.py`):
* Replays held-out dataset rows or live weather-driven states at configurable tick rates (e.g., 1 tick/sec).
* Adds realistic sensor noise: $\mathcal{N}(0, 0.15^\circ\text{C})$ on temperatures, $\mathcal{N}(0, 1.0\%)$ on RH.
* Supports runtime fault toggles:
* `normal`: nominal operation.
* `heatsink_fouling`: progressively adds $+0.3^\circ\text{C}/\text{tick}$ to `Thot` and `Th_TEC`.
* `tec_degradation`: shrinks Peltier cooling capacity so `Tevp` drifts upward toward `Dew_Point_Temp`.


* Accepts `apply_setpoint(ControlSetpoint)` to adjust simulated `Tevp` and `Tcold` on the next tick.




* **Acceptance Criteria:**
* Simulator runs 100 consecutive ticks with zero crashes, responds to `apply_setpoint()`, and falls back gracefully to cached weather when network is disabled.



#### [TICKET-007] Interactive Digital Twin Command Center (`app.py`)

* **Priority:** P2
* **Dependencies:** `TICKET-003`, `TICKET-004`, `TICKET-005`, `TICKET-006`
* **Context:** Build a clean, real-time Streamlit dashboard demonstrating all 6 Digital Twin capabilities in one unified interface.
* **Tasks:**
1. **Sidebar Controls:**
* Simulation mode toggle (`Historical Stream` vs. `Live Open-Meteo Forecast`).
* Fault Injection selector (`Normal`, `Inject Heatsink Fouling`, `Inject TEC Degradation`).
* Closed-Loop Auto-Optimizer toggle (`Manual Setpoints` vs. `Twin Auto-Control`).


2. **Top KPI Ribbon:** Live Water Yield ($\text{L/hr}$), Specific Energy ($\text{kWh/L}$), Sub-Dewpoint Margin ($T_{\text{dp}} - T_{\text{evp}}$), and System Health Index ($\%$).
3. **Main Telemetry & Twin Charts:**
* Real-time dual-line chart: Observed Yield vs. Hybrid Twin Predicted Yield + Anomaly markers.
* Thermal profile chart: `Ambient_Temp`, `Dew_Point_Temp`, `Tevp`, `Th_TEC` with safety threshold line.


4. **Diagnostics & Prescriptive Control Panel:**
* Active anomaly banner + RUL maintenance countdown.
* Live SHAP bar chart explaining current prediction drivers.
* Before/After optimization card showing recommended $T_{\text{evp}}^*, T_{\text{cold}}^*$ and projected energy savings ($\%$).




* **Acceptance Criteria:**
* `streamlit run app.py` renders all 4 panels cleanly with `< 500 MB` RAM footprint and updates live without UI freezing.



#### [TICKET-009] Economics (KSEB Tariffs) & Kerala Seasonal Simulation (`src/economics.py`, `data/processed/kollam_12month_climate.csv`)

* **Priority:** P1
* **Dependencies:** `TICKET-001`, `TICKET-003`, `TICKET-005`
* **Context:** Model Kerala State Electricity Board (KSEB) domestic telescopic/non-telescopic and commercial LT-VII(A) electricity tariffs alongside a 12-month Kollam seasonal simulation comparing Peak Summer vs. SW Monsoon water yield, $\text{L/kWh}$, and $\text{₹/L}$ water cost.
* **Tasks:**
1. Implement `KSEBTariffCalculator`, `calculate_economic_report`, `compute_regime_setpoints`, `run_kerala_seasonal_simulation`, and `summarize_seasonal_comparison` in `src/economics.py`.
2. Create `data/processed/kollam_12month_climate.csv` with psychrometrically consistent monthly climate data.
* **Acceptance Criteria:**
* `pytest tests/test_economics.py` verifies KSEB slab monotonicity, zero-yield safety, and 12-month Kollam seasonal comparison with zero OOD months.



---

### EPIC 5: Verification & Benchmarking

#### [TICKET-008] End-to-End Integration Test & Latency Benchmark (`tests/test_integration.py`)

* **Priority:** P2
* **Dependencies:** `TICKET-001` through `TICKET-007`
* **Context:** Validate closed-loop behavior and generate empirical latency/accuracy metrics for final project documentation.
* **Tasks:**
1. Write end-to-end test simulating 50 normal ticks $\rightarrow$ 20 fouling ticks $\rightarrow$ anomaly detection trigger $\rightarrow$ optimizer setpoint actuation $\rightarrow$ recovery.
2. Print a benchmark summary table (`p50`/`p95` loop latency, Hybrid Physics+XGBoost RMSE vs. Raw XGBoost RMSE, average $\text{kWh/L}$ reduction under optimizer).


* **Acceptance Criteria:**
* `pytest -v` passes 100% of unit and integration tests with total loop latency `< 350 ms/tick`.



---

### EPIC 6: Standalone Thermodynamic Sandbox & Visual Digital Twin

#### [TICKET-010] Thermodynamic Sandbox Extensions: Enthalpy, Storage Mass Balance, Synthetic Profiles & Tariff Scheduling (`src/sandbox.py`, `src/api.py`)
- **Priority:** P1
- **Dependencies:** `TICKET-002`, `TICKET-005`, `TICKET-006`
- **Context:** Extend the core Digital Twin into a standalone thermodynamic sandbox without modifying existing `physics.py` or `ml_engine.py` contracts. Adds moist-air enthalpy, frost protection, post-treatment storage mass balance, synthetic climate scenarios, Time-of-Use (ToU) energy tariffs, and a decoupled 1–10 Hz WebSocket API.
- **Tasks:**
  1. **Extended Psychrometrics & Frost Guard (`src/sandbox.py`):**
     - Implement `calc_moist_air_enthalpy(temp_c: float, omega: float) -> float` ($h = 1.006 T + \omega(2501 + 1.86 T)$ in $\text{kJ/kg}_{\text{dry air}}$) and latent condensation heat transfer $\dot{Q}_{\text{latent}} = \dot{m}_w h_{fg}$.
     - Add automated **Frost-Protection / Defrost Guard**: force `yield_l = 0.0` and set `defrost_active = True` whenever $T_{\text{evp}} \le 0.5^\circ\text{C}$.
  2. **Post-Treatment & Storage Mass Balance (`StorageAndFiltrationModel`):**
     - Maintain stateful storage tank volume (`tank_level_l`, capacity `20.0 L`, accounting for net inflow, evaporation loss, and overflow cap).
     - Track simulated water quality & filtration state: `tds_ppm` (post-mineralization target `45–85 ppm`), `uv_intensity_mw_cm2`, `uv_sterilization_ok` (bool), and `filter_health_pct` (degrading proportional to intake $\text{PM}_{2.5} \times \text{CFM}$ airflow).
     - Add `filter_clogging` fault mode causing progressive airflow ($\text{CFM}$) and yield drop.
  3. **Synthetic Climate Profiles & Grid Tariff Scheduler:**
     - Provide 3 pre-loaded 24-hour synthetic environmental profiles (`coastal_humid`, `arid_desert`, `tropical_monsoon`) alongside real-time manual override hooks (`Tamb`, `RH`, `PM2_5`, `CFM`).
     - Add simulated **Time-of-Use (ToU) electricity tariff** ($\text{₹/kWh}$ peak vs. off-peak) and **Solar PV offset** derived from `Solar_Radiation` to compute **Net Grid Cost per Litre ($\text{₹/L}$)**.
  4. **Decoupled Simulation API (`src/api.py`):**
     - Expose a lightweight **FastAPI + WebSocket** endpoint (`/ws/telemetry`) streaming deterministic simulation ticks at configurable `1–10 Hz` rates and accepting live JSON override/setpoint payloads (`{ "Tamb": ..., "RH": ..., "CFM": ..., "fault_mode": ... }`).
- **Acceptance Criteria:**
  - `pytest tests/test_sandbox.py` verifies tank mass balance conservation, frost-guard triggering at $T_{\text{evp}} \le 0.5^\circ\text{C}$, filter degradation under high $\text{PM}_{2.5}$, and valid WebSocket tick streaming at `5 Hz`.

---

#### [TICKET-011] Interactive P&ID Schematic, Live Psychrometric Chart & Sandbox Controls (`app.py` extension / `src/visuals.py`)
- **Priority:** P2
- **Dependencies:** `TICKET-007`, `TICKET-009`
- **Context:** Upgrade the Streamlit Digital Twin UI with visual thermodynamic diagnostics—a live Psychrometric Chart overlay, a dynamic SVG P&ID process schematic, and interactive scenario/override sliders—consuming the state stream from `TICKET-009` / `TICKET-010`.
- **Tasks:**
  1. **Live Plotly Psychrometric Chart (`src/visuals.py` -> `render_psychrometric_chart`):**
     - Plot dry-bulb temperature ($T_{db}$, $0\text{–}50^\circ\text{C}$) vs. humidity ratio ($\omega$, $\text{g/kg}$) with the $100\%\text{ RH}$ saturation curve and iso-RH lines ($20\%, 40\%, 60\%, 80\%$).
     - Overlay two live markers: **Ambient Intake State** $(T_{\text{amb}}, \omega_{\text{amb}})$ and **Evaporator Coil Operating Point** $(T_{\text{evp}}, \omega_{\text{sat}}(T_{\text{evp}}))$, shading the active **Condensation Window** ($\Delta \omega$).
  2. **Dynamic SVG P&ID Process Schematic (`src/visuals.py` -> `render_pid_schematic`):**
     - Render an inline vector schematic of the AWG loop: Air Intake ($\text{PM}_{2.5}$ Filter) $\rightarrow$ TEC Cold Plate ($T_{\text{evp}}, T_{\text{cold}}$) $\rightarrow$ Hot-Side Heatsink ($T_{\text{hot}}, T_{\text{h\_TEC}}$) $\rightarrow$ Exhaust Air $\rightarrow$ Sediment/Carbon Filter + UV-C $\rightarrow$ Storage Tank.
     - Dynamically color-code airflow paths (warm/humid intake to chilled/dry exhaust), display live temperatures/CFM, and render a dynamic fill-level bar for `tank_level_l`.
  3. **Sandbox UI Integration (`app.py`):**
     - Add sidebar **Scenario Preset** selector (`Coastal Humid`, `Arid Desert`, `Tropical Monsoon`, `Live Open-Meteo`) and real-time override sliders (`Tamb`, `RH`, `PM2.5`, `Fan CFM`).
     - Extend KPI ribbon with **Projected 24h Yield ($\text{L}$)**, **Net Cost ($\text{₹/L}$)**, **Water Quality ($\text{TDS ppm}$ + UV status)**, and **Filter Lifespan ($\%$)**.
- **Acceptance Criteria:**
  - Psychrometric chart updates dynamically when `Tamb`, `RH`, or `Tevp` sliders move, visually collapsing the shaded condensation window when $T_{\text{evp}} \ge T_{\text{dp}}$.
  - SVG P&ID schematic renders cleanly inside Streamlit with zero external JS build step and `< 100 ms` frame render time.

---

#### [TICKET-012] End-to-End Sandbox, WebSocket & Visual Digital Twin E2E Verification (`tests/test_e2e_sandbox.py`)
- **Priority:** P2
- **Dependencies:** `TICKET-010`, `TICKET-011`
- **Context:** Verify the complete EPIC 6 Standalone Thermodynamic Sandbox, 5 Hz WebSocket streaming API, Plotly/SVG visual diagnostics, and Streamlit UI interactions end-to-end without regressions to the core 194-test backend suite.
- **Tasks:**
  1. Write full-stack E2E tests in `tests/test_e2e_sandbox.py` covering:
     - 24-hour synthetic profile simulations (`coastal_humid`, `arid_desert`, `tropical_monsoon`) with exact storage mass balance conservation, diurnal ToU + Solar PV cost calculation, and comparative yield/filter rankings.
     - Decoupled FastAPI WebSocket `/ws/telemetry?rate_hz=5` streaming with live JSON overrides (`Tamb`, `RH`, `CFM`, `PM2_5`), frost-guard triggering ($T_{\text{evp}} \le 0.5^\circ\text{C}$), `filter_clogging` fault progression, and `POST /overrides` recovery.
     - Visual Twin synchronization (`render_psychrometric_chart` condensation window collapse & `render_pid_schematic` tank fill/fault rendering within `< 100 ms` p95).
     - Streamlit `AppTest` E2E driving `app.py` across scenario presets, override sliders, frost guard, filter clogging, and auto-optimizer controls.
  2. Document E2E verification and coverage evidence in `docs/tdd/epic6-sandbox-e2e.tdd.md` and update `progress.md`.
- **Acceptance Criteria:**
  - `pytest -v --cov=src --cov-report=term-missing` passes 100% of existing + EPIC 6 tests with `>= 80%` coverage on `src/sandbox.py`, `src/api.py`, and `src/visuals.py`.
