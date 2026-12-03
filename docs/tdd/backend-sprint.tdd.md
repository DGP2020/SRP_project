# Hybrid SIL AWG Digital Twin — Backend Sprint TDD Evidence Report

## 1. Source Specifications & Architecture References
- **System Specification:** [`spec.md`](../../spec.md) (`TICKET-001` through `TICKET-008`)
- **Project Context & Scope Boundary:** [`CONTEXT.md.txt`](../../CONTEXT.md.txt) (Kollam/Kerala climate feasibility, KSEB tariff benchmarking, SHAP explainability, Software Digital Twin vs. Future Physical IIoT boundary)
- **Progress Tracker:** [`progress.md`](../../progress.md) (`TICKET-001`..`TICKET-006`, `TICKET-009`, `TICKET-008`)
- **Architecture Decision Records:** [`docs/adr/README.md`](../adr/README.md) (`ADR-0001` through `ADR-0006`)

> **Scope Note:** This backend sprint delivers the complete Hybrid SIL Digital Twin core, simulator, persistence, optimizer, economics, and verification suite. `TICKET-007` (Interactive Streamlit Web UI / `app.py`) is intentionally deferred to the Frontend Sprint. All telemetry streams originate from historical/synthetic replay or the `VirtualAWGPlant` Software-in-the-Loop (SIL) emulator—not physical IIoT hardware.

---

## 2. User Journeys

1. **UJ-1 (Schema & Persistence Integrity):** As a backend integrator, I want strict 13-feature Pydantic v2 contracts and concurrent SQLite WAL persistence, so that telemetry, predictions, diagnostics, and control actions never silently reorder features or hit lock errors.
2. **UJ-2 (Thermodynamic Gray-Box Consistency):** As a process engineer, I want water-yield predictions constrained by psychrometric dew-point physics and paired with TEC energy estimates, so that the twin never predicts impossible condensation when $T_{\text{evp}} \ge T_{\text{dp}}$.
3. **UJ-3 (Explainable Hybrid Inference & Benchmarking):** As an operator and researcher, I want fast CPU single-row XGBoost yield predictions with lazy-loaded live top-5 SHAP explanations (`< 50 ms`) and off-hot-path multi-baseline validation, so that real-time inference stays responsive while accuracy and conformal intervals are rigorously audited.
4. **UJ-4 (Dual-Layer Anomaly Detection & Predictive Maintenance):** As a plant reliability engineer, I want O(1) sliding-window yield residual $z$-score alerts, physical safety rules ($T_{\text{h\_TEC}} > 75^\circ\text{C}$, sub-dewpoint loss), and thermal-resistance RUL tracking, so that heatsink fouling is detected before hardware overheating.
5. **UJ-5 (Constrained Closed-Loop Setpoint Optimization):** As a controls engineer, I want a coupled Peltier setpoint optimizer that minimizes Specific Energy Consumption ($\text{kWh/L}$) while enforcing $0 \le T_{\text{cold}} \le T_{\text{evp}} \le T_{\text{dp}} - 0.5^\circ\text{C}$ and $T_{\text{h\_TEC}} \le 65^\circ\text{C}$ in `< 250 ms`, so that closed-loop actuation improves water-energy efficiency without thermal runaway.
6. **UJ-6 (Weather-Driven SIL Plant Emulation):** As a demo/test engineer, I want a deterministic SIL `VirtualAWGPlant` and `OpenMeteoClient` with offline cache fallback, runtime fault injection, and closed-loop setpoint actuation, so that full end-to-end closed-loop scenarios run reliably offline.
7. **UJ-7 (Kerala Economic & Seasonal Viability):** As a stakeholder in Kollam, Kerala, I want progressive KSEB `domestic`/`commercial` tariff calculations and a 12-month Kerala seasonal simulation, so that peak summer vs. monsoon $\text{L/kWh}$ and $\text{INR/L}$ feasibility is quantified dynamically.
8. **UJ-8 (Closed-Loop E2E Verification & Latency Gate):** As a release gatekeeper, I want an automated closed-loop SIL integration test (50 normal $\rightarrow$ 20 fouling $\rightarrow$ anomaly $\rightarrow$ optimize/actuate $\rightarrow$ clean recovery) verifying `< 350 ms/tick` p95 latency and dynamic RMSE/savings metrics, so that the backend is ready for Frontend Sprint handoff.

---

## 3. Task Report (RED / GREEN Execution History)

### `TICKET-001` — Project Scaffolding, Schemas, SQLite WAL & ADRs
- **Summary:** Scaffolded `pyproject.toml`, Pydantic v2 contracts (`CANONICAL_FEATURES`, `TelemetryPacket`, `TwinPrediction`, `DiagnosticReport`, `ControlSetpoint`, `EconomicReport`, `SeasonalProfileRow`), thread-safe `TwinDatabase` with SQLite WAL + ring-buffer pruning, and `ADR-0001`/`ADR-0002`.
- **RED Command & Excerpt:** `.\.venv\Scripts\pytest.exe -v` $\rightarrow$ `collected 0 items / 2 errors` (`ModuleNotFoundError: No module named 'src'`, `2 errors in 10.83s`; commit `91a4908`).
- **GREEN Command & Excerpt:** `.\.venv\Scripts\pytest.exe -v --cov=src --cov-report=term-missing` $\rightarrow$ `40 passed in 10.75s`; total coverage `97%` (`src/schemas.py` 100%, `src/db.py` 96%; commit `4f7b108`).
- **Guarantee:** Validates all 13 canonical inputs with physical bounds and executes concurrent multi-threaded SQLite WAL reads/writes without lock errors.

### `TICKET-002` — Psychrometric Physics & TEC Energy Estimator
- **Summary:** Implemented pure stdlib `src/physics.py` (Arden Buck saturation pressure, humidity ratio, Magnus-Tetens dew point, psychrometric max yield, hard condensation gate, lumped TEC power/energy/SEC) and `ADR-0003`.
- **RED Command & Excerpt:** `.\.venv\Scripts\pytest.exe tests/test_physics.py -v` $\rightarrow$ `collected 0 items / 1 error` (`ModuleNotFoundError: No module named 'src.physics'`, `1 error in 0.54s`; commit `9bd38b2`).
- **GREEN Command & Excerpt:** `.\.venv\Scripts\pytest.exe -v --cov=src --cov-report=term-missing` $\rightarrow$ `97 passed in 3.81s` (`57` new physics tests; `src/physics.py` 99%, total `98%`; commit `6e7af48`).
- **Guarantee:** Strictly enforces `(0.0, False)` whenever $T_{\text{evp}} \ge T_{\text{dp}}$ and matches standard psychrometric humidity ratio at $25^\circ\text{C}, 60\%\text{ RH}, 101.325\text{ kPa}$ within $\pm 1.5\%$.

### `TICKET-003` — XGBoost Model Wrapper, Lazy SHAP & Offline Benchmarks
- **Summary:** Built deterministic dataset bootstrap (`scripts/generate_synthetic_awg_data.py`), `HybridPredictor` (`src/ml_engine.py`) with lazy `xgboost`/`shap` loading and conformal intervals, off-hot-path multi-baseline benchmark suite (`src/benchmark.py`), and `ADR-0004`.
- **RED Command & Excerpt:** `.\.venv\Scripts\pytest.exe tests/test_ml_engine.py tests/test_benchmark.py -v` $\rightarrow$ `collected 0 items / 2 errors` (`ModuleNotFoundError: No module named 'scripts.generate_synthetic_awg_data'`, `2 errors in 22.22s`; commit `04e7e1b`).
- **GREEN Command & Excerpt:** `.\.venv\Scripts\pytest.exe -v --cov=src --cov-report=term-missing` $\rightarrow$ `104 passed, 14 warnings in 61.60s` (`src/ml_engine.py` 96%, `src/benchmark.py` 91%, total `96%`; commit `7703d5e`).
- **Guarantee:** Eliminates above-dewpoint violations (`35` raw $\rightarrow$ `0` hybrid), achieves `predict(include_shap=True)` `p50=8.94 ms` (`< 50 ms`), and verifies 5-fold / `GroupKFold(Month)` superiority over `Ridge`, `RandomForestRegressor`, and `HistGradientBoostingRegressor`.

### `TICKET-004` — Dual-Layer Anomaly Detection & Predictive Maintenance
- **Summary:** Implemented `ResidualAnomalyDetector`, `PredictiveMaintenanceTracker`, and `DiagnosticsEngine` (`src/diagnostics.py`) with O(1) sliding-window $z$-score, physical runaway/dew-point rules, and EMA thermal-resistance RUL estimation.
- **RED Command & Excerpt:** `.\.venv\Scripts\pytest.exe tests/test_diagnostics.py -v` $\rightarrow$ `collected 0 items / 1 error` (`ModuleNotFoundError: No module named 'src.diagnostics'`, `1 error in 0.53s`; commit `a3d0770`).
- **GREEN Command & Excerpt:** `.\.venv\Scripts\pytest.exe -v --cov=src --cov-report=term-missing` $\rightarrow$ `129 passed, 14 warnings in 64.16s` (`25` new diagnostics tests; `src/diagnostics.py` 95%, total `96%`; commit `28136f3`).
- **Guarantee:** Triggers `is_anomaly=True` on $T_{\text{h\_TEC}} > 75.0^\circ\text{C}$, $T_{\text{evp}} \ge T_{\text{dp}}$ while running, or $|z| > 3.0$, and degrades `health_index` monotonically under gradual fouling.

### `TICKET-005` — Constrained Water-Energy Setpoint Optimizer
- **Summary:** Built `ThermalCouplingModel` and `SetpointOptimizer` (`src/optimizer.py`) coupling $(T_{\text{evp}}, T_{\text{cold}})$ to $(T_{\text{hot}}, T_{\text{h\_TEC}})$ with thermal safety ceiling $\le 65.0^\circ\text{C}$ and `ADR-0005`.
- **RED Command & Excerpt:** `.\.venv\Scripts\pytest.exe tests/test_optimizer.py -v` $\rightarrow$ `collected 0 items / 1 error` (`ModuleNotFoundError: No module named 'src.optimizer'`, `1 error in 3.58s`; commit `2f9c297`).
- **GREEN Command & Excerpt:** `.\.venv\Scripts\pytest.exe -v --cov=src --cov-report=term-missing` $\rightarrow$ `147 passed, 14 warnings in 67.20s` (`18` new optimizer tests; `src/optimizer.py` 95%, total `96%`; commit `2a2b12c`).
- **Guarantee:** Achieves `expected_kwh_per_l <= baseline_kwh_per_l` across 10 diverse weather profiles in `< 250 ms` without loading `shap.TreeExplainer`.

### `TICKET-009` — KSEB Tariffs & 12-Month Kerala Seasonal Simulation
- **Summary:** Implemented `KSEBTariffCalculator` (domestic telescopic/non-telescopic and commercial LT-VII(A) brackets), `calculate_economic_report`, `compute_regime_setpoints`, `run_kerala_seasonal_simulation`, `summarize_seasonal_comparison`, `data/processed/kollam_12month_climate.csv`, and `ADR-0006`.
- **RED Command & Excerpt:** `.\.venv\Scripts\pytest.exe tests/test_economics.py -v` $\rightarrow$ `collected 0 items / 1 error` (`ModuleNotFoundError: No module named 'src.economics'`, `1 error in 2.62s`; commit `d19ef4e`).
- **GREEN Command & Excerpt:** `.\.venv\Scripts\pytest.exe -v --cov=src --cov-report=term-missing` $\rightarrow$ `174 passed, 14 warnings in 66.76s` (`27` new economics tests; `src/economics.py` 97%, total `96%`; commit `e69f119`).
- **Guarantee:** Handles zero-yield inputs safely, models KSEB progressive slab monotonicity, and demonstrates SW Monsoon efficiency and $\text{INR/L}$ cost advantage over Summer in Kollam with `0/12` OOD months.

### `TICKET-006` — Live Weather Client & Virtual AWG Plant Simulator (SIL)
- **Summary:** Implemented `OpenMeteoClient` (`src/weather_client.py`, lazy `httpx`, atomic cache write, graceful offline fallback to `data/processed/open_meteo_cache.json`) and `VirtualAWGPlant` (`src/simulator.py`, explicitly documented as SIL emulator with Gaussian noise, fault injection, and closed-loop `apply_setpoint()`).
- **RED Command & Excerpt:** `.\.venv\Scripts\pytest.exe tests/test_weather_and_simulator.py -v` $\rightarrow$ `collected 0 items / 1 error` (`ModuleNotFoundError: No module named 'src.simulator'`, `1 error in 5.35s`; commit `a18cc40`).
- **GREEN Command & Excerpt:** `.\.venv\Scripts\pytest.exe -v --cov=src --cov-report=term-missing` $\rightarrow$ `190 passed, 14 warnings in 47.01s` (`16` new tests; `src/weather_client.py` 96%, `src/simulator.py` 95%, total `96%`; commit `592db45`).
- **Guarantee:** Runs 100+ consecutive ticks reproducibly without crashes, actuates recommended setpoints on the next tick, and degrades cleanly to cached weather on network failures.

### `TICKET-008` — End-to-End Integration Test & Latency Benchmark
- **Summary:** Created full closed-loop SIL integration & latency suite (`tests/test_integration.py`) and resolved a genuine hot-path latency bottleneck discovered by E2E profiling in `SetpointOptimizer` (replacing 15–60 sequential 1-row `inplace_predict` SciPy callbacks with 3-stage vectorized coarse $\rightarrow$ fine $\rightarrow$ micro batch refinement, documented in `ADR-0005` amendment).
- **RED Command & Excerpt:** `.\.venv\Scripts\pytest.exe tests/test_integration.py -v` $\rightarrow$ `1 failed, 3 passed in 192.93s` (`AssertionError: Normal loop p95=720.00 ms exceeded 350 ms budget` and prior run `Optimization loop p95=860.14 ms exceeded 350 ms budget`; commit `3e7752f`).
- **GREEN Command & Excerpt:**
  - `.\.venv\Scripts\pytest.exe tests/test_integration.py -v -s` $\rightarrow$ `4 passed, 14 warnings in 12.58s`
  - `.\.venv\Scripts\pytest.exe -v --cov=src --cov-report=term-missing` $\rightarrow$ `194 passed, 14 warnings in 40.36s`, `TOTAL 1320 stmts, 52 missed, 96%`
- **Guarantee:** Proves full closed-loop SIL orchestration (`50` normal $\rightarrow$ `20` fouling $\rightarrow$ anomaly $\rightarrow$ optimize/actuate $\rightarrow$ cleaning/recovery) persists cleanly to SQLite WAL, passes offline weather/economics/seasonal E2E, and meets `< 350 ms/tick` p95 latency with wide margin.

---

## 4. Test Specification

| # | What is guaranteed | Test file / target | Test type | Result | Evidence command |
|---|--------------------|--------------------|-----------|--------|------------------|
| 1 | 13 canonical features & Pydantic v2 physical bounds | `tests/test_schemas.py` (35 tests) | unit | PASS | `.\.venv\Scripts\pytest.exe tests/test_schemas.py -v` |
| 2 | SQLite WAL mode, concurrent R/W, ring-buffer pruning, table validation | `tests/test_db.py` (5 tests) | integration | PASS | `.\.venv\Scripts\pytest.exe tests/test_db.py -v` |
| 3 | Psychrometrics, $\omega$ tolerance, condensation gate `(0.0, False)`, TEC energy | `tests/test_physics.py` (57 tests) | unit | PASS | `.\.venv\Scripts\pytest.exe tests/test_physics.py -v` |
| 4 | Deterministic synthetic dataset, training/export, lazy SHAP `< 50 ms`, OOD | `tests/test_ml_engine.py` (6 tests) | unit/integration | PASS | `.\.venv\Scripts\pytest.exe tests/test_ml_engine.py -v` |
| 5 | 4-model KFold & `GroupKFold(Month)` CV, Hybrid vs Raw, conformal 90% CI | `tests/test_benchmark.py` (1 test) | integration | PASS | `.\.venv\Scripts\pytest.exe tests/test_benchmark.py -v` |
| 6 | O(1) residual $z$-score, $T_{\text{h\_TEC}} > 75^\circ\text{C}$, sub-dewpoint loss, EMA RUL | `tests/test_diagnostics.py` (25 tests) | unit | PASS | `.\.venv\Scripts\pytest.exe tests/test_diagnostics.py -v` |
| 7 | Coupled thermal bounds, 10-profile `< 250 ms` optimization, no SHAP load | `tests/test_optimizer.py` (18 tests) | unit/integration | PASS | `.\.venv\Scripts\pytest.exe tests/test_optimizer.py -v` |
| 8 | KSEB domestic/commercial slabs, zero-yield safety, 12-month Kerala sim | `tests/test_economics.py` (27 tests) | unit/integration | PASS | `.\.venv\Scripts\pytest.exe tests/test_economics.py -v` |
| 9 | Lazy `httpx`, Open-Meteo cache fallback, 100-tick SIL plant & fault modes | `tests/test_weather_and_simulator.py` (16 tests) | unit/integration | PASS | `.\.venv\Scripts\pytest.exe tests/test_weather_and_simulator.py -v` |
| 10 | Closed-loop SIL E2E (50 normal $\rightarrow$ 20 fouling $\rightarrow$ optimize/actuate $\rightarrow$ recover) | `tests/test_integration.py::test_closed_loop_sil_normal_fouling_optimization_and_recovery` | E2E | PASS | `.\.venv\Scripts\pytest.exe tests/test_integration.py -v -s` |
| 11 | Offline Open-Meteo fallback $\rightarrow$ thermal runaway (`>75 C`) $\rightarrow$ clean recovery | `tests/test_integration.py::test_weather_driven_thermal_runaway_and_diagnostics_e2e` | E2E | PASS | `.\.venv\Scripts\pytest.exe tests/test_integration.py -v -s` |
| 12 | Weather-driven `VirtualAWGPlant` $\rightarrow$ KSEB report $\rightarrow$ 12-month Kerala E2E | `tests/test_integration.py::test_economics_and_kerala_seasonal_e2e` | E2E | PASS | `.\.venv\Scripts\pytest.exe tests/test_integration.py -v -s` |
| 13 | Closed-loop `< 350 ms/tick` p95 latency & dynamic empirical benchmark table | `tests/test_integration.py::test_closed_loop_latency_budget_and_empirical_benchmark_summary` | E2E/perf | PASS | `.\.venv\Scripts\pytest.exe tests/test_integration.py -v -s` |

---

## 5. Empirical Benchmark Summary (`tests/test_integration.py -v -s`)

Captured dynamically from `models/xgb_water_yield.json`, `models/scaler_metadata.json`, `data/raw/awg_historical.csv`, and `data/processed/test_stream.parquet`:

| Metric | Observed Value | Target / Baseline |
|--------|---------------|-------------------|
| Normal closed-loop tick latency (`n=30`, step + predict+SHAP + diagnostics + 3 WAL DB inserts) | `p50 = 6.19 ms`, `p95 = 7.15 ms` | `< 350 ms/tick` |
| Full optimization tick latency (`n=15`, + `SetpointOptimizer.optimize` + `apply_setpoint` + control WAL insert) | `p50 = 16.67 ms`, `p95 = 18.25 ms` | `< 350 ms/tick` |
| Held-out split (`n=300`) RMSE: Hybrid Physics+XGBoost vs. Raw XGBoost | `0.03781 L` vs. `0.03910 L` | Hybrid $\le$ Raw |
| Sequential test stream (`n=200`) RMSE: Hybrid Physics+XGBoost vs. Raw XGBoost | `0.03657 L` vs. `0.03679 L` | Hybrid $\le$ Raw |
| Above-dewpoint physical violations (`n=300` held-out) | Hybrid `0` vs. Raw XGBoost `35` | `0` violations |
| Optimizer average $\text{kWh/L}$ reduction (`n=20` condensing test stream rows) | `26.21%` (`0.2467 kWh/L` avg reduction) | `> 0%` reduction |

---

## 6. Coverage & Known Gaps
- **Command:** `.\.venv\Scripts\pytest.exe -v --cov=src --cov-report=term-missing`
- **Result:** `194 passed, 14 warnings in 40.36s` (0 skipped, 0 failed)
- **Statement Coverage:** **96%** (`1320 stmts, 52 missed`), exceeding the `>= 80%` threshold across every module:
  - `src/__init__.py`: `100%`
  - `src/schemas.py`: `100%`
  - `src/physics.py`: `99%`
  - `src/optimizer.py`: `98%`
  - `src/economics.py`: `97%`
  - `src/db.py`: `96%`
  - `src/ml_engine.py`: `96%`
  - `src/weather_client.py`: `96%`
  - `src/diagnostics.py`: `95%`
  - `src/simulator.py`: `95%`
  - `src/benchmark.py`: `91%`
- **Intentional Gaps / Deferred Scope:**
  - `TICKET-007` (`app.py`, Streamlit Web UI) is explicitly deferred to the Frontend Sprint.
  - Physical IIoT hardware sensor integration remains out of scope (`VirtualAWGPlant` is an explicit SIL emulator).
  - Baseline dataset (`data/raw/awg_historical.csv`) is a physics-grounded synthetic Kerala bootstrap (`ADR-0004`) pending drop-in replacement with real lab AWG logs.

---

## 7. Git Checkpoint Commits (Active Branch `master`)

| Ticket | RED Checkpoint | GREEN Checkpoint |
|--------|---------------|------------------|
| `TICKET-001` | `91a4908` | `4f7b108` |
| `TICKET-002` | `9bd38b2` | `6e7af48` |
| `TICKET-003` | `04e7e1b` | `7703d5e` |
| `TICKET-004` | `a3d0770` | `28136f3` |
| `TICKET-005` | `2f9c297` | `2a2b12c` |
| `TICKET-009` | `d19ef4e` | `e69f119` |
| `TICKET-006` | `a18cc40` | `592db45` |
| `TICKET-008` | `3e7752f` | Final GREEN commit on `master` (contains `src/optimizer.py` perf fix, `tests/test_integration.py`, `docs/adr/0005`, `docs/tdd/backend-sprint.tdd.md`, `progress.md`) |
