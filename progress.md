# Hybrid SIL AWG Digital Twin — Sprint Progress Tracker

## Sprint Scope Note
This sprint extends the **Hybrid SIL AWG Digital Twin Backend** (`TICKET-001` through `TICKET-006`, `TICKET-009`, `TICKET-008`) with **EPIC 6: Standalone Thermodynamic Sandbox, Visual Digital Twin & E2E Testing** (`TICKET-010`, `TICKET-011`, `TICKET-012`, plus `TICKET-007` UI wiring in `app.py`).

## Ticket Status Board

| Ticket | Title | Scope / Modules | Status | Notes |
|--------|-------|-----------------|--------|-------|
| `TICKET-001` | Project Scaffolding, Schemas, SQLite WAL & ADRs | `pyproject.toml`, `.gitignore`, `src/schemas.py`, `src/db.py`, `docs/adr/` | DONE | 40/40 tests passing, 97% coverage |
| `TICKET-002` | Psychrometric Physics & TEC Energy Estimator | `src/physics.py`, `tests/test_physics.py`, `docs/adr/0003-gray-box-condensation-gate-and-tec-energy.md` | DONE | 57/57 physics tests passing (97/97 total), 99% module / 98% total coverage |
| `TICKET-003` | XGBoost Model Wrapper & Live SHAP Attribution | `scripts/generate_synthetic_awg_data.py`, `src/ml_engine.py`, `src/benchmark.py`, `tests/test_ml_engine.py`, `tests/test_benchmark.py`, `docs/adr/0004-synthetic-baseline-dataset-bootstrap.md` | DONE | 7/7 new tests passing (104/104 total), 96% `src/ml_engine.py` / 96% total coverage; `predict()`+SHAP p50=8.94 ms |
| `TICKET-004` | Dual-Layer Anomaly Detection & Predictive Maintenance | `src/diagnostics.py`, `tests/test_diagnostics.py` | DONE | 25/25 new tests passing (129/129 total), 95% `src/diagnostics.py` / 96% total coverage |
| `TICKET-005` | Constrained Water-Energy Setpoint Optimizer | `src/optimizer.py`, `tests/test_optimizer.py`, `docs/adr/0005-coupled-thermal-optimizer-design.md` | DONE | 18/18 new tests passing (147/147 total), 95% `src/optimizer.py` / 96% total coverage; 10-profile mean 84.86 ms (max 167.67 ms < 250 ms) |
| `TICKET-006` | Live Weather Client & Virtual AWG Plant Simulator (SIL) | `src/weather_client.py`, `src/simulator.py`, `data/processed/open_meteo_cache.json`, `tests/test_weather_and_simulator.py` | DONE | 16/16 new tests passing (190/190 total), 96% `src/weather_client.py` / 95% `src/simulator.py` / 96% total coverage |
| `TICKET-007` | Interactive Digital Twin Command Center (`app.py`) | `app.py` | DONE | Wired alongside `TICKET-011` in `app.py` |
| `TICKET-009` | Economics (KSEB Tariffs) & Kerala Seasonal Simulation | `src/economics.py`, `data/processed/kollam_12month_climate.csv`, `tests/test_economics.py`, `docs/adr/0006-kseb-tariff-and-kerala-seasonal-profile.md` | DONE | 27/27 new tests passing (174/174 total), 97% `src/economics.py` / 96% total coverage |
| `TICKET-008` | End-to-End Integration Test & Latency Benchmark | `tests/test_integration.py`, `docs/tdd/backend-sprint.tdd.md`, `src/optimizer.py` (perf fix) | DONE | 4/4 E2E tests passing (194/194 total), 96% total coverage; normal tick p95=7.15 ms, full opt tick p95=18.25 ms (< 350 ms) |
| `TICKET-010` | Thermodynamic Sandbox Extensions & FastAPI/WebSocket API | `src/sandbox.py`, `src/api.py`, `tests/test_sandbox.py` | DONE | 21/21 tests passing; `src/sandbox.py` 91%, `src/api.py` 89% coverage |
| `TICKET-011` | Interactive P&ID Schematic, Psychrometric Chart & Sandbox UI | `src/visuals.py`, `app.py`, `tests/test_visuals.py` | DONE | 5/5 tests passing; `src/visuals.py` 95% coverage |
| `TICKET-012` | End-to-End Sandbox, WebSocket & Visual Twin E2E Verification | `tests/test_e2e_sandbox.py`, `docs/tdd/epic6-sandbox-e2e.tdd.md` | DONE | 4/4 E2E tests passing (224/224 total), 95% total `src/` coverage |

---

## Environment & Execution Commands
- **Python Environment:** `.venv` created via `python -m venv .venv --system-site-packages` (base interpreter: Windows Store Python `3.11.9`) + `python -m uv pip install --python .venv\Scripts\python.exe -e ".[dev]"`.
- **Sandbox Rule (Windows Store Python):**
  - Sandboxed `.\.venv\Scripts\pytest.exe -v` fails with: `Unable to create process using '"C:\Users\danie\AppData\Local\Microsoft\WindowsApps\PythonSoftwareFoundation.Python.3.11_qbz5n2kfra8p0\python.exe" "C:\Users\danie\Documents\srp\.venv\Scripts\pytest.exe" -v'`.
  - **Working Test Command (`BypassSandbox: true`):**
    ```powershell
    .\.venv\Scripts\pytest.exe -v --cov=src --cov-report=term-missing
    ```
  - Git commands (`git status`, `git add`, `git commit`) work normally inside the sandbox (`BypassSandbox: false`).
- **Installed Package Versions (`.venv`):**
  - `numpy==2.4.6`
  - `pandas==3.1.2`
  - `scikit-learn==1.9.1`
  - `xgboost==3.2.0`
  - `shap==0.51.0`
  - `scipy==1.17.1`
  - `pydantic==2.14.4`
  - `httpx==0.29.0`
  - `pyarrow==26.0.1`
  - `pytest==9.2.0`
  - `pytest-cov==7.1.0`

---

## TICKET-001 Summary (Completed)
- **Files Created:**
  - `.gitignore`, `pyproject.toml`
  - `docs/adr/template.md`, `docs/adr/README.md`, `docs/adr/0001-hybrid-sil-backend-architecture.md`, `docs/adr/0002-lazy-loading-and-off-hot-path-stats.md`
  - `tests/conftest.py`, `tests/test_schemas.py`, `tests/test_db.py`
  - `src/__init__.py`, `src/schemas.py`, `src/db.py`
- **RED Test Output (prior to `src/` implementation):**
  - Command: `.\.venv\Scripts\pytest.exe -v` (`BypassSandbox: true`)
  - Result: `collected 0 items / 2 errors` (`ModuleNotFoundError: No module named 'src'` in `tests/test_db.py` and `tests/test_schemas.py`; `2 errors in 10.83s`)
  - Checkpoint commit: `91a4908`
- **GREEN Test Output (after `src/` implementation):**
  - Command: `.\.venv\Scripts\pytest.exe -v --cov=src --cov-report=term-missing` (`BypassSandbox: true`)
  - Result: `40 passed in 10.75s`
  - Coverage: `src/__init__.py` 100%, `src/schemas.py` 100%, `src/db.py` 96% (`TOTAL: 216 stmts, 6 missed, 97%`)
- **Verified Interfaces:**
  - `src.schemas.CANONICAL_FEATURES` (13-feature tuple), `src.schemas.CONTEXT_COLUMN_ALIASES`
  - Pydantic v2 models: `TelemetryPacket` (`.to_feature_array() -> np.ndarray[float32, (13,)]`), `TwinPrediction`, `DiagnosticReport`, `ControlSetpoint`, `EconomicReport`, `SeasonalProfileRow`
  - `src.db.TwinDatabase(db_path, max_rows=None)`: context manager, thread-local WAL connections (`PRAGMA journal_mode=WAL`, `PRAGMA synchronous=NORMAL`, `PRAGMA busy_timeout=5000`), serialized write lock, tables `telemetry_log`, `predictions_log`, `diagnostics_log`, `control_actions`, ring-buffer pruning, and validated `count_rows(table_name)`.

## TICKET-002 Summary (Completed)
- **Files Created / Modified:**
  - `src/physics.py` (created)
  - `tests/test_physics.py` (created)
  - `docs/adr/0003-gray-box-condensation-gate-and-tec-energy.md` (created)
  - `docs/adr/README.md` (updated ADR index)
- **RED Test Output (prior to `src/physics.py` implementation):**
  - Command: `.\.venv\Scripts\pytest.exe tests/test_physics.py -v` (`BypassSandbox: true`)
  - Result: `collected 0 items / 1 error` (`ModuleNotFoundError: No module named 'src.physics'`; `1 error in 0.54s`)
  - Checkpoint commit: `9bd38b2`
- **GREEN Test Output (after `src/physics.py` implementation):**
  - Command: `.\.venv\Scripts\pytest.exe -v --cov=src --cov-report=term-missing` (`BypassSandbox: true`)
  - Result: `97 passed in 3.81s` (57 tests in `tests/test_physics.py` + 40 existing regression tests)
  - Coverage: `src/__init__.py` 100%, `src/schemas.py` 100%, `src/physics.py` 99% (`103 stmts, 1 missed`), `src/db.py` 96% (`TOTAL: 319 stmts, 7 missed, 98%`)
- **Verified Function Signatures (`src/physics.py`, pure stdlib `math`):**
  - `calc_saturation_vapor_pressure(temp_c: float) -> float` (Arden Buck in kPa; ~3.1685 kPa at 25 C)
  - `calc_humidity_ratio(temp_c: float, rh_pct: float, pressure_kpa: float = 101.325) -> float` (~0.01189 kg/kg at 25 C, 60% RH, 101.325 kPa)
  - `calc_dew_point(temp_c: float, rh_pct: float) -> float` (Magnus-Tetens inverse `a=17.625, b=243.04`)
  - `calc_psychrometric_max_yield_l(ambient_temp_c: float, rh_pct: float, tevp_c: float, pressure_kpa: float = 101.325, airflow_kg_s: float = 0.05, dt_hours: float = 1.0) -> float`
  - `apply_condensation_gate(raw_ml_yield: float, tevp: float, dew_point: float) -> tuple[float, bool]`
  - `estimate_tec_power_kw(thot: float, tcold: float, th_tec: float, ambient_temp: float) -> float`
  - `estimate_tec_energy_kwh(thot: float, tcold: float, th_tec: float, ambient_temp: float, dt_hours: float = 1.0) -> float`
  - `calc_specific_energy_kwh_per_l(energy_kwh: float, yield_l: float) -> float`

## Handoff Notes for TICKET-003
- Import `apply_condensation_gate`, `calc_psychrometric_max_yield_l`, `estimate_tec_power_kw`, `estimate_tec_energy_kwh`, and `calc_specific_energy_kwh_per_l` from `src.physics` inside `src/ml_engine.py` to populate `TwinPrediction`.
- Keep heavy ML imports (`xgboost`, `shap`, `shap.TreeExplainer`) lazy-loaded inside `src/ml_engine.py` per ADR-0002 so `predict()` + live SHAP stays `< 50 ms` on the hot path.
- Remember Phase 1 `phase1/AWG_Dataset.csv` uses multi-line CSV headers and `Absolute pressure (mm of Hg)` (e.g. `761.3`); convert `mmHg * 0.1333223684 -> kPa` before passing into `TelemetryPacket` / `src.physics` functions.

## TICKET-003 Summary (Completed)
- **Files Created / Modified:**
  - `scripts/__init__.py`, `scripts/generate_synthetic_awg_data.py` (created)
  - `src/ml_engine.py`, `src/benchmark.py` (created)
  - `tests/test_ml_engine.py`, `tests/test_benchmark.py` (created)
  - `docs/adr/0004-synthetic-baseline-dataset-bootstrap.md` (created), `docs/adr/README.md` (updated ADR index)
  - Generated baseline artifacts: `data/raw/awg_historical.csv` (1,500 rows, 12.0% above-dewpoint zero-yield rows), `data/processed/test_stream.parquet` (200 sequential hourly rows), `models/xgb_water_yield.json`, `models/scaler_metadata.json`, `models/benchmark_report.json`
- **RED Test Output (prior to `scripts/` & `src/` implementation):**
  - Command: `.\.venv\Scripts\pytest.exe tests/test_ml_engine.py tests/test_benchmark.py -v` (`BypassSandbox: true`)
  - Result: `collected 0 items / 2 errors` (`ModuleNotFoundError: No module named 'scripts.generate_synthetic_awg_data'`; `2 errors in 22.22s`)
  - Checkpoint commit: `04e7e1b`
- **GREEN Test Output (after `scripts/` & `src/` implementation):**
  - Command: `.\.venv\Scripts\pytest.exe -v --cov=src --cov-report=term-missing` (`BypassSandbox: true`)
  - Result: `104 passed, 14 warnings in 61.60s`
  - Coverage: `src/__init__.py` 100%, `src/benchmark.py` 91%, `src/db.py` 96%, `src/ml_engine.py` 96%, `src/physics.py` 99%, `src/schemas.py` 100% (`TOTAL: 555 stmts, 21 missed, 96%`)
- **Verified `HybridPredictor` & Training Signatures (`src/ml_engine.py`):**
  - `normalize_dataframe_columns(df: pd.DataFrame, target_col: str | None = "Actual_Yield_L") -> pd.DataFrame`
  - `train_and_save_model(csv_path: Path | str, out_dir: Path | str, target_col: str = "Actual_Yield_L", random_state: int = 42) -> dict[str, Any]`
  - `HybridPredictor(model_path: Path | str, metadata_path: Path | str)` (`__slots__`, lazy `_booster` and `_explainer`):
    - `.is_ood(packet: TelemetryPacket) -> bool`
    - `.predict_raw_batch(X: np.ndarray) -> np.ndarray` (float64 `(N,)` via `booster.inplace_predict(float32)`)
    - `.predict_fast(packet: TelemetryPacket, dt_hours: float = 1.0) -> TwinPrediction` (does NOT load `_explainer`; `shap_top_features == {}`)
    - `.predict(packet: TelemetryPacket, include_shap: bool = True, dt_hours: float = 1.0) -> TwinPrediction` (top-5 SHAP contributions when `include_shap=True`)
- **Off-Hot-Path Benchmark & Latency Measurements (synthetic baseline `data/raw/awg_historical.csv`, `n=1500`):**
  - Held-out test metrics (`n_train=900, n_cal=300, n_test=300`): `MAE=0.02441 L`, `RMSE=0.03781 L`, `R2=0.98228`, `conformal_q90=0.06311 L` (empirical 90% coverage: `0.930`)
  - Hybrid Physics+XGBoost vs Raw XGBoost (`n_test=300`): Hybrid RMSE `0.03781` vs Raw RMSE `0.03910`; above-dewpoint (`Tevp >= Dew_Point_Temp`) violations reduced from `35` (Raw) to `0` (Hybrid)
  - 5-Fold CV (`XGBRegressor`): `MAE=0.02513`, `RMSE=0.03679`, `R2=0.98306` (outperformed `Ridge` RMSE `0.06268`, `RandomForestRegressor` RMSE `0.04402`, `HistGradientBoostingRegressor` RMSE `0.03791`)
  - `GroupKFold(n_splits=5)` by `Month` (`XGBRegressor`): `MAE=0.02649`, `RMSE=0.03904`, `R2=0.98093`
  - Post-warmup CPU single-row latency (50 iterations): `predict_fast` `p50=2.181 ms` (`p95=3.351 ms`); `predict(include_shap=True)` `p50=8.941 ms` (`p95=10.985 ms`, well under `< 50 ms` budget)
- **Handoff Notes for `TICKET-004`, `TICKET-005`, `TICKET-009`:**
  - `TICKET-004` (`src/diagnostics.py`): consume `TwinPrediction.predicted_yield_l` from `HybridPredictor.predict_fast(packet)` or `.predict(packet)` to compute residual `e_t = actual_yield_l - predicted_yield_l`.
  - `TICKET-005` (`src/optimizer.py`): call `HybridPredictor.predict_raw_batch(X)` (never `predict(..., include_shap=True)`) inside the SciPy objective loop, then apply `src.physics.apply_condensation_gate` and `estimate_tec_energy_kwh` to stay well under the `< 250 ms` solver budget.
  - `TICKET-009` (`src/economics.py`): instantiate `HybridPredictor("models/xgb_water_yield.json", "models/scaler_metadata.json")` and call `predict_fast(packet, dt_hours=...)` across the 12-month Kerala climate profile.

## TICKET-004 Summary (Completed)
- **Files Created / Modified:**
  - `src/diagnostics.py` (created; pure stdlib `collections`, `dataclasses`, `datetime`, `math` + `src.schemas`, `__slots__` hot-path objects)
  - `tests/test_diagnostics.py` (created; 25 unit & behavioral tests)
  - `progress.md` (updated)
- **RED Test Output (prior to `src/diagnostics.py` implementation):**
  - Command: `.\.venv\Scripts\pytest.exe tests/test_diagnostics.py -v` (`BypassSandbox: true`)
  - Result: `collected 0 items / 1 error` (`ModuleNotFoundError: No module named 'src.diagnostics'`; `1 error in 0.53s`)
  - Checkpoint commit: `a3d0770`
- **GREEN Test Output (after `src/diagnostics.py` implementation & refactor):**
  - Command: `.\.venv\Scripts\pytest.exe -v --cov=src --cov-report=term-missing` (`BypassSandbox: true`)
  - Result: `129 passed, 14 warnings in 64.16s (0:01:04)` (25 tests in `tests/test_diagnostics.py` + 104 existing regression tests)
  - Coverage: `src/__init__.py` 100%, `src/benchmark.py` 91%, `src/db.py` 96%, `src/diagnostics.py` 95% (`188 stmts, 10 missed`), `src/ml_engine.py` 96%, `src/physics.py` 99%, `src/schemas.py` 100% (`TOTAL: 743 stmts, 31 missed, 96%`)
- **Verified Interfaces (`src/diagnostics.py`):**
  - `AnomalyCheckResult` (`@dataclass(frozen=True, slots=True)`): `residual_error`, `z_score`, `is_anomaly`, `anomaly_reason`
  - `MaintenanceStatus` (`@dataclass(frozen=True, slots=True)`): `r_th`, `r_th_ema`, `r_th_slope`, `health_index`, `rul_hours_estimate`, `maintenance_alert`
  - `ResidualAnomalyDetector(window_size=30, z_threshold=3.0, thermal_runaway_c=75.0, min_baseline_samples=5, min_std=1e-4)`:
    - `.update(packet: TelemetryPacket, prediction: TwinPrediction) -> AnomalyCheckResult` (O(1) running mean/variance over `deque(maxlen=window_size)`, prior-baseline z-score to prevent outlier masking, safe `actual_yield_l is None -> 0.0`, thermal runaway `Th_TEC > 75.0`, sub-dewpoint margin lost `Tevp >= Dew_Point_Temp` while machine active)
    - `.reset() -> None`
  - `PredictiveMaintenanceTracker(alpha=0.2, r_th_baseline=None, r_th_critical=None, slope_window=15, max_rul_hours=10_000.0)`:
    - `.update(packet: TelemetryPacket, dt_hours: float | None = None) -> MaintenanceStatus` (computes `R_th = (Th_TEC - Ambient_Temp) / max(Thot - Tcold, 1.0)`, EMA smoothing, `health_index` in `[0.0, 100.0]`, OLS slope over `slope_window`, finite bounded RUL hours, `maintenance_alert = (health_index < 30.0) or (rul_hours_estimate < 24.0)`)
    - `.reset() -> None`
  - `DiagnosticsEngine(anomaly_detector=None, maintenance_tracker=None)`:
    - `.evaluate(packet: TelemetryPacket, prediction: TwinPrediction, dt_hours: float | None = None) -> DiagnosticReport` (surfaces OOD warning in `anomaly_reason` when `prediction.is_ood` is True)
    - `.reset() -> None`
- **Handoff Notes for `TICKET-005` & `TICKET-006`/`TICKET-008`:**
  - `TICKET-005` (`src/optimizer.py`): use `HybridPredictor.predict_raw_batch(X)` (never `predict(..., include_shap=True)`) inside SciPy optimization, apply `src.physics.apply_condensation_gate` and `estimate_tec_energy_kwh`, and return `ControlSetpoint` well under `< 250 ms`.
  - `TICKET-006` / `TICKET-008`: wire `DiagnosticsEngine.evaluate(packet, prediction)` into the SIL closed-loop tick and persist the returned `DiagnosticReport` via `TwinDatabase.insert_diagnostics(...)`.

## TICKET-005 Summary (Completed)
- **Files Created / Modified:**
  - `src/optimizer.py` (created; vectorized coarse grid warm-start + SciPy `Powell` refinement, zero SHAP/DataFrame/Pydantic overhead in inner objective)
  - `tests/test_optimizer.py` (created; 18 unit, constraint, lazy-loading, thermal-limit, and 10-profile latency tests)
  - `docs/adr/0005-coupled-thermal-optimizer-design.md` (created), `docs/adr/README.md` (updated ADR index)
  - `progress.md` (updated)
- **RED Test Output (prior to `src/optimizer.py` implementation):**
  - Command: `.\.venv\Scripts\pytest.exe tests/test_optimizer.py -v` (`BypassSandbox: true`)
  - Result: `collected 0 items / 1 error` (`ModuleNotFoundError: No module named 'src.optimizer'`; `1 error in 3.58s`)
  - Checkpoint commit: `2f9c297`
- **GREEN Test Output (after `src/optimizer.py` implementation & refactor):**
  - Command: `.\.venv\Scripts\pytest.exe -v --cov=src --cov-report=term-missing` (`BypassSandbox: true`)
  - Result: `147 passed, 14 warnings in 67.20s (0:01:07)` (18 tests in `tests/test_optimizer.py` + 129 existing regression tests)
  - Coverage: `src/__init__.py` 100%, `src/benchmark.py` 91%, `src/db.py` 96%, `src/diagnostics.py` 95%, `src/ml_engine.py` 96%, `src/optimizer.py` 95% (`180 stmts, 9 missed`), `src/physics.py` 99%, `src/schemas.py` 100% (`TOTAL: 923 stmts, 40 missed, 96%`)
- **Verified Interfaces (`src/optimizer.py`):**
  - `ThermalCouplingModel(base_lift_offset_c=16.5, ambient_weight=0.44, thot_weight=0.56, heatsink_bias_c=1.0, wind_cooling_max_c=2.2, wind_cooling_scale=0.35)` (`__slots__`):
    - `.estimate_thot(tcold: float, ambient_temp: float) -> float`
    - `.estimate_th_tec(thot: float, wind_speed: float, fouling_offset: float = 0.0, ambient_temp: float = 29.0) -> float`
  - `SetpointOptimizer(predictor: HybridPredictor, thermal_limit_c: float = 65.0, lambda_thermal: float = 10.0, coupling_model: ThermalCouplingModel | None = None, grid_size: int = 14)` (`__slots__`):
    - `.optimize(packet: TelemetryPacket, dt_hours: float = 1.0, fouling_offset: float = 0.0) -> ControlSetpoint`
- **10-Profile Optimizer Latency & Savings (real `models/xgb_water_yield.json`):**
  - Measured across 10 diverse weather profiles (post-warmup): `mean = 84.86 ms`, `max = 167.67 ms` (`min = 51.04 ms`), strictly `< 250 ms` per profile; `expected_kwh_per_l <= baseline_kwh_per_l` across all 10 profiles (`savings = 17.41%` to `99.97%` including dry-coil baseline recovery); `predictor._explainer` remains `None`.
- **Handoff Notes for `TICKET-006` & `TICKET-009`:**
  - `TICKET-006` (`src/simulator.py`, `src/weather_client.py`): reuse `ThermalCouplingModel.estimate_thot(tcold, ambient_temp)` and `estimate_th_tec(thot, wind_speed, fouling_offset=..., ambient_temp=...)` in `VirtualAWGPlant` (SIL plant emulator) so plant thermal state matches the optimizer's coupled dynamics; wire `SetpointOptimizer.optimize(packet, fouling_offset=...)` to actuate `recommended_tevp` and `recommended_tcold` in the closed loop and log `ControlSetpoint` via `TwinDatabase.insert_control_action(...)`.
  - `TICKET-009` (`src/economics.py`): use `HybridPredictor.predict_fast(packet, dt_hours=...)` (and optionally `SetpointOptimizer.optimize(packet)` if comparing baseline vs optimized KSEB water cost) over the 12-month Kerala seasonal profile (`SeasonalProfileRow`, `EconomicReport`).

## TICKET-009 Summary (Completed)
- **Files Created / Modified:**
  - `src/economics.py` (created; KSEB tariff slab engine, zero-yield safe economic reporter, coupled regime setpoint generator, off-hot-path 12-month Kerala simulation & seasonal comparison)
  - `data/processed/kollam_12month_climate.csv` (created; 12 monthly rows across `Winter`, `Summer`, `SW Monsoon`, `NE Monsoon` with Magnus-Tetens `Dew_Point_Temp` consistency `< 0.01 C`)
  - `tests/test_economics.py` (created; 27 unit, boundary, psychrometric, regime, scaling, and seasonal comparison tests)
  - `docs/adr/0006-kseb-tariff-and-kerala-seasonal-profile.md` (created), `docs/adr/README.md` (updated ADR index)
  - `progress.md` (updated)
- **RED Test Output (prior to `src/economics.py` & climate CSV creation):**
  - Command: `.\.venv\Scripts\pytest.exe tests/test_economics.py -v` (`BypassSandbox: true`)
  - Result: `collected 0 items / 1 error` (`ModuleNotFoundError: No module named 'src.economics'`; `1 error in 2.62s`)
  - Checkpoint commit: `d19ef4e`
- **GREEN Test Output (after `src/economics.py`, CSV, and ADR implementation):**
  - Command: `.\.venv\Scripts\pytest.exe -v --cov=src --cov-report=term-missing` (`BypassSandbox: true`)
  - Result: `174 passed, 14 warnings in 66.76s (0:01:06)` (27 tests in `tests/test_economics.py` + 147 existing regression tests)
  - Coverage: `src/__init__.py` 100%, `src/benchmark.py` 91%, `src/db.py` 96%, `src/diagnostics.py` 95%, `src/economics.py` 97% (`153 stmts, 5 missed`), `src/ml_engine.py` 96%, `src/optimizer.py` 95%, `src/physics.py` 99%, `src/schemas.py` 100% (`TOTAL: 1076 stmts, 45 missed, 96%`)
- **Verified Interfaces (`src/economics.py`):**
  - `KSEBTariffCalculator` (`__slots__`, `TELESCOPIC_THRESHOLD_KWH=250.0`):
    - `.calculate_energy_charge(monthly_kwh: float, tariff_category: str = "domestic") -> float`
    - `.get_unit_rate(monthly_kwh: float, tariff_category: str = "domestic") -> float` (supports `"domestic"` telescopic `<= 250 kWh` / non-telescopic `> 250 kWh` and `"commercial"`; monotonically increasing unit rates across brackets; rejects invalid category or negative/non-finite kWh with `ValueError`)
  - `calculate_economic_report(yield_l, energy_kwh, tariff_category="domestic", monthly_kwh=None, bottled_water_benchmark_inr=20.0, tanker_water_benchmark_inr=0.50, calculator=None) -> EconomicReport` (zero-yield safe: `yield_l == 0.0 -> litres_per_kwh=0.0, cost_per_litre_inr=None, is_cheaper_*=False`)
  - `compute_regime_setpoints(ambient_temp_c, dew_point_c, wind_speed_m_s, regime="nominal", coupling_model=None) -> tuple[float, float, float, float]` (ambient/dewpoint-conditioned setpoints for `"conservative"`, `"nominal"`, `"high_cooling"` coupled via `ThermalCouplingModel`)
  - `run_kerala_seasonal_simulation(predictor, climate_csv_path="data/processed/kollam_12month_climate.csv", tariff_category="domestic", regime="nominal", operating_hours_per_day=24.0, coupling_model=None, calculator=None) -> list[SeasonalProfileRow]`
  - `summarize_seasonal_comparison(rows: Sequence[SeasonalProfileRow]) -> dict[str, Any]`
- **Observed 12-Month Kollam Simulation Summary (`nominal`, `domestic`, `24.0 h/day`, real `HybridPredictor`):**
  - Peak Summer month: `April` (`31.5 C`, `17.13 L/day`, `1.464 L/kWh`, `5.19 INR/L`)
  - Summer mean (`Mar–May`): `16.29 L/day`, `1.395 L/kWh`, `5.39 INR/L`
  - SW Monsoon mean (`Jun–Sep`): `14.85 L/day`, `1.439 L/kWh` (`+3.16%` efficiency advantage), `5.04 INR/L` (`6.45%` lower cost than Summer; June best at `1.497 L/kWh`, `4.84 INR/L`)
  - Annual total: `5,310.52 L/yr`, `4,103.07 kWh/yr`, `ood_months: []` (0/12 OOD months)
- **Handoff Notes for `TICKET-006` & `TICKET-008`:**
  - `TICKET-006` (`src/weather_client.py`, `src/simulator.py`): implement `OpenMeteoWeatherClient` (lazy `httpx` import, graceful fallback/mockable HTTP) and `VirtualAWGPlant` explicitly documented as a Software-in-the-Loop (SIL) Virtual AWG Plant Emulator reusing `ThermalCouplingModel`; keep per-tick loop fast (`< 350 ms/tick` end-to-end).
  - `TICKET-008` (`tests/test_integration.py`): wire full E2E closed-loop test across `VirtualAWGPlant` + `HybridPredictor` + `DiagnosticsEngine` + `SetpointOptimizer` + `TwinDatabase` + `calculate_economic_report` / `run_kerala_seasonal_simulation`, and benchmark end-to-end tick latency (`< 350 ms/tick`).


## TICKET-006 Summary (Completed)
- **Files Created / Modified:**
  - `src/weather_client.py` (created; lazy `httpx` import inside `fetch_hourly_forecast()`, Open-Meteo Kollam `(8.8932, 76.6141)` hourly parser with `surface_pressure` hPa -> kPa `* 0.1`, atomic JSON cache write, graceful `ConnectError`/`TimeoutException` fallback)
  - `src/simulator.py` (created; `VirtualAWGPlant` explicitly documented in module & class docstrings as a **Software-in-the-Loop (SIL) Virtual AWG Plant Emulator (not physical IIoT hardware)**, reusing `ThermalCouplingModel` and `src.physics` condensation gate)
  - `data/processed/open_meteo_cache.json` (created; 24-hour seeded Kollam weather cache with consistent psychrometric `dew_point_2m` values)
  - `tests/test_weather_and_simulator.py` (created; 16 unit, lazy-import, offline fallback, 100-tick replay, noise, fault, and setpoint actuation tests)
  - `progress.md` (updated)
- **RED Test Output (prior to `src/weather_client.py` & `src/simulator.py` implementation):**
  - Command: `.\.venv\Scripts\pytest.exe tests/test_weather_and_simulator.py -v` (`BypassSandbox: true`)
  - Result: `collected 0 items / 1 error` (`ModuleNotFoundError: No module named 'src.simulator'`; `1 error in 5.35s`)
  - Checkpoint commit: `a18cc40`
- **GREEN Test Output (after implementation & final test additions):**
  - Command: `.\.venv\Scripts\pytest.exe -v --cov=src --cov-report=term-missing` (`BypassSandbox: true`)
  - Result: `190 passed, 14 warnings in 47.01s` (16 tests in `tests/test_weather_and_simulator.py` + 174 existing regression tests)
  - Coverage: `src/__init__.py` 100%, `src/benchmark.py` 91%, `src/db.py` 96%, `src/diagnostics.py` 95%, `src/economics.py` 97%, `src/ml_engine.py` 96%, `src/optimizer.py` 95%, `src/physics.py` 99%, `src/schemas.py` 100%, `src/simulator.py` 95% (`174 stmts, 8 missed`), `src/weather_client.py` 96% (`90 stmts, 4 missed`) (`TOTAL: 1340 stmts, 57 missed, 96%`)
- **Verified Interfaces (`src/weather_client.py` & `src/simulator.py`):**
  - `OpenMeteoClient(latitude=8.8932, longitude=76.6141, cache_path="data/processed/open_meteo_cache.json", timeout_s=5.0)` (`__slots__`, alias `OpenMeteoWeatherClient`):
    - `.fetch_hourly_forecast(forecast_days: int = 1) -> list[dict[str, Any]]` (lazy `import httpx`; falls back to `load_cache()` on `httpx.HTTPError` / `OSError` / parse errors)
    - `.load_cache() -> list[dict[str, Any]]`
  - `VirtualAWGPlant(stream_path="data/processed/test_stream.parquet", weather_records=None, fault_mode="normal", seed=42, temp_noise_std=0.15, rh_noise_std=1.0, fouling_rate_c_per_tick=0.3, coupling_model=None, dt_hours=1.0)` (`__slots__`):
    - Properties: `.tick -> int`, `.fault_mode -> FaultMode`, `.fouling_offset -> float`
    - `.step() -> TelemetryPacket` (replays Parquet or wraps weather records; draws deterministic Gaussian noise; advances active fault mode)
    - `.apply_setpoint(setpoint: ControlSetpoint) -> None` (updates `Tevp`/`Tcold` on next `step()`, recalculates coupled `Thot`/`Th_TEC` + `fouling_offset` and physics-gated `actual_yield_l`)
    - `.clear_setpoint() -> None`
    - `.set_fault_mode(fault_mode: Literal["normal", "heatsink_fouling", "tec_degradation"]) -> None`
    - `.clean_heatsink() -> None`
    - `.reset() -> None`
- **Handoff Notes for Final E2E `TICKET-008`:**
  - Wire `VirtualAWGPlant` + `HybridPredictor` + `DiagnosticsEngine` + `SetpointOptimizer` + `TwinDatabase` + `calculate_economic_report` / `run_kerala_seasonal_simulation` inside `tests/test_integration.py`.
  - Use `plant.fouling_offset` when calling `optimizer.optimize(packet, fouling_offset=plant.fouling_offset)` during closed-loop heatsink fouling recovery scenarios, and call `plant.apply_setpoint(setpoint)` / `plant.clean_heatsink()` for actuation and maintenance verification.
  - Benchmark full per-tick closed-loop latency (`step()` -> `predict()` -> `evaluate()` -> `optimize()` -> `apply_setpoint()` -> DB inserts) against the `< 350 ms/tick` target.

## TICKET-008 Summary (Completed)
- **Files Created / Modified:**
  - `tests/test_integration.py` (created; 4 full-system E2E integration & latency benchmark tests)
  - `src/optimizer.py` (performance fix: replaced 15–60 sequential 1-row `inplace_predict` SciPy callbacks with 3-stage vectorized coarse `14x14` -> fine `9x9` -> micro `9x9` batch grid refinement, 4 total `predict_raw_batch` calls including baseline `predict_fast`)
  - `docs/adr/0005-coupled-thermal-optimizer-design.md` (added `TICKET-008` Empirical Optimization amendment)
  - `docs/tdd/backend-sprint.tdd.md` (created; comprehensive TDD Evidence Report per `/tdd-workflow` Step 8)
  - `progress.md` (updated)
- **RED Test Output (prior to `src/optimizer.py` batch-grid latency fix):**
  - Command: `.\.venv\Scripts\pytest.exe tests/test_integration.py -v` (`BypassSandbox: true`)
  - Result: `1 failed, 3 passed, 14 warnings in 192.93s` (`AssertionError: Normal loop p95=720.00 ms exceeded 350 ms budget` and prior run `Optimization loop p95=860.14 ms exceeded 350 ms budget`)
  - Checkpoint commit: `3e7752f`
- **GREEN Test Output (after `src/optimizer.py` vectorized refinement fix):**
  - Standalone E2E command: `.\.venv\Scripts\pytest.exe tests/test_integration.py -v -s` (`BypassSandbox: true`) -> `4 passed, 14 warnings in 12.58s`
  - Full Regression + Coverage command: `.\.venv\Scripts\pytest.exe -v --cov=src --cov-report=term-missing` (`BypassSandbox: true`) -> `194 passed, 14 warnings in 40.36s`
  - Coverage: `src/__init__.py` 100%, `src/benchmark.py` 91%, `src/db.py` 96%, `src/diagnostics.py` 95%, `src/economics.py` 97%, `src/ml_engine.py` 96%, `src/optimizer.py` 98% (`160 stmts, 4 missed`), `src/physics.py` 99%, `src/schemas.py` 100%, `src/simulator.py` 95%, `src/weather_client.py` 96% (`TOTAL: 1320 stmts, 52 missed, 96%`)
- **Empirical Benchmark Summary (dynamically computed in `tests/test_integration.py -v -s`):**
  - Normal closed-loop tick latency (`n=30`, `step` + `predict(include_shap=True)` + `diagnostics.evaluate` + 3 SQLite WAL inserts): `p50 = 6.19 ms`, `p95 = 7.15 ms` (`< 350 ms/tick`)
  - Full optimization closed-loop tick latency (`n=15`, + `SetpointOptimizer.optimize` + `apply_setpoint` + control WAL insert): `p50 = 16.67 ms`, `p95 = 18.25 ms` (`< 350 ms/tick`)
  - Held-out test split (`n=300`, `data/raw/awg_historical.csv`): Hybrid Physics+XGBoost RMSE = `0.03781 L` vs Raw XGBoost RMSE = `0.03910 L` (`0` vs `35` above-dewpoint physical violations)
  - Sequential test stream (`n=200`, `data/processed/test_stream.parquet`): Hybrid Physics+XGBoost RMSE = `0.03657 L` vs Raw XGBoost RMSE = `0.03679 L`
  - Optimizer `kWh/L` reduction (`n=20` condensing stream rows): `26.21%` mean savings (`0.2467 kWh/L` average reduction)

## Frontend Sprint (`TICKET-007`) Handoff Notes
- **Environment & Installation:** Install UI extras if not already installed (`python -m uv pip install --python .venv\Scripts\python.exe -e ".[ui]"` for `streamlit`, `plotly`).
- **Module Wiring for `app.py`:**
  1. **Plant & Weather Source:** Instantiate `OpenMeteoClient(cache_path="data/processed/open_meteo_cache.json")` (`fetch_hourly_forecast()` falls back automatically offline) and `VirtualAWGPlant(stream_path="data/processed/test_stream.parquet", ...)` (or `weather_records=...`), clearly labeling all UI telemetry as Software-in-the-Loop (SIL) Virtual AWG Plant emulation.
  2. **Inference & Explainability:** Load `HybridPredictor("models/xgb_water_yield.json", "models/scaler_metadata.json")` once via `@st.cache_resource` and call `.predict(packet, include_shap=True)` (`shap_top_features` top-5 bar chart).
  3. **Diagnostics & Maintenance:** Maintain `DiagnosticsEngine()` in `st.session_state`; call `.evaluate(packet, prediction)` for `is_anomaly`, `anomaly_reason`, `health_index`, `rul_hours_estimate`, and `maintenance_alert`; wire a "Clean Heatsink" button to `plant.clean_heatsink()` + `diagnostics.reset()`.
  4. **Closed-Loop Auto-Optimizer:** Cache `SetpointOptimizer(predictor, thermal_limit_c=65.0)` alongside `predictor`; when Auto-Control is enabled, call `optimizer.optimize(packet, fouling_offset=plant.fouling_offset)` and `plant.apply_setpoint(setpoint)`.
  5. **SQLite WAL Persistence:** Persist ticks with `TwinDatabase("data/processed/twin_state.db", max_rows=5000)` (`insert_telemetry`, `insert_prediction`, `insert_diagnostic`, `insert_control_action`, and `fetch_*` for rolling charts).
  6. **Economics & Seasonal View:** Render KSEB `INR/L` feasibility via `calculate_economic_report(...)` (`domestic` / `commercial`) and cache the off-hot-path 12-month Kollam simulation (`run_kerala_seasonal_simulation` + `summarize_seasonal_comparison`) via `@st.cache_data`.

## TICKET-010 Summary (Completed)
- **Files Created / Modified:**
  - `plan.md` (created; preserved `TICKET-001`..`TICKET-009` and appended EPIC 6 `TICKET-010`..`TICKET-012`)
  - `pyproject.toml` (added `api` and `sandbox` optional dependency groups)
  - `src/sandbox.py` (created; enthalpy, latent heat, frost guard `Tevp <= 0.5 C`, `StorageAndFiltrationModel` 20 L mass balance + TDS/UV/PM2.5 filter wear + `filter_clogging`, 3 24h synthetic profiles, `GridTariffScheduler` ToU + Solar PV offset, `ThermodynamicSandbox`)
  - `src/api.py` (created; FastAPI `/health`, `/state`, `/overrides`, and `/ws/telemetry` 1–10 Hz WebSocket stream with live override intake)
  - `tests/test_sandbox.py` (created; 21 unit and WebSocket API tests)
- **RED Test Output (prior to `src/sandbox.py` & `src/api.py`):**
  - Command: `.\.venv\Scripts\pytest.exe tests/test_sandbox.py -v` (`BypassSandbox: true`)
  - Result: `collected 0 items / 1 error` (`ModuleNotFoundError: No module named 'src.api'`; `1 error in 9.67s`)
- **GREEN Test Output (after `src/sandbox.py` & `src/api.py`):**
  - Command: `.\.venv\Scripts\pytest.exe tests/test_sandbox.py -v --cov=src.sandbox --cov=src.api --cov-report=term-missing` (`BypassSandbox: true`)
  - Result: `21 passed, 1 warning in 80.79s`
  - Coverage: `src/sandbox.py` 86%, `src/api.py` 83% (`TOTAL: 528 stmts, 77 missed, 85%`)

## TICKET-011 Summary (Completed)
- **Files Created / Modified:**
  - `src/visuals.py` (created; Plotly psychrometric chart with 20/40/60/80/100% RH curves + live ambient/coil markers + collapsible condensation window; inline zero-JS SVG P&ID schematic with dynamic tank fill bar and fault/defrost badges; yield/thermal/SHAP charts)
  - `src/sandbox.py` (added non-mutating `ThermodynamicSandbox.preview()` helper)
  - `app.py` (created; thin Streamlit layout shell integrating `ThermodynamicSandbox`, `HybridPredictor`, `DiagnosticsEngine`, `SetpointOptimizer`, `TwinDatabase`, `render_psychrometric_chart`, `render_pid_schematic`, scenario presets, override sliders, and extended KPI ribbon)
  - `tests/test_visuals.py` (created; 5 tests covering psychrometric window collapse, SVG P&ID stages/tank bar/badges, `< 100 ms` render latency, and supporting charts)
- **RED Test Output (prior to `src/visuals.py`):**
  - Command: `.\.venv\Scripts\pytest.exe tests/test_visuals.py -v` (`BypassSandbox: true`)
  - Result: `collected 0 items / 1 error` (`ModuleNotFoundError: No module named 'src.visuals'`; `1 error in 46.60s`)
- **GREEN Test Output (after `src/visuals.py` & `app.py` implementation):**
  - Command: `.\.venv\Scripts\pytest.exe tests/test_visuals.py -v --cov=src.visuals --cov-report=term-missing` (`BypassSandbox: true`)
  - Result: `5 passed in 38.60s`
  - Coverage: `src/visuals.py` 92% (`130 stmts, 11 missed`)

## TICKET-012 Summary (Completed)
- **Files Created / Modified:**
  - `tests/test_e2e_sandbox.py` (created; 4 full-stack E2E tests covering 24h synthetic climate mass balance & ToU/Solar PV economics, 5 Hz WS streaming + live overrides + frost guard + `filter_clogging` + REST recovery, visual sync + `< 100 ms` p95 SVG frame budget, and Streamlit `AppTest` UI workflows)
  - `src/api.py` (updated `GET /state` to evaluate `engine.preview(dt_hours=1.0)` so REST state reflects live overrides immediately)
  - `app.py` (fixed Markdown escape sequence and updated `use_container_width=True` to `width="stretch"`)
  - `docs/tdd/epic6-sandbox-e2e.tdd.md` (created; EPIC 6 TDD & E2E Evidence Report)
  - `progress.md` (updated)
- **Standalone E2E Test Output (`tests/test_e2e_sandbox.py`):**
  - Command: `.\.venv\Scripts\pytest.exe tests/test_e2e_sandbox.py -v -s` (`BypassSandbox: true`)
  - Result: `4 passed, 15 warnings in 71.04s`
- **Full Project Regression + Coverage Output:**
  - Command: `.\.venv\Scripts\pytest.exe -v --cov=src --cov-report=term-missing` (`BypassSandbox: true`)
  - Result: `224 passed, 15 warnings in 64.31s` (0 failed, 0 skipped)
  - Coverage: `src/sandbox.py` 91%, `src/api.py` 89%, `src/visuals.py` 95%, existing backend modules 91%–100% (`TOTAL: 1994 stmts, 108 missed, 95%`)
