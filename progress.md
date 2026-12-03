# Hybrid SIL AWG Digital Twin — Sprint Progress Tracker

## Sprint Scope Note
This sprint delivers the **Hybrid SIL AWG Digital Twin Backend** (`TICKET-001` through `TICKET-006`, `TICKET-009`, `TICKET-008`).  
**Deferred:** `TICKET-007` (Interactive Streamlit Web UI / `app.py`) is explicitly deferred to the Frontend Sprint.

## Ticket Status Board

| Ticket | Title | Scope / Modules | Status | Notes |
|--------|-------|-----------------|--------|-------|
| `TICKET-001` | Project Scaffolding, Schemas, SQLite WAL & ADRs | `pyproject.toml`, `.gitignore`, `src/schemas.py`, `src/db.py`, `docs/adr/` | DONE | 40/40 tests passing, 97% coverage |
| `TICKET-002` | Psychrometric Physics & TEC Energy Estimator | `src/physics.py`, `tests/test_physics.py`, `docs/adr/0003-gray-box-condensation-gate-and-tec-energy.md` | DONE | 57/57 physics tests passing (97/97 total), 99% module / 98% total coverage |
| `TICKET-003` | XGBoost Model Wrapper & Live SHAP Attribution | `src/ml_engine.py`, `tests/test_ml_engine.py` | PENDING | Depends on `TICKET-001`, `TICKET-002` |
| `TICKET-004` | Dual-Layer Anomaly Detection & Predictive Maintenance | `src/diagnostics.py`, `tests/test_diagnostics.py` | PENDING | Depends on `TICKET-002`, `TICKET-003` |
| `TICKET-005` | Constrained Water-Energy Setpoint Optimizer | `src/optimizer.py`, `tests/test_optimizer.py` | PENDING | Depends on `TICKET-002`, `TICKET-003` |
| `TICKET-006` | Live Weather Client & Virtual AWG Plant Simulator (SIL) | `src/weather_client.py`, `src/simulator.py`, `tests/test_simulator.py` | PENDING | Depends on `TICKET-001`, `TICKET-005` |
| `TICKET-007` | Interactive Digital Twin Command Center (`app.py`) | `app.py` | DEFERRED | Deferred to Frontend Sprint |
| `TICKET-009` | Economics (KSEB Tariffs) & Kerala Seasonal Simulation | `src/economics.py`, `tests/test_economics.py` | PENDING | Backend economics & 12-month profile |
| `TICKET-008` | End-to-End Integration Test & Latency Benchmark | `tests/test_integration.py` | PENDING | Depends on `TICKET-001`..`TICKET-006`, `TICKET-009` |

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
