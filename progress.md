# Hybrid SIL AWG Digital Twin — Sprint Progress Tracker

## Sprint Scope Note
This sprint delivers the **Hybrid SIL AWG Digital Twin Backend** (`TICKET-001` through `TICKET-006`, `TICKET-009`, `TICKET-008`).  
**Deferred:** `TICKET-007` (Interactive Streamlit Web UI / `app.py`) is explicitly deferred to the Frontend Sprint.

## Ticket Status Board

| Ticket | Title | Scope / Modules | Status | Notes |
|--------|-------|-----------------|--------|-------|
| `TICKET-001` | Project Scaffolding, Schemas, SQLite WAL & ADRs | `pyproject.toml`, `.gitignore`, `src/schemas.py`, `src/db.py`, `docs/adr/` | DONE | 40/40 tests passing, 97% coverage |
| `TICKET-002` | Psychrometric Physics & TEC Energy Estimator | `src/physics.py`, `tests/test_physics.py` | PENDING | Next up; depends on `TICKET-001` |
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

## Handoff Notes for TICKET-002
- Implement `src/physics.py` with psychrometric formulas (`calc_saturation_vapor_pressure`, `calc_humidity_ratio`, `calc_dew_point`), thermodynamic condensation gate (`apply_condensation_gate`), and TEC energy model (`estimate_tec_energy_kwh` + `specific_energy_kwh_per_l`).
- Keep `src/physics.py` pure NumPy/math (zero heavy ML/HTTP imports) to preserve ADR-0002 hot-path latency budgets.
- Note for downstream `TICKET-003` (data prep): `phase1/AWG_Dataset.csv` uses multi-line CSV headers and `Absolute pressure (mm of Hg)` (e.g. `761.3`), whereas `src/physics.py` and `TelemetryPacket` operate on kPa (`101.325 kPa` standard atmospheric pressure); convert mmHg -> kPa when ingesting raw Phase 1 CSV rows.
