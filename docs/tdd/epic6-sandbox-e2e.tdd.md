# Hybrid SIL AWG Digital Twin — EPIC 6 Standalone Sandbox & Visual Twin E2E Report

## 1. Source Specifications & Architecture References
- **System Plan:** [`plan.md`](../../plan.md) (`TICKET-010`, `TICKET-011`, `TICKET-012`)
- **Progress Tracker:** [`progress.md`](../../progress.md)
- **Prior Backend Evidence:** [`docs/tdd/backend-sprint.tdd.md`](./backend-sprint.tdd.md) (`TICKET-001`..`TICKET-006`, `TICKET-009`, `TICKET-008`)

> **Isolation Guarantee:** Zero existing backend module contracts (`src/physics.py`, `src/ml_engine.py`, `src/optimizer.py`, `src/diagnostics.py`, `src/economics.py`, `src/simulator.py`, `src/weather_client.py`, `src/db.py`, `src/schemas.py`) were altered. All 194 backend tests continue to pass alongside 30 new EPIC 6 unit, API, visual, and E2E tests (`224/224` total).

---

## 2. User Journeys

1. **UJ-9 (Standalone Thermodynamic Sandbox & Storage Mass Balance — `TICKET-010`):** As a thermal systems engineer, I want moist-air enthalpy ($h = 1.006 T + \omega(2501 + 1.86 T)$), latent heat transfer ($\dot{Q}_{\text{latent}} = \dot{m}_w h_{fg}$), an automated Frost-Protection / Defrost Guard ($T_{\text{evp}} \le 0.5^\circ\text{C} \rightarrow \text{yield}=0.0\text{ L}$), a 20 L storage tank mass balance with TDS/UV/$\text{PM}_{2.5}$ filter wear, 24h synthetic climate profiles, and Time-of-Use + Solar PV tariffs, so that full thermodynamic & economic scenarios can be explored independently of the core ML loop.
2. **UJ-10 (Decoupled 1–10 Hz WebSocket Telemetry API — `TICKET-010`):** As a frontend or external client integrator, I want a FastAPI REST + WebSocket endpoint (`/ws/telemetry`) streaming deterministic ticks at `1–10 Hz` while accepting live JSON overrides (`Tamb`, `RH`, `CFM`, `PM2_5`, `Tevp`, `fault_mode`), so that decoupled dashboards can drive the simulation in real time.
3. **UJ-11 (Live Psychrometric Chart, Inline SVG P&ID & Sandbox UI — `TICKET-011`):** As a Digital Twin operator, I want a live Plotly Psychrometric Chart (showing $20/40/60/80/100\%\text{ RH}$ curves, ambient/coil markers, and a collapsible condensation window), a zero-JS inline SVG P&ID schematic with dynamic tank fill bar and fault badges, and sidebar scenario presets + override sliders in `app.py`, so that thermodynamic limits and faults are visually obvious.
4. **UJ-12 (Full-Stack EPIC 6 E2E Verification — `TICKET-012`):** As a release gatekeeper, I want end-to-end verification across 24h synthetic climate cycles, 5 Hz WebSocket streaming + overrides, `< 100 ms` SVG frame rendering, and Streamlit `AppTest` UI workflows, so that the entire sandbox and UI are proven regression-free.

---

## 3. Task Report (RED / GREEN Execution History)

### `TICKET-010` — Thermodynamic Sandbox Extensions & FastAPI/WebSocket API
- **Summary:** Implemented `src/sandbox.py` (`calc_moist_air_enthalpy`, `calc_water_mass_flow_kg_s`, `calc_latent_condensation_heat_kw`, `apply_frost_guard`, `cfm_to_dry_air_mass_flow_kg_s`, `get_synthetic_profile`, `StorageAndFiltrationModel`, `GridTariffScheduler`, `ThermodynamicSandbox`) and `src/api.py` (`create_app`, `GET /health`, `GET /state`, `POST /overrides`, `WS /ws/telemetry`).
- **RED Command & Excerpt:** `.\.venv\Scripts\pytest.exe tests/test_sandbox.py -v` $\rightarrow$ `collected 0 items / 1 error` (`ModuleNotFoundError: No module named 'src.api'`, `1 error in 9.67s`).
- **GREEN Command & Excerpt:** `.\.venv\Scripts\pytest.exe tests/test_sandbox.py -v --cov=src.sandbox --cov=src.api --cov-report=term-missing` $\rightarrow$ `21 passed, 1 warning in 80.79s` (`src/sandbox.py` 86%, `src/api.py` 83%).

### `TICKET-011` — Interactive P&ID Schematic, Live Psychrometric Chart & Sandbox UI
- **Summary:** Implemented `src/visuals.py` (`render_psychrometric_chart`, `render_pid_schematic`, `render_yield_history_chart`, `render_thermal_profile_chart`, `render_shap_bar_chart`), added non-mutating `ThermodynamicSandbox.preview()` in `src/sandbox.py`, and built the thin Streamlit layout shell `app.py`.
- **RED Command & Excerpt:** `.\.venv\Scripts\pytest.exe tests/test_visuals.py -v` $\rightarrow$ `collected 0 items / 1 error` (`ModuleNotFoundError: No module named 'src.visuals'`, `1 error in 46.60s`).
- **GREEN Command & Excerpt:** `.\.venv\Scripts\pytest.exe tests/test_visuals.py -v --cov=src.visuals --cov-report=term-missing` $\rightarrow$ `5 passed in 38.60s` (`src/visuals.py` 92%).

### `TICKET-012` — End-to-End Sandbox, WebSocket & Visual Twin Verification
- **Summary:** Added `tests/test_e2e_sandbox.py` covering 24h synthetic climate mass balance + ToU/Solar PV economics, 5 Hz WebSocket streaming + live overrides + frost guard + `filter_clogging` + REST recovery, visual sync + `< 100 ms` SVG p95 latency, and Streamlit `AppTest` interactive UI verification. Resolved `GET /state` stale-payload issue (`engine.preview()` in `src/api.py`), cleared `app.py` deprecation warnings, and ran full-repo regression.
- **Standalone E2E Command:** `.\.venv\Scripts\pytest.exe tests/test_e2e_sandbox.py -v -s` $\rightarrow$ `4 passed, 15 warnings in 71.04s`.
- **Full Regression + Coverage Command:** `.\.venv\Scripts\pytest.exe -v --cov=src --cov-report=term-missing` $\rightarrow$ `224 passed, 15 warnings in 64.31s`.

---

## 4. Test Specification

| # | What is guaranteed | Test file / target | Test type | Result |
|---|--------------------|--------------------|-----------|--------|
| 1 | Moist-air enthalpy, latent heat, CFM conversion, frost guard ($T_{\text{evp}} \le 0.5^\circ\text{C}$) | `tests/test_sandbox.py` (15 tests) | unit | PASS |
| 2 | 20 L tank mass balance conservation, TDS/UV, $\text{PM}_{2.5}$ wear, `filter_clogging` | `tests/test_sandbox.py` (3 tests) | unit/integration | PASS |
| 3 | 3x 24h synthetic profiles, ToU + Solar PV tariffs, `TelemetryPacket` bridge | `tests/test_sandbox.py` (2 tests) | unit/integration | PASS |
| 4 | FastAPI `/health` + `/ws/telemetry` 5 Hz streaming + live JSON overrides & frost guard | `tests/test_sandbox.py::test_fastapi_websocket_5hz_streaming_and_live_overrides` | integration | PASS |
| 5 | Psychrometric RH curves, live markers, window collapse above $T_{\text{dp}}$ & in defrost | `tests/test_visuals.py` (2 tests) | unit | PASS |
| 6 | Inline SVG P&ID stages, zero JS, proportional tank bar, fault badges, `< 100 ms` render | `tests/test_visuals.py` (3 tests) | unit/perf | PASS |
| 7 | 24h synthetic cycles across 3 climates with exact mass balance & ToU/Solar PV rankings | `tests/test_e2e_sandbox.py::test_e2e_24h_synthetic_climate_mass_balance_and_tou_economics` | E2E | PASS |
| 8 | 5 Hz WS streaming + `filter_clogging` + frost guard + REST `/overrides` recovery | `tests/test_e2e_sandbox.py::test_e2e_websocket_5hz_overrides_frost_guard_and_clogging_recovery` | E2E | PASS |
| 9 | Visual psychrometric collapse & P&ID `< 100 ms` p95 render synchronized with sandbox | `tests/test_e2e_sandbox.py::test_e2e_visual_twin_sync_and_frame_latency` | E2E/perf | PASS |
| 10 | Streamlit `AppTest` UI workflows (presets, sliders, frost guard, clogging, auto-opt) | `tests/test_e2e_sandbox.py::test_e2e_streamlit_app_ui_workflows` | UI E2E | PASS |

---

## 5. Final Coverage Summary (`.\.venv\Scripts\pytest.exe -v --cov=src --cov-report=term-missing`)

- **Total Result:** **224 passed, 0 failed, 0 skipped** in `64.31s`
- **Overall `src/` Statement Coverage:** **95%** (`1994 stmts, 108 missed`)
  - `src/sandbox.py`: **91%** (`457 stmts, 40 missed`)
  - `src/api.py`: **89%** (`87 stmts, 10 missed`)
  - `src/visuals.py`: **95%** (`130 stmts, 7 missed`)
  - Existing backend modules (`src/__init__.py`, `schemas.py`, `physics.py`, `optimizer.py`, `economics.py`, `db.py`, `ml_engine.py`, `weather_client.py`, `diagnostics.py`, `simulator.py`, `benchmark.py`): **91%–100%** (unchanged & 100% passing).
