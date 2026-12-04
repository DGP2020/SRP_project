# AWG Digital Twin

A **Software-in-the-Loop (SIL) Hybrid Digital Twin** for a solar-assisted **Thermoelectric Cooler (TEC) Atmospheric Water Generator (AWG)**. It combines first-principles psychrometric physics, an XGBoost + SHAP residual/yield engine, constrained setpoint optimization, anomaly diagnostics, and Kerala (KSEB) economic feasibility modeling.

---

## Architecture

The system is organized as a modular closed-loop SIL pipeline:

```mermaid
flowchart LR
    W["Weather & Telemetry<br/>(weather_client.py / Parquet)"] --> P["Virtual AWG Plant<br/>(simulator.py)"]
    P -->|Sensor State| H["Hybrid Physics + ML<br/>(physics.py + ml_engine.py)"]
    H -->|Yield & SHAP| O["Setpoint Optimizer<br/>(optimizer.py)"]
    O -->|"(Tevp, Tcold) Setpoints"| P
    H --> D["Diagnostics & RUL<br/>(diagnostics.py)"]
    H --> E["KSEB Economics & Sandbox<br/>(economics.py / sandbox.py)"]
    P & H & D & E --> S["SQLite WAL Store<br/>(db.py)"]
    S --> UI["NiceGUI + FastAPI Unified App<br/>(nicegui_app.py / nicegui_state.py / visuals.py)"]
    S --> API["REST & WebSocket API<br/>(api.py)"]
    S -.->|Legacy UI| ST["Streamlit Dashboard<br/>(app.py)"]
```

### Core Layers

| Layer | Modules | Responsibility |
| :--- | :--- | :--- |
| **SIL Plant & Data** | `src/weather_client.py`, `src/simulator.py`, `src/db.py`, `src/schemas.py` | Open-Meteo hourly weather ingestion with local JSON cache fallback; deterministic `VirtualAWGPlant` emulator with coupled Peltier thermal dynamics, sensor noise, and fault injection; thread-safe SQLite WAL persistence; Pydantic v2 contracts. |
| **Hybrid Physics + ML** | `src/physics.py`, `src/ml_engine.py` | Pure-stdlib psychrometric equations, thermodynamic condensation gate, and TEC power model; lazy-loaded XGBoost water-yield predictor with `shap.TreeExplainer` attribution. |
| **Control & Diagnostics** | `src/optimizer.py`, `src/diagnostics.py` | Three-stage vectorized grid refinement over `(Tevp, Tcold)` for water-energy optimization; dual-layer residual anomaly detection and Remaining Useful Life (RUL) tracking. |
| **Economics & Sandbox** | `src/economics.py`, `src/sandbox.py` | KSEB electricity tariff slab engine and 12-month Kerala seasonal simulation; moist-air enthalpy, frost-protection guard, storage/filtration mass balance, and Time-of-Use + Solar PV scheduling. |
| **UI, API & Benchmarking** | `nicegui_app.py`, `src/nicegui_state.py`, `src/visuals.py`, `src/api.py`, `src/benchmark.py`, `app.py` | Primary NiceGUI + FastAPI unified Digital Twin UI (`nicegui_app.py`) with reactive session state, Plotly psychrometric charts, and inline SVG P&ID schematics; decoupled REST + WebSocket API; off-hot-path benchmarking; legacy Streamlit UI (`app.py`). |

---

## Repository Structure

```text
.
├── nicegui_app.py          # Primary NiceGUI + FastAPI unified Digital Twin UI
├── app.py                  # Legacy Streamlit Digital Twin dashboard
├── pyproject.toml          # Project metadata and optional extras (nicegui, ui, api, dev, sandbox)
├── src/                    # Core Digital Twin engine, SIL simulator, optimizer, API, and visuals
├── scripts/                # Synthetic AWG dataset generation utilities
├── models/                 # Trained model artifacts
├── data/                   # Processed datasets and weather cache
├── docs/                   # Architecture Decision Records (ADRs)
└── tests/                  # Unit, integration, and E2E test suite
```

---

## Quick Start (NiceGUI App)

1. **Create and activate a virtual environment** (Python `>= 3.10`):
   ```powershell
   # Windows PowerShell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   ```bash
   # macOS / Linux
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. **Install dependencies**:
   ```bash
   pip install -e ".[dev,sandbox]"
   ```

3. **Run the NiceGUI Digital Twin** (starts unified UI + FastAPI REST/WebSocket server):
   ```bash
   python nicegui_app.py
   ```
   Then open **http://127.0.0.1:8080** in your browser (override port with `PORT=8081 python nicegui_app.py` if needed).

4. **Run the test suite**:
   ```bash
   pytest
   ```

5. **Legacy Streamlit UI** (optional):
   ```bash
   streamlit run app.py
   ```
