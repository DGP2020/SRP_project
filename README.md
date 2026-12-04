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
    S --> UI["Streamlit UI & Visuals<br/>(app.py / visuals.py)"]
    S --> API["FastAPI + WebSocket<br/>(api.py)"]
```

### Core Layers

| Layer | Modules | Responsibility |
| :--- | :--- | :--- |
| **SIL Plant & Data** | `src/weather_client.py`, `src/simulator.py`, `src/db.py`, `src/schemas.py` | Open-Meteo hourly weather ingestion with local JSON cache fallback; deterministic `VirtualAWGPlant` emulator with coupled Peltier thermal dynamics, sensor noise, and fault injection; thread-safe SQLite WAL persistence; Pydantic v2 contracts. |
| **Hybrid Physics + ML** | `src/physics.py`, `src/ml_engine.py` | Pure-stdlib psychrometric equations, thermodynamic condensation gate, and TEC power model; lazy-loaded XGBoost water-yield predictor with `shap.TreeExplainer` attribution. |
| **Control & Diagnostics** | `src/optimizer.py`, `src/diagnostics.py` | Three-stage vectorized grid refinement over `(Tevp, Tcold)` for water-energy optimization; dual-layer residual anomaly detection and Remaining Useful Life (RUL) tracking. |
| **Economics & Sandbox** | `src/economics.py`, `src/sandbox.py` | KSEB electricity tariff slab engine and 12-month Kerala seasonal simulation; moist-air enthalpy, frost-protection guard, storage/filtration mass balance, and Time-of-Use + Solar PV scheduling. |
| **UI, API & Benchmarking** | `app.py`, `src/visuals.py`, `src/api.py`, `src/benchmark.py` | Interactive Streamlit Digital Twin dashboard with Plotly psychrometric charts and inline SVG P&ID schematics; decoupled FastAPI + WebSocket API; off-hot-path multi-baseline and SHAP benchmarking. |

---

## Repository Structure

```text
.
├── app.py                  # Streamlit Digital Twin dashboard
├── pyproject.toml          # Project metadata and optional extras (ui, api, dev, sandbox)
├── src/                    # Core Digital Twin engine, SIL simulator, optimizer, API, and visuals
├── scripts/                # Synthetic AWG dataset generation utilities
├── models/                 # Trained model artifacts
├── data/                   # Processed datasets and weather cache
├── docs/                   # Architecture Decision Records (ADRs)
└── tests/                  # Unit, integration, and E2E test suite
```

---

## Quick Start

1. **Install dependencies** (Python `>= 3.10`):
   ```bash
   pip install -e ".[dev,ui,api]"
   ```

2. **Run the test suite**:
   ```bash
   pytest
   ```

3. **Launch the Streamlit Digital Twin**:
   ```bash
   streamlit run app.py
   ```

4. **Launch the FastAPI + WebSocket server** (optional):
   ```bash
   uvicorn src.api:app --reload
   ```
