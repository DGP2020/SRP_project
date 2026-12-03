# Hybrid SIL AWG Digital Twin — Sprint Progress Tracker

## Sprint Scope Note
This sprint delivers the **Hybrid SIL AWG Digital Twin Backend** (`TICKET-001` through `TICKET-006`, `TICKET-009`, `TICKET-008`).  
**Deferred:** `TICKET-007` (Interactive Streamlit Web UI / `app.py`) is explicitly deferred to the Frontend Sprint.

## Ticket Status Board

| Ticket | Title | Scope / Modules | Status | Notes |
|--------|-------|-----------------|--------|-------|
| `TICKET-001` | Project Scaffolding, Schemas, SQLite WAL & ADRs | `pyproject.toml`, `.gitignore`, `src/schemas.py`, `src/db.py`, `docs/adr/` | IN PROGRESS | Environment setup, Red/Green TDD in progress |
| `TICKET-002` | Psychrometric Physics & TEC Energy Estimator | `src/physics.py`, `tests/test_physics.py` | PENDING | Depends on `TICKET-001` |
| `TICKET-003` | XGBoost Model Wrapper & Live SHAP Attribution | `src/ml_engine.py`, `tests/test_ml_engine.py` | PENDING | Depends on `TICKET-001`, `TICKET-002` |
| `TICKET-004` | Dual-Layer Anomaly Detection & Predictive Maintenance | `src/diagnostics.py`, `tests/test_diagnostics.py` | PENDING | Depends on `TICKET-002`, `TICKET-003` |
| `TICKET-005` | Constrained Water-Energy Setpoint Optimizer | `src/optimizer.py`, `tests/test_optimizer.py` | PENDING | Depends on `TICKET-002`, `TICKET-003` |
| `TICKET-006` | Live Weather Client & Virtual AWG Plant Simulator (SIL) | `src/weather_client.py`, `src/simulator.py`, `tests/test_simulator.py` | PENDING | Depends on `TICKET-001`, `TICKET-005` |
| `TICKET-007` | Interactive Digital Twin Command Center (`app.py`) | `app.py` | DEFERRED | Deferred to Frontend Sprint |
| `TICKET-009` | Economics (KSEB Tariffs) & Kerala Seasonal Simulation | `src/economics.py`, `tests/test_economics.py` | PENDING | Backend economics & 12-month profile |
| `TICKET-008` | End-to-End Integration Test & Latency Benchmark | `tests/test_integration.py` | PENDING | Depends on `TICKET-001`..`TICKET-006`, `TICKET-009` |

---

## Environment & Execution Commands
- Pending `.venv` creation and package installation verification.
