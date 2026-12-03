# ADR-0001: Hybrid SIL Backend Architecture, Data Contracts, and Persistence

**Date**: 2026-12-03
**Status**: accepted
**Deciders**: Hybrid SIL AWG Digital Twin Backend Engineering Team

## Context

The Atmospheric Water Generation (AWG) project transitions from a static historical XGBoost regression script into a real-time Software-in-the-Loop (SIL) Hybrid Digital Twin for a solar-assisted Thermoelectric Cooler (TEC) AWG unit. The backend sprint excludes any Streamlit or web UI (`TICKET-007` deferred to the Frontend Sprint) and must strictly preserve the academic honesty boundary: no physical IIoT hardware sensor streams exist in this prototype, and all telemetry originates from historical dataset replay or the `VirtualAWGPlant` SIL emulator. At the same time, the system must run locally on consumer hardware (8 GB RAM) with strict type safety across modules, thermodynamic consistency, and concurrent telemetry persistence without external brokers.

## Decision

We adopt a modular Python 3.11+ backend architecture built around:
1. **Strict Pydantic v2 Data Contracts (`src/schemas.py`)**: All telemetry, prediction, diagnostic, control setpoint, economic, and seasonal outputs are validated against explicit schemas with physical bounds and a canonical 13-feature ordering (`CANONICAL_FEATURES`).
2. **Embedded SQLite Persistence in WAL Mode (`src/db.py`)**: All state (`telemetry_log`, `predictions_log`, `diagnostics_log`, `control_actions`) is persisted locally in SQLite configured with `PRAGMA journal_mode=WAL;`, `PRAGMA synchronous=NORMAL;`, and `PRAGMA busy_timeout=5000;` with thread-safe locking and optional ring-buffer pruning.
3. **Explicit SIL Asset Boundary (`VirtualAWGPlant`)**: `src/simulator.py` is explicitly documented and scoped as a Software-in-the-Loop (SIL) Virtual AWG Plant Emulator (supporting historical replay, weather-driven state, Gaussian noise, fault injection, and closed-loop setpoint actuation), cleanly separated from any future physical IIoT hardware integration.

## Alternatives Considered

### Alternative 1: Kafka / PostgreSQL / Redis Broker Stack
- **Pros**: Production-grade distributed streaming and multi-node persistence.
- **Cons**: Heavy JVM/container overhead, exceeds 8 GB RAM local consumer laptop budget, unnecessary operational complexity for a single-node SIL Digital Twin prototype.
- **Why not**: Violates the lightweight local execution architectural invariant.

### Alternative 2: Unvalidated Plain Dictionaries and CSV/JSON File Logging
- **Pros**: Minimal boilerplate.
- **Cons**: Silent feature-order drift across the 13 XGBoost inputs, no physical bounds enforcement (e.g., RH > 100%), and race conditions / file corruption under concurrent reads and writes.
- **Why not**: Unsafe for closed-loop control and fails concurrency/validation requirements.

## Consequences

### Positive
- Zero external infrastructure dependencies; runs out of the box with local Python and SQLite.
- Concurrent multi-threaded readers and writers operate safely without `OperationalError` database locks.
- Clear architectural boundary between the completed SIL software prototype and future physical IIoT hardware deployment.

### Negative
- Single-node SQLite WAL limits write scaling to one local machine (acceptable for SIL prototype scope).
- Strict Pydantic validation rejects malformed or out-of-bounds raw records unless normalized upstream via `CONTEXT_COLUMN_ALIASES`.

### Risks
- **Schema drift between raw CSV headers and canonical names**: Mitigated by maintaining `CONTEXT_COLUMN_ALIASES` and `CANONICAL_FEATURES` in `src/schemas.py` as the single source of truth.
- **Misrepresentation of SIL emulator as live hardware**: Mitigated by explicit docstrings, ADR documentation, and `fault_mode` / `VirtualAWGPlant` naming.
