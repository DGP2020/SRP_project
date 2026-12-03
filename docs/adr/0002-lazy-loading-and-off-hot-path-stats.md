# ADR-0002: Lazy Loading of Heavy ML/HTTP Dependencies and Off-Hot-Path Statistics

**Date**: 2026-12-03
**Status**: accepted
**Deciders**: Hybrid SIL AWG Digital Twin Backend Engineering Team

## Context

The Digital Twin closed-loop tick executes telemetry ingestion, physics gating, XGBoost inference + SHAP attribution (`predict()`), residual anomaly detection / RUL estimation, and constrained SciPy optimization (`optimizer.py`). The system must satisfy strict real-time latency budgets on CPU:
- `predict()` + live SHAP explanation: `< 50 ms`
- `optimizer.py` setpoint solve: `< 250 ms`
- End-to-end closed-loop tick: `< 350 ms/tick`

Importing heavy libraries (`shap`, `shap.TreeExplainer`, `xgboost`, `httpx`) eagerly at module import time slows startup and test collection, while running multi-baseline model benchmarks, training cross-validation, or global SHAP summary statistics inside the tick loop would blow past the latency budgets.

## Decision

1. **Lazy-Load Heavy Dependencies**: Heavy packages (`shap`, `shap.TreeExplainer`, `xgboost` booster loading, `httpx`) are imported lazily inside accessor/factory methods or cached singleton initializers rather than at top-level module import, while reusing already-loaded `TreeExplainer` and `Booster` instances across ticks on the hot path.
2. **Strict Separation of Hot Path vs. Offline/Batch Analytics**:
   - **Hot Path (per tick)**: Lightweight Pydantic validation (or `__slots__`-backed internal structures where appropriate), closed-form psychrometrics, cached XGBoost inference + single-row `TreeExplainer`, sliding-window residual diagnostics, and bounded SciPy `Nelder-Mead`/`Powell` optimization.
   - **Off-Hot-Path (training / batch evaluation / reporting)**: Dataset preprocessing, model training, multi-baseline comparisons, global SHAP summary calculations, and empirical benchmark aggregations run strictly offline or in dedicated evaluation utilities—never inside per-tick inference or optimization calls.

## Alternatives Considered

### Alternative 1: Eager Top-Level Imports and Per-Tick Explainer Instantiation
- **Pros**: Slightly simpler module-level code.
- **Cons**: Re-initializing `shap.TreeExplainer` or importing `shap`/`xgboost` on demand causes cold-start spikes of hundreds of milliseconds and degrades per-tick latency.
- **Why not**: Fails the `< 50 ms` prediction and `< 350 ms/tick` end-to-end latency budgets.

### Alternative 2: Computing Global Dataset Statistics and Multi-Model Benchmarks Inline
- **Pros**: Always up-to-date aggregate metrics on every call.
- **Cons**: Multi-second compute overhead per tick and unnecessary memory pressure on 8 GB RAM laptops.
- **Why not**: Violates real-time loop latency budgets and local resource constraints.

## Consequences

### Positive
- Fast module imports (`src.schemas`, `src.db`, `src.physics`) and deterministic hot-path execution within `< 50 ms` predict, `< 250 ms` optimizer, and `< 350 ms/tick` E2E budgets.
- Clean separation between real-time twin execution and offline benchmarking/training scripts.

### Negative
- First invocation of lazy-loaded ML/HTTP components incurs a one-time initialization cost (warmed once before steady-state latency measurements).
- Requires explicit tests verifying both cold initialization and steady-state hot-path latency.

### Risks
- **Hidden import errors until first call**: Mitigated by comprehensive unit and integration tests exercising the lazy-load paths in CI/pytest.
