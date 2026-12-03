# ADR-0004: Synthetic Baseline Dataset Bootstrap for SIL Digital Twin

**Date**: 2026-12-03
**Status**: accepted
**Deciders**: Hybrid SIL AWG Digital Twin Backend Engineering Team

## Context

The Hybrid SIL AWG Digital Twin requires a clean, deterministic 13-feature dataset (`CANONICAL_FEATURES` + `Actual_Yield_L`) at `data/raw/awg_historical.csv` and a sequential replay stream at `data/processed/test_stream.parquet` to train the baseline XGBoost regressor, calibrate split-conformal prediction intervals, run offline multi-baseline benchmarks, and drive deterministic Software-in-the-Loop (SIL) replay tests.

While `phase1/AWG_Dataset.csv` contains legacy tabular logs with multi-line headers and `mmHg` pressure units, an automated, reproducible bootstrap generator is needed so the backend sprint and CI test suite can generate clean SI-unit (`kPa`, `°C`, `% RH`, `L`) training and replay datasets without manual file wrangling or coupling to real-time physical hardware.

## Decision

We implement a deterministic (`seed=42`) physics-grounded synthetic dataset generator (`scripts/generate_synthetic_awg_data.py`) that simulates Kerala coastal climate profiles across all 12 months and generates:
1. `data/raw/awg_historical.csv` (1,500 rows) with all 13 `CANONICAL_FEATURES` and `Actual_Yield_L`.
2. `data/processed/test_stream.parquet` (200 sequential hourly rows with UTC `timestamp`) for deterministic SIL replay.

Key design properties:
- **Thermodynamic Grounding**: `Dew_Point_Temp` is computed via `src.physics.calc_dew_point`, and target yields derive from `src.physics.calc_psychrometric_max_yield_l` modulated by realistic TEC coil efficiency and bounded sensor noise.
- **Boundary Coverage (~12% Dry Cases)**: Roughly 12% of generated rows intentionally operate at or above dew point (`Tevp >= Dew_Point_Temp`) with `Actual_Yield_L == 0.0` so both training and benchmark evaluation directly exercise the gray-box condensation gate.
- **Drop-In Replacement Contract**: All downstream modules (`src/ml_engine.py`, `src/benchmark.py`) accept any CSV conforming to `CANONICAL_FEATURES` (or `CONTEXT_COLUMN_ALIASES`), meaning `data/raw/awg_historical.csv` is explicitly a **simulated baseline dataset** until real historical AWG logs are placed at `data/raw/awg_historical.csv`.

## Alternatives Considered

### Alternative 1: Directly Hardcoding `phase1/AWG_Dataset.csv` Parsing in Runtime Modules
- **Pros**: Uses raw Phase 1 logs directly.
- **Cons**: `phase1/AWG_Dataset.csv` contains multi-line headers, blank forward-filled cells, time-range strings (`8.00am-8.05am`), and `mmHg` pressures rather than canonical SI units, making tests brittle and tightly coupled to one legacy CSV format.
- **Why not**: Violates clean schema contracts (`TelemetryPacket`) and makes reproducible unit testing harder.

### Alternative 2: Purely Random Uniform Synthetic Data
- **Pros**: Trivial to generate.
- **Cons**: Ignores psychrometric relationships between temperature, relative humidity, dew point, and water yield, producing meaningless SHAP explanations and unrealistic optimizer behavior.
- **Why not**: Undermines gray-box validation, SHAP interpretability, and realistic Kerala seasonal benchmarks.

## Consequences

### Positive
- Fully deterministic (`seed=42`) dataset generation with zero external network or hardware dependencies.
- Seamless drop-in replacement when real historical AWG telemetry logs (in SI units or `CONTEXT_COLUMN_ALIASES` headers) are placed in `data/raw/awg_historical.csv`.
- Reliable ~12% above-dewpoint coverage verifies gray-box condensation gating in both training and benchmarking.

### Negative
- Synthetic baseline metrics (`MAE`, `RMSE`, `R^2`, `conformal_q90`) reflect the simulated physical plant model rather than empirical field hardware variance until replaced by real historical logs.

### Risks
- **Mistaking synthetic metrics for field hardware validation**: Mitigated by documenting the simulated baseline provenance in this ADR and keeping all training/benchmark metrics dynamically computed from whichever CSV is supplied.
