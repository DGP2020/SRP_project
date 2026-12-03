# ADR-0005: Coupled Thermal Setpoint Optimizer with Vectorized Grid Warm-Start and Powell Refinement

**Date**: 2026-12-03
**Status**: accepted
**Deciders**: Hybrid SIL AWG Digital Twin Backend Engineering Team

## Context

The AWG Digital Twin closes the loop by recommending optimal evaporator ($T_{\text{evp}}$) and TEC cold-side ($T_{\text{cold}}$) setpoints that minimize Specific Energy Consumption ($\text{kWh/L}$) while guaranteeing condensation margin ($0 \le T_{\text{cold}} \le T_{\text{evp}} \le T_{\text{dp}} - 0.5^\circ\text{C}$) and preventing Peltier heatsink overheating ($T_{\text{h\_TEC}} \le 65^\circ\text{C}$).

Two core engineering hazards exist if setpoint optimization is implemented naively:
1. **Thermodynamic Decoupling Hazard**: Varying $T_{\text{cold}}$ and $T_{\text{evp}}$ in the ML feature vector while holding $T_{\text{hot}}$ and $T_{\text{h\_TEC}}$ constant lets the optimizer artificially freeze $T_{\text{cold}}$ toward $0^\circ\text{C}$ without incurring higher hot-side rejection temperatures, TEC thermal-lift quadratic power penalties, or heatsink thermal-limit violations.
2. **Hot-Path Latency Hazard**: Evaluating full `predict()` with live `shap.TreeExplainer`, DataFrame construction, or global population-based solvers (e.g., `differential_evolution`) inside every objective evaluation blows well past the `< 250 ms` optimizer budget (`ADR-0002`).

## Decision

We implement `src/optimizer.py` with two coupled components:
1. **`ThermalCouplingModel`**:
   - Models $T_{\text{hot}}(T_{\text{cold}}, T_{\text{amb}})$ as a smooth, strictly monotonic function of ambient temperature and cooling lift ($T_{\text{amb}} - T_{\text{cold}}$ via numerically stable softplus), calibrated to the operating envelope in `data/raw/awg_historical.csv` and `models/scaler_metadata.json`.
   - Models $T_{\text{h\_TEC}}(T_{\text{hot}}, v_{\text{wind}}, \Delta T_{\text{fouling}}, T_{\text{amb}})$ with monotonic increases in $T_{\text{hot}}$ and heatsink fouling offset, and bounded convective cooling reduction from ambient wind speed $v_{\text{wind}}$.
2. **`SetpointOptimizer` (Hybrid Grid Warm-Start + SciPy Powell)**:
   - Evaluates a vectorized coarse grid over feasible $(T_{\text{evp}}, T_{\text{cold}})$ pairs using **one single** `HybridPredictor.predict_raw_batch(X)` call (~2–3 ms) combined with `src.physics.apply_condensation_gate` and `estimate_tec_energy_kwh`.
   - Refines locally around the best warm-start point via `scipy.optimize.minimize(..., method="Powell", options={"maxiter": 30, "xtol": 0.25, "ftol": 1e-3})` using an in-place pre-allocated `(1, 13)` `float32` NumPy buffer and `predict_raw_batch` (zero SHAP, zero DataFrames, zero Pydantic allocation inside the inner objective loop).
   - Enforces a quadratic thermal penalty $\lambda_{\text{thermal}} \cdot \max(0, T_{\text{h\_TEC}} - T_{\text{limit}})^2$ and selects the lowest-SEC feasible candidate, with a baseline safeguard so `expected_kwh_per_l <= baseline_kwh_per_l` holds whenever the baseline telemetry point is itself feasible.
   - Returns `optimization_converged=False` gracefully without crashing when `Dew_Point_Temp <= 0.5` C or no point satisfies the thermal ceiling.

## Alternatives Considered

### Alternative 1: SciPy `differential_evolution` or Multi-Start SLSQP over Raw `predict()`
- **Pros**: Global search without manual warm-start grid construction; gradient-based convergence on smooth surfaces.
- **Cons**: Tree-based XGBoost step functions are piecewise-constant with zero/noisy finite-difference gradients (hurting `SLSQP`), and global evolutionary search requires hundreds to thousands of evaluations (`> 500–1500 ms` on CPU).
- **Why not**: Fails the `< 250 ms` solver latency budget and finite-difference gradient assumptions on tree ensembles.

### Alternative 2: Uncoupled Setpoint Search (Holding $T_{\text{hot}}$ and $T_{\text{h\_TEC}}$ Fixed)
- **Pros**: Simpler 2-variable feature substitution without thermal coupling equations.
- **Cons**: Produces physically impossible cold-side setpoints that ignore Peltier waste-heat rejection and bypass the $65^\circ\text{C}$ heatsink thermal safety ceiling.
- **Why not**: Violates coupled Peltier thermodynamics and thermal safety constraints.

## Consequences

### Positive
- Keeps `HybridPredictor._explainer` completely uninitialized (`None`) during optimization, preserving lazy-loading invariants (`ADR-0002`).
- Combines global basin identification from a single vectorized batch grid call with derivative-free Powell refinement suitable for piecewise-constant XGBoost response surfaces.
- Guarantees monotonic thermal coupling and safe fallback behavior on infeasible dry/cold dew-point edge cases.

### Negative
- `ThermalCouplingModel` uses lumped steady-state parameters calibrated to the baseline SIL envelope; physical hardware retrofits with different heatsink geometry or fan curves require recalibrating coupling coefficients.

### Risks
- **Powell line-search evaluation count spikes on flat plateaus**: Mitigated by starting from the vectorized grid optimum, setting coarse tolerances (`xtol=0.25, ftol=1e-3, maxiter=30`), and verifying `< 250 ms` solve times across 10 diverse weather profiles in `tests/test_optimizer.py`.

## Amendment (TICKET-008 Empirical Optimization)
- **Observation**: Closed-loop E2E profiling in `TICKET-008` revealed that `xgboost.Booster.inplace_predict` on Windows incurs ~10–27 ms fixed C++/Python dispatch overhead even for a single `(1, 13)` row, whereas a batched `(100, 13)` `inplace_predict` call completes in ~15 ms. Consequently, 15–60 sequential 1-row SciPy `Powell`/`Nelder-Mead` callbacks caused closed-loop optimization ticks to spike to 766–860 ms p95.
- **Update**: Replaced the sequential 1-row SciPy loop in `SetpointOptimizer.optimize` with a 3-stage vectorized coarse (`14x14`) → fine (`9x9`) → micro (`9x9`, ~0.09 °C resolution) batch grid refinement (4 total `predict_raw_batch` calls including baseline `predict_fast`), reducing full optimization loop latency to `< 25 ms` p95 (`< 350 ms/tick` E2E budget).
