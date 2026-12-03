# ADR-0003: Gray-Box Condensation Gate and TEC Energy Estimator

**Date**: 2026-12-03
**Status**: accepted
**Deciders**: Hybrid SIL AWG Digital Twin Backend Engineering Team

## Context

A purely black-box ML regressor (such as XGBoost trained on historical telemetry) can emit non-zero or negative water-yield predictions even when the evaporator temperature meets or exceeds the ambient dew point ($T_{\text{evp}} \ge T_{\text{dp}}$), violating conservation of mass and thermodynamic phase-change physics. In addition, the Phase 1 dataset reports water yield without electrical power telemetry, whereas downstream setpoint optimization (`src/optimizer.py`), anomaly diagnostics (`src/diagnostics.py`), and KSEB economic feasibility analysis (`src/economics.py`) require continuous estimates of electrical energy ($\text{kWh}$) and Specific Energy Consumption ($\text{kWh/L}$).

## Decision

We introduce a pure standard-library (`math`) gray-box physics module (`src/physics.py`, zero heavy ML/HTTP imports per ADR-0002) with three core mechanisms:
1. **Psychrometric State & Upper Bound**:
   - Saturation vapor pressure $e_s(T)$ in kPa via the Arden Buck formulation.
   - Humidity ratio $\omega(T, \text{RH}, P)$ in $\text{kg}_{\text{water}}/\text{kg}_{\text{dry air}}$ and Magnus-Tetens inverse dew point $T_{\text{dp}}(T, \text{RH})$ ($a=17.625, b=243.04$).
   - Theoretical psychrometric coil upper bound `calc_psychrometric_max_yield_l` from $(\omega_{\text{in}} - \omega_{\text{sat}}(T_{\text{evp}})) \cdot \dot{m}_{\text{air}} \cdot \Delta t$.
2. **Hard Thermodynamic Condensation Gate (`apply_condensation_gate`)**:
   - Enforces `(0.0, False)` whenever $T_{\text{evp}} \ge T_{\text{dp}}$.
   - Clamps negative ML residual noise via `(max(0.0, raw_ml_yield), True)` when $T_{\text{evp}} < T_{\text{dp}}$.
3. **Lumped TEC Power & Specific Energy Model (`estimate_tec_power_kw`, `estimate_tec_energy_kwh`, `calc_specific_energy_kwh_per_l`)**:
   - Models electrical power as parasitic fan/pump baseline ($0.08\text{ kW}$) plus monotonic linear/quadratic thermal lift terms in $\max(0, T_{\text{hot}} - T_{\text{cold}})$ and heatsink thermal dissipation load $\max(0, T_{\text{h\_TEC}} - T_{\text{amb}})$.
   - Computes Specific Energy Consumption via `energy_kwh / max(yield_l, 1e-4)` so zero-yield operating points degrade smoothly without `ZeroDivisionError`.

## Alternatives Considered

### Alternative 1: Unconstrained Black-Box XGBoost Predictions Only
- **Pros**: No domain equations required.
- **Cons**: Produces physically impossible condensation above dew point and negative yield noise; cannot compute $\text{kWh/L}$ trade-offs for closed-loop setpoint control.
- **Why not**: Violates the core thermodynamic consistency invariant and prevents water-energy co-optimization.

### Alternative 2: High-Fidelity 1D/3D Finite-Element Peltier & Coil Heat-Transfer Solver
- **Pros**: Detailed spatial temperature distributions across fins and Peltier junctions.
- **Cons**: Requires proprietary material/geometry datasheets absent from the Phase 1 dataset and adds multi-millisecond iterative solver overhead inside each optimizer evaluation.
- **Why not**: Violates hot-path latency budgets (`< 250 ms` optimizer solve) and over-specifies unmeasured hardware parameters.

## Consequences

### Positive
- Guarantees zero false-positive condensation predictions when $T_{\text{evp}} \ge T_{\text{dp}}$.
- Sub-microsecond closed-form evaluation inside both per-tick inference (`TICKET-003`) and SciPy setpoint optimization loops (`TICKET-005`).
- Consistent physical energy penalty prevents the optimizer from driving $T_{\text{cold}}$ arbitrarily low without paying thermal-lift energy costs.

### Negative
- Lumped TEC power constants are calibrated for representative small-scale solar-assisted TEC AWG units rather than a specific unmeasured hardware serial number; real deployments should calibrate coefficients against measured watt-meter telemetry.

### Risks
- **Unit mismatch on atmospheric pressure**: Upstream Phase 1 CSV files report pressure in mmHg (`~761.3 mmHg`), whereas `src/physics.py` expects kPa (`101.325 kPa`). Mitigated by explicit parameter naming (`pressure_kpa`), validation (`pressure_kpa <= partial_vapor_pressure` raises `ValueError`), and documented mmHg-to-kPa conversion in `TICKET-003` ingestion.
