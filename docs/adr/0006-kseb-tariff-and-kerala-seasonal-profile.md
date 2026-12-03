# ADR-0006: KSEB Tariff Structure and 12-Month Kerala Seasonal Profile Design

**Date**: 2026-12-03
**Status**: accepted
**Deciders**: Hybrid SIL AWG Digital Twin Backend Engineering Team

## Context

To evaluate whether Atmospheric Water Generation (AWG) is economically viable in coastal Kerala (specifically Kollam), the Digital Twin needs:
1. An electricity cost model reflecting the Kerala State Electricity Board (KSEB) billing structure for both residential (`domestic`) and small-business (`commercial`) consumers, rather than a flat single tariff rate.
2. A representative 12-month coastal Kerala climate baseline (`data/processed/kollam_12month_climate.csv`) and off-hot-path simulation runner (`run_kerala_seasonal_simulation`) that pairs hourly `HybridPredictor` predictions with realistic ambient-conditioned machine setpoints coupled via `ThermalCouplingModel`.

Without careful modeling, two pitfalls arise:
- **Flat-rate distortion**: Treating KSEB tariffs as a constant rate ignores the transition from telescopic domestic slabs ($\le 250\text{ kWh/month}$) to non-telescopic bracket rates ($> 250\text{ kWh/month}$) and understates operating cost when running 24/7.
- **Time-unit and setpoint mismatch**: `HybridPredictor` outputs hourly yield (`L/hr`), whereas seasonal reporting operates on daily (`L/day`, `kWh/day`) and monthly (`kWh/month`) horizons. Using a single hardcoded `(Tevp, Tcold, Thot, Th_TEC)` tuple across all 12 months breaks thermodynamic coupling and causes artificial condensation failures or unrealistic energy estimates.

## Decision

We implement `src/economics.py` and `data/processed/kollam_12month_climate.csv` with the following architecture:

1. **`KSEBTariffCalculator`**:
   - **`domestic` (LT-I(a) progressive model)**:
     - Telescopic slabs up to `250 kWh/month`: `0–50` (`3.25 INR/kWh`), `51–100` (`4.05`), `101–150` (`5.10`), `151–200` (`6.95`), `201–250` (`8.20`). Effective unit rate increases monotonically up to `5.51 INR/kWh` at `250 kWh`.
     - Non-telescopic flat brackets above `250 kWh/month`: `251–300` (`6.40 INR/kWh`), `301–350` (`7.25`), `351–400` (`7.60`), `401–500` (`7.90`), `> 500` (`8.80`).
   - **`commercial` (LT-VII(A) progressive bracket model)**:
     - Non-telescopic flat brackets: `0–100` (`6.05 INR/kWh`), `101–200` (`6.80`), `201–300` (`7.50`), `301–500` (`8.15`), `> 500` (`9.30`).
   - Rejects invalid tariff categories or negative/non-finite kWh inputs with `ValueError`, and returns `0.0` energy charge with the base slab rate at `0.0 kWh`.

2. **Zero-Yield Safe `calculate_economic_report`**:
   - Computes `litres_per_kwh`, `unit_rate_inr_per_kwh`, `cost_per_litre_inr`, and benchmark comparisons against bottled water (`20.0 INR/L` default) and bulk tanker water (`0.50 INR/L` default).
   - When `yield_l == 0.0`, safely returns `litres_per_kwh = 0.0`, `cost_per_litre_inr = None`, and `False` for both `is_cheaper_*` flags without raising `ZeroDivisionError`.

3. **Kollam 12-Month Climate Baseline & Coupled Regime Simulation**:
   - `data/processed/kollam_12month_climate.csv` captures 12 monthly climatological profiles across Kerala's four IMD seasons (`Winter`: Dec–Feb, `Summer`: Mar–May, `SW Monsoon`: Jun–Sep, `NE Monsoon`: Oct–Nov) with `Dew_Point_Temp` computed psychrometrically via `src.physics.calc_dew_point` (`< 0.01 C` error).
   - `compute_regime_setpoints` derives ambient- and dew-point-conditioned `(Tevp, Tcold)` targets for three selectable regimes (`"conservative"`, `"nominal"`, `"high_cooling"`) and couples `(Thot, Th_TEC)` through `ThermalCouplingModel`.
   - `run_kerala_seasonal_simulation` evaluates `HybridPredictor.predict_fast(packet, dt_hours=1.0)` per month, scales daily yield and energy cleanly by `operating_hours_per_day`, computes monthly kWh for KSEB slab lookup, and records `is_ood`.
   - `summarize_seasonal_comparison` dynamically computes Peak Summer vs. SW Monsoon yield, efficiency (`L/kWh`), and unit water cost (`INR/L`) metrics without hardcoded values.

## Alternatives Considered

### Alternative 1: Single Flat Electricity Rate (e.g., 6.50 INR/kWh)
- **Pros**: Trivial arithmetic with no bracket lookup logic.
- **Cons**: Fails to capture domestic telescopic subsidies vs. high-consumption commercial or non-telescopic domestic penalties under 24/7 AWG operation.
- **Why not**: Under-represents real KSEB tariff behavior needed for Kerala deployment feasibility analysis.

### Alternative 2: Static Hardware Setpoints Across All 12 Months
- **Pros**: Eliminates regime calculation and `ThermalCouplingModel` dependency in `src/economics.py`.
- **Cons**: Ignores seasonal dew-point shifts (`21.07 C` in January vs. `26.74 C` in May), causing unrealistic coil temperature margins and decoupling `Thot`/`Th_TEC` from ambient heat rejection.
- **Why not**: Violates coupled Peltier thermodynamics and produces distorted seasonal energy trends.

## Consequences

### Positive
- Keeps all seasonal simulation and tariff calculations off the real-time control hot path (`ADR-0002`).
- Ensures thermodynamic and OOD consistency across `src/physics.py`, `src/ml_engine.py`, `src/optimizer.py`, and `src/economics.py`.
- Provides dynamic, non-hardcoded seasonal insights (under nominal 24 h/day domestic operation on the baseline Kollam profile: `5,310.5 L/yr`, `4,103.1 kWh/yr`, SW Monsoon achieving `+3.16%` higher `L/kWh` and `6.45%` lower `INR/L` cost than Summer).

### Negative
- KSEB tariff slabs are periodic regulatory schedules and will require parameter updates if Kerala SERC revises LT-I(a) or LT-VII(A) brackets.

### Risks
- **Tariff cliff discontinuity at 250 kWh**: Crossing from `250 kWh` telescopic to `251 kWh` non-telescopic increases effective unit rate from `5.51` to `6.40 INR/kWh`. Mitigated by keeping both effective rates monotonically non-decreasing across brackets and explicitly exposing `unit_rate_inr_per_kwh` in `EconomicReport`.
