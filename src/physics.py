"""Psychrometric physics, thermodynamic condensation gate, and TEC energy model.

Pure standard-library math implementation (zero heavy ML/HTTP imports) to keep
hot-path inference and optimization well within ADR-0002 latency budgets.
"""

from __future__ import annotations

import math

_MAGNUS_A = 17.625
_MAGNUS_B = 243.04
_BUCK_C1 = 0.61121
_BUCK_C2 = 18.678
_BUCK_C3 = 234.5
_BUCK_C4 = 257.14
_MOL_MASS_RATIO = 0.62198
_SEC_PER_HOUR = 3600.0
_WATER_KG_PER_LITRE = 1.0
_YIELD_DENOM_FLOOR_L = 1e-4

# First-principles + lumped TEC power model constants (kW)
_TEC_PARASITIC_BASE_KW = 0.08
_TEC_LIFT_LINEAR_KW_PER_C = 0.0045
_TEC_LIFT_QUAD_KW_PER_C2 = 0.00004
_TEC_HEATSINK_KW_PER_C = 0.005


def _validate_finite(value: float, name: str) -> float:
    """Convert numeric input to float and reject NaN/Inf values."""
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return val


def calc_saturation_vapor_pressure(temp_c: float) -> float:
    """Calculate saturation vapor pressure (kPa) via the Arden Buck equation."""
    t = _validate_finite(temp_c, "temp_c")
    if t <= -_BUCK_C4:
        raise ValueError(f"temp_c must exceed -{_BUCK_C4} C, got {temp_c!r}")
    exponent = (_BUCK_C2 - (t / _BUCK_C3)) * (t / (_BUCK_C4 + t))
    return _BUCK_C1 * math.exp(exponent)


def calc_humidity_ratio(
    temp_c: float,
    rh_pct: float,
    pressure_kpa: float = 101.325,
) -> float:
    """Calculate humidity ratio (kg_water / kg_dry_air) at given T, RH, and pressure."""
    t = _validate_finite(temp_c, "temp_c")
    rh = _validate_finite(rh_pct, "rh_pct")
    p = _validate_finite(pressure_kpa, "pressure_kpa")

    if rh < 0.0 or rh > 100.0:
        raise ValueError(f"rh_pct must be within [0, 100], got {rh_pct!r}")
    if p <= 0.0:
        raise ValueError(f"pressure_kpa must be positive, got {pressure_kpa!r}")

    es_kpa = calc_saturation_vapor_pressure(t)
    if rh == 0.0:
        return 0.0

    ea_kpa = (rh / 100.0) * es_kpa
    if p <= ea_kpa:
        raise ValueError(
            f"pressure_kpa ({p}) must exceed partial vapor pressure ({ea_kpa:.4f} kPa)"
        )
    return _MOL_MASS_RATIO * ea_kpa / (p - ea_kpa)


def calc_dew_point(temp_c: float, rh_pct: float) -> float:
    """Calculate dew point temperature (C) using the Magnus-Tetens inverse formula."""
    t = _validate_finite(temp_c, "temp_c")
    rh = _validate_finite(rh_pct, "rh_pct")

    if rh <= 0.0 or rh > 100.0:
        raise ValueError(f"rh_pct must be within (0, 100], got {rh_pct!r}")
    if t <= -_MAGNUS_B:
        raise ValueError(f"temp_c must exceed -{_MAGNUS_B} C, got {temp_c!r}")

    gamma = math.log(rh / 100.0) + (_MAGNUS_A * t) / (_MAGNUS_B + t)
    if gamma >= _MAGNUS_A:
        raise ValueError(f"Magnus-Tetens denominator degenerate for temp_c={temp_c!r}")
    return (_MAGNUS_B * gamma) / (_MAGNUS_A - gamma)


def calc_psychrometric_max_yield_l(
    ambient_temp_c: float,
    rh_pct: float,
    tevp_c: float,
    pressure_kpa: float = 101.325,
    airflow_kg_s: float = 0.05,
    dt_hours: float = 1.0,
) -> float:
    """Compute theoretical thermodynamic upper-bound water yield (L) across the coil."""
    t_amb = _validate_finite(ambient_temp_c, "ambient_temp_c")
    rh = _validate_finite(rh_pct, "rh_pct")
    t_evp = _validate_finite(tevp_c, "tevp_c")
    p = _validate_finite(pressure_kpa, "pressure_kpa")
    airflow = _validate_finite(airflow_kg_s, "airflow_kg_s")
    dt = _validate_finite(dt_hours, "dt_hours")

    if airflow < 0.0:
        raise ValueError(f"airflow_kg_s must be non-negative, got {airflow_kg_s!r}")
    if dt < 0.0:
        raise ValueError(f"dt_hours must be non-negative, got {dt_hours!r}")

    w_in = calc_humidity_ratio(t_amb, rh, p)
    calc_saturation_vapor_pressure(t_evp)

    if rh == 0.0 or airflow == 0.0 or dt == 0.0:
        return 0.0

    dew_point = calc_dew_point(t_amb, rh)
    if t_evp >= dew_point:
        return 0.0

    w_out = calc_humidity_ratio(t_evp, 100.0, p)
    delta_w = max(0.0, w_in - w_out)
    air_mass_kg = airflow * _SEC_PER_HOUR * dt
    return (air_mass_kg * delta_w) / _WATER_KG_PER_LITRE


def apply_condensation_gate(
    raw_ml_yield: float,
    tevp: float,
    dew_point: float,
) -> tuple[float, bool]:
    """Enforce thermodynamic condensation boundary on raw ML yield predictions."""
    raw = _validate_finite(raw_ml_yield, "raw_ml_yield")
    t_evp = _validate_finite(tevp, "tevp")
    t_dp = _validate_finite(dew_point, "dew_point")

    if t_evp >= t_dp:
        return (0.0, False)
    return (max(0.0, raw), True)


def estimate_tec_power_kw(
    thot: float,
    tcold: float,
    th_tec: float,
    ambient_temp: float,
) -> float:
    """Estimate instantaneous electrical draw (kW) of the TEC array and auxiliaries."""
    t_hot = _validate_finite(thot, "thot")
    t_cold = _validate_finite(tcold, "tcold")
    t_htec = _validate_finite(th_tec, "th_tec")
    t_amb = _validate_finite(ambient_temp, "ambient_temp")

    thermal_lift = max(0.0, t_hot - t_cold)
    heatsink_load = max(0.0, t_htec - t_amb)
    return (
        _TEC_PARASITIC_BASE_KW
        + _TEC_LIFT_LINEAR_KW_PER_C * thermal_lift
        + _TEC_LIFT_QUAD_KW_PER_C2 * (thermal_lift**2)
        + _TEC_HEATSINK_KW_PER_C * heatsink_load
    )


def estimate_tec_energy_kwh(
    thot: float,
    tcold: float,
    th_tec: float,
    ambient_temp: float,
    dt_hours: float = 1.0,
) -> float:
    """Estimate electrical energy (kWh) consumed over dt_hours."""
    dt = _validate_finite(dt_hours, "dt_hours")
    if dt < 0.0:
        raise ValueError(f"dt_hours must be non-negative, got {dt_hours!r}")
    return estimate_tec_power_kw(thot, tcold, th_tec, ambient_temp) * dt


def calc_specific_energy_kwh_per_l(energy_kwh: float, yield_l: float) -> float:
    """Compute Specific Energy Consumption (kWh/L) with a 1e-4 L zero-yield floor."""
    energy = _validate_finite(energy_kwh, "energy_kwh")
    yld = _validate_finite(yield_l, "yield_l")
    if energy < 0.0:
        raise ValueError(f"energy_kwh must be non-negative, got {energy_kwh!r}")
    if yld < 0.0:
        raise ValueError(f"yield_l must be non-negative, got {yield_l!r}")
    return energy / max(yld, _YIELD_DENOM_FLOOR_L)
