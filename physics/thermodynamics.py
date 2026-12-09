"""
Thermodynamic & Psychrometric Calculation Engine for Atmospheric Water Generation.

All calculations use consistent SI units internally (K, Pa, kg/kg, kg/m^3, kJ/kg, kg/s).
Missing hardware specifications (airflow, cooling capacity, collection efficiency) are
explicitly reported rather than fabricated with arbitrary constants.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import math

from utils.config import MMHG_TO_PA

# Physical constants (dry air and water vapor)
GAS_CONST_DRY_AIR = 287.058       # J / (kg * K)
GAS_CONST_WATER_VAPOR = 461.495   # J / (kg * K)
MOL_MASS_RATIO = 0.621945         # M_water / M_dry_air
CP_DRY_AIR = 1.006                # kJ / (kg * K)
CP_WATER_VAPOR = 1.86             # kJ / (kg * K)
HFG_0_WATER = 2501.0              # kJ / kg at 0 °C
WATER_DENSITY_KG_PER_L = 1.0      # kg / L at ~4-25 °C (approx 0.997-1.000)


def saturation_vapor_pressure_pa(temp_c: float) -> float:
    """
    Compute saturation vapor pressure of water (Pa) using Arden Buck (1981) equation.
    Valid over liquid water (T >= 0 °C) and ice (T < 0 °C).
    """
    if temp_c >= 0.0:
        return 611.21 * math.exp((18.678 - temp_c / 234.5) * (temp_c / (257.14 + temp_c)))
    return 611.15 * math.exp((23.036 - temp_c / 333.7) * (temp_c / (279.82 + temp_c)))


def dew_point_from_vapor_pressure_c(vapor_pressure_pa: float) -> Optional[float]:
    """Invert Magnus formula for dew point temperature (°C) given actual vapor pressure (Pa)."""
    if vapor_pressure_pa <= 0.0:
        return None
    e_hpa = vapor_pressure_pa / 100.0
    a, b = 17.625, 243.04
    gamma = math.log(e_hpa / 6.1094)
    denom = a - gamma
    if abs(denom) < 1e-9:
        return None
    return (b * gamma) / denom


def humidity_ratio_kg_per_kg(vapor_pressure_pa: float, total_pressure_pa: float) -> float:
    """Compute humidity ratio omega (kg water vapor / kg dry air)."""
    dry_pressure = max(total_pressure_pa - vapor_pressure_pa, 1.0)
    return max(0.0, MOL_MASS_RATIO * (vapor_pressure_pa / dry_pressure))


def moist_air_density_kg_m3(
    temp_c: float,
    vapor_pressure_pa: float,
    total_pressure_pa: float,
) -> float:
    """Compute moist air density (kg/m^3) from partial pressures and ideal gas law."""
    temp_k = temp_c + 273.15
    dry_pressure = max(total_pressure_pa - vapor_pressure_pa, 1.0)
    return (dry_pressure / (GAS_CONST_DRY_AIR * temp_k)) + (
        vapor_pressure_pa / (GAS_CONST_WATER_VAPOR * temp_k)
    )


def moist_air_enthalpy_kj_kg(temp_c: float, omega: float) -> float:
    """Compute specific enthalpy of moist air (kJ / kg dry air) relative to 0 °C."""
    return CP_DRY_AIR * temp_c + omega * (HFG_0_WATER + CP_WATER_VAPOR * temp_c)


@dataclass
class ThermodynamicResult:
    """Structured result from the AWG thermodynamic engine."""

    status: str  # "COMPLETE" | "ZERO_CONDENSATION" | "INCOMPLETE_SPECS" | "INVALID_INPUTS"
    status_label: str
    water_output_litres: Optional[float]
    water_rate_l_per_h: Optional[float]
    condensation_possible: bool
    frost_risk: bool
    missing_parameters: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    psychrometrics: Dict[str, Any] = field(default_factory=dict)
    energy_balance: Dict[str, Any] = field(default_factory=dict)
    assumptions: List[str] = field(default_factory=list)


def calculate_awg_thermodynamics(
    ambient_temp_c: Optional[float],
    relative_humidity_pct: Optional[float],
    pressure_mmhg: Optional[float],
    tevp_c: float,
    thot_c: float,
    tcold_c: float,
    th_tec_c: float,
    dew_point_c: Optional[float] = None,
    air_mass_flow_kg_s: Optional[float] = None,
    volumetric_airflow_m3_h: Optional[float] = None,
    cooling_capacity_kw: Optional[float] = None,
    system_efficiency: Optional[float] = None,
    operation_hours: float = 1.0,
) -> ThermodynamicResult:
    """
    Evaluate psychrometric state, condensation feasibility, energy balance, and
    (when hardware flow/capacity specs are provided) thermodynamic water production.
    """
    missing_inputs: List[str] = []
    if ambient_temp_c is None:
        missing_inputs.append("ambient_temp_c")
    if relative_humidity_pct is None:
        missing_inputs.append("relative_humidity_pct")
    if pressure_mmhg is None:
        missing_inputs.append("pressure_mmhg")

    if missing_inputs:
        return ThermodynamicResult(
            status="INVALID_INPUTS",
            status_label="Missing Environmental Inputs",
            water_output_litres=None,
            water_rate_l_per_h=None,
            condensation_possible=False,
            frost_risk=False,
            missing_parameters=missing_inputs,
            warnings=["Environmental telemetry must be fetched before running thermodynamic analysis."],
        )

    warnings: List[str] = []
    rh = max(0.0, min(100.0, float(relative_humidity_pct)))
    if float(relative_humidity_pct) < 0.0 or float(relative_humidity_pct) > 100.0:
        warnings.append(f"Relative humidity {relative_humidity_pct:.1f}% clamped to [0, 100]%.")

    total_pressure_pa = float(pressure_mmhg) * MMHG_TO_PA
    if total_pressure_pa <= 10000.0:
        return ThermodynamicResult(
            status="INVALID_INPUTS",
            status_label="Invalid Atmospheric Pressure",
            water_output_litres=None,
            water_rate_l_per_h=None,
            condensation_possible=False,
            frost_risk=False,
            warnings=[f"Atmospheric pressure ({pressure_mmhg} mmHg) is physically invalid."],
        )

    # Ambient psychrometric state
    es_amb_pa = saturation_vapor_pressure_pa(float(ambient_temp_c))
    e_amb_pa = (rh / 100.0) * es_amb_pa
    calc_dew_point = dew_point_from_vapor_pressure_c(e_amb_pa)
    effective_dew_point = float(dew_point_c) if dew_point_c is not None else calc_dew_point

    omega_in = humidity_ratio_kg_per_kg(e_amb_pa, total_pressure_pa)
    rho_air = moist_air_density_kg_m3(float(ambient_temp_c), e_amb_pa, total_pressure_pa)
    h_in = moist_air_enthalpy_kj_kg(float(ambient_temp_c), omega_in)

    # Coil / evaporator state at Tevp
    es_evap_pa = saturation_vapor_pressure_pa(float(tevp_c))
    omega_sat_evap = humidity_ratio_kg_per_kg(min(es_evap_pa, total_pressure_pa * 0.99), total_pressure_pa)
    h_out_sat = moist_air_enthalpy_kj_kg(float(tevp_c), min(omega_in, omega_sat_evap))

    delta_omega = max(0.0, omega_in - omega_sat_evap)  # kg water / kg dry air
    delta_h_total = max(0.0, h_in - h_out_sat)         # kJ / kg dry air
    sensible_dh = max(0.0, CP_DRY_AIR * (float(ambient_temp_c) - float(tevp_c)))
    latent_dh = max(0.0, delta_omega * HFG_0_WATER)
    shr = (sensible_dh / delta_h_total) if delta_h_total > 1e-6 else None

    condensation_possible = bool(delta_omega > 0.0 and (effective_dew_point is None or tevp_c < effective_dew_point))
    frost_risk = bool(tevp_c < 0.0 and condensation_possible)

    if frost_risk:
        warnings.append(
            f"Evaporator temperature ({tevp_c:.1f} °C) is below freezing; ice/frost accumulation may block airflow."
        )
    if thot_c <= ambient_temp_c:
        warnings.append(
            f"Hot-side temperature ({thot_c:.1f} °C) <= ambient temperature ({ambient_temp_c:.1f} °C); heat rejection gradient is non-positive."
        )
    if th_tec_c <= tcold_c:
        warnings.append(
            f"TEC hot-side ({th_tec_c:.1f} °C) <= cold-side ({tcold_c:.1f} °C); TEC thermal gradient is inverted."
        )

    psychrometrics = {
        "ambient_temp_c": round(float(ambient_temp_c), 2),
        "dew_point_calc_c": round(calc_dew_point, 2) if calc_dew_point is not None else None,
        "dew_point_reported_c": round(float(dew_point_c), 2) if dew_point_c is not None else None,
        "dew_point_margin_c": round((effective_dew_point - tevp_c), 2) if effective_dew_point is not None else None,
        "pressure_pa": round(total_pressure_pa, 1),
        "sat_vapor_pressure_amb_kpa": round(es_amb_pa / 1000.0, 4),
        "actual_vapor_pressure_kpa": round(e_amb_pa / 1000.0, 4),
        "sat_vapor_pressure_evap_kpa": round(es_evap_pa / 1000.0, 4),
        "humidity_ratio_in_g_kg": round(omega_in * 1000.0, 3),
        "humidity_ratio_evap_sat_g_kg": round(omega_sat_evap * 1000.0, 3),
        "extractable_moisture_g_kg": round(delta_omega * 1000.0, 3),
        "moist_air_density_kg_m3": round(rho_air, 4),
        "enthalpy_in_kj_kg": round(h_in, 2),
        "enthalpy_out_kj_kg": round(h_out_sat, 2),
        "enthalpy_drop_kj_kg": round(delta_h_total, 2),
        "sensible_heat_ratio": round(shr, 3) if shr is not None else None,
        "tec_temp_lift_c": round(th_tec_c - tcold_c, 2),
        "condenser_ambient_diff_c": round(thot_c - float(ambient_temp_c), 2),
    }

    # If Tevp >= dew point, condensation is physically zero regardless of airflow
    if not condensation_possible:
        return ThermodynamicResult(
            status="ZERO_CONDENSATION",
            status_label="Below Condensation Threshold (Tevp >= Dew Point)",
            water_output_litres=0.0,
            water_rate_l_per_h=0.0,
            condensation_possible=False,
            frost_risk=False,
            missing_parameters=_identify_missing_hardware_specs(
                air_mass_flow_kg_s, volumetric_airflow_m3_h, cooling_capacity_kw, system_efficiency
            ),
            warnings=warnings + [
                f"Evaporator temperature ({tevp_c:.1f} °C) is at or above the dew point ({effective_dew_point:.1f} °C); zero condensation occurs."
                if effective_dew_point is not None
                else "Moisture saturation threshold not crossed; zero condensation occurs."
            ],
            psychrometrics=psychrometrics,
            energy_balance={
                "sensible_cooling_kj_kg": round(sensible_dh, 2),
                "latent_cooling_kj_kg": 0.0,
                "total_cooling_kj_kg": round(delta_h_total, 2),
                "specific_energy_kwh_per_l": None,
            },
            assumptions=[
                "Ideal psychrometric equilibrium evaluated at evaporator temperature Tevp.",
                "No arbitrary airflow or efficiency constants assumed.",
            ],
        )

    # Check whether sufficient hardware specs were provided to compute extensive litres
    missing_specs = _identify_missing_hardware_specs(
        air_mass_flow_kg_s, volumetric_airflow_m3_h, cooling_capacity_kw, system_efficiency
    )

    # Derive dry-air mass flow rate ONLY if user supplied flow or cooling capacity
    derived_mass_flow_kg_s: Optional[float] = None
    flow_source: Optional[str] = None
    if air_mass_flow_kg_s is not None and air_mass_flow_kg_s > 0:
        # Convert moist air mass flow to dry air mass flow: m_da = m_moist / (1 + omega_in)
        derived_mass_flow_kg_s = float(air_mass_flow_kg_s) / (1.0 + omega_in)
        flow_source = "User-supplied air mass flow rate"
    elif volumetric_airflow_m3_h is not None and volumetric_airflow_m3_h > 0:
        m_moist_kg_s = (float(volumetric_airflow_m3_h) / 3600.0) * rho_air
        derived_mass_flow_kg_s = m_moist_kg_s / (1.0 + omega_in)
        flow_source = "Derived from user-supplied volumetric airflow & moist air density"
    elif cooling_capacity_kw is not None and cooling_capacity_kw > 0 and delta_h_total > 1e-6:
        derived_mass_flow_kg_s = float(cooling_capacity_kw) / delta_h_total
        flow_source = "Derived from cooling capacity / specific enthalpy drop"

    if derived_mass_flow_kg_s is None or system_efficiency is None:
        return ThermodynamicResult(
            status="INCOMPLETE_SPECS",
            status_label="Incomplete Hardware Specifications",
            water_output_litres=None,
            water_rate_l_per_h=None,
            condensation_possible=True,
            frost_risk=frost_risk,
            missing_parameters=missing_specs,
            warnings=warnings + [
                "Psychrometric moisture potential (g/kg) is computed, but extensive water output (L) "
                "cannot be calculated without hardware airflow/cooling capacity and collection efficiency."
            ],
            psychrometrics=psychrometrics,
            energy_balance={
                "sensible_cooling_kj_kg": round(sensible_dh, 2),
                "latent_cooling_kj_kg": round(latent_dh, 2),
                "total_cooling_kj_kg": round(delta_h_total, 2),
                "specific_energy_kwh_per_l": round((delta_h_total / max(delta_omega, 1e-9)) / 3600.0, 3)
                if delta_omega > 0
                else None,
            },
            assumptions=[
                "Intensive air properties computed from SI psychrometrics (Buck 1981 + ideal moist gas law).",
                "Hardware specs intentionally left unassumed to preserve scientific validity.",
            ],
        )

    eff = max(0.0, min(1.0, float(system_efficiency)))
    # Mass flow of condensed water (kg/s) -> L/h (1 kg water ~ 1 L)
    water_kg_s = derived_mass_flow_kg_s * delta_omega * eff
    water_rate_l_h = (water_kg_s * 3600.0) / WATER_DENSITY_KG_PER_L
    water_output_l = water_rate_l_h * max(float(operation_hours), 0.0)

    thermal_power_kw = derived_mass_flow_kg_s * delta_h_total
    specific_energy_kwh_l = (thermal_power_kw / water_rate_l_h) if water_rate_l_h > 1e-9 else None

    return ThermodynamicResult(
        status="COMPLETE",
        status_label="Thermodynamic Calculation Complete",
        water_output_litres=round(water_output_l, 4),
        water_rate_l_per_h=round(water_rate_l_h, 4),
        condensation_possible=True,
        frost_risk=frost_risk,
        missing_parameters=[],
        warnings=warnings,
        psychrometrics={
            **psychrometrics,
            "dry_air_mass_flow_kg_s": round(derived_mass_flow_kg_s, 4),
            "flow_source": flow_source,
            "system_efficiency": round(eff, 3),
            "operation_hours": round(float(operation_hours), 2),
        },
        energy_balance={
            "sensible_cooling_kj_kg": round(sensible_dh, 2),
            "latent_cooling_kj_kg": round(latent_dh, 2),
            "total_cooling_kj_kg": round(delta_h_total, 2),
            "thermal_cooling_load_kw": round(thermal_power_kw, 3),
            "specific_energy_kwh_per_l": round(specific_energy_kwh_l, 3)
            if specific_energy_kwh_l is not None
            else None,
        },
        assumptions=[
            flow_source or "",
            f"Outlet air assumed saturated at Tevp = {tevp_c:.1f} °C with collection efficiency = {eff:.2f}.",
            f"Evaluation duration: {operation_hours:.2f} hours.",
        ],
    )


def _identify_missing_hardware_specs(
    air_mass_flow_kg_s: Optional[float],
    volumetric_airflow_m3_h: Optional[float],
    cooling_capacity_kw: Optional[float],
    system_efficiency: Optional[float],
) -> List[str]:
    """List physical machine parameters missing for extensive litre-scale prediction."""
    missing: List[str] = []
    has_flow_or_cap = any(
        val is not None and val > 0
        for val in (air_mass_flow_kg_s, volumetric_airflow_m3_h, cooling_capacity_kw)
    )
    if not has_flow_or_cap:
        missing.append("Airflow rate (kg/s or m³/h) or Cooling Capacity (kW)")
    if system_efficiency is None or system_efficiency <= 0:
        missing.append("System condensation / collection efficiency (0 < η ≤ 1)")
    return missing
