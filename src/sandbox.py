"""Standalone thermodynamic sandbox extensions for the Hybrid SIL AWG Digital Twin.

Provides moist-air enthalpy, latent condensation heat transfer, frost-protection
guard (Tevp <= 0.5 C), stateful storage & post-treatment filtration mass balance,
24-hour synthetic climate profiles, Time-of-Use (ToU) + Solar PV tariff scheduling,
and the ``ThermodynamicSandbox`` orchestrator without modifying existing core modules.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import math
from typing import Any, Literal

from pydantic import BaseModel, Field

from src.optimizer import ThermalCouplingModel
from src.physics import (
    apply_condensation_gate,
    calc_dew_point,
    calc_humidity_ratio,
    calc_psychrometric_max_yield_l,
    calc_specific_energy_kwh_per_l,
    estimate_tec_energy_kwh,
    estimate_tec_power_kw,
)
from src.schemas import TelemetryPacket
from src.weather_client import OpenMeteoClient

FROST_GUARD_THRESHOLD_C: float = 0.5
LATENT_HEAT_VAPORIZATION_KJ_PER_KG: float = 2501.0
DEFAULT_TANK_CAPACITY_L: float = 20.0

ScenarioName = Literal["coastal_humid", "arid_desert", "tropical_monsoon", "live_open_meteo"]
SandboxFaultMode = Literal["normal", "heatsink_fouling", "tec_degradation", "filter_clogging"]
TariffBand = Literal["off_peak", "normal", "peak"]

VALID_SCENARIOS: tuple[ScenarioName, ...] = (
    "coastal_humid",
    "arid_desert",
    "tropical_monsoon",
    "live_open_meteo",
)
VALID_SANDBOX_FAULTS: tuple[SandboxFaultMode, ...] = (
    "normal",
    "heatsink_fouling",
    "tec_degradation",
    "filter_clogging",
)

_CFM_TO_M3_PER_S = 0.00047194745
_R_DRY_AIR_J_PER_KG_K = 287.058
_KELVIN_OFFSET = 273.15
_SEC_PER_HOUR = 3600.0


def _validate_finite(value: float, name: str) -> float:
    """Convert numeric input to float and reject NaN/Inf values."""
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return val


def _validate_non_negative(value: float, name: str) -> float:
    """Validate that a numeric input is finite and non-negative."""
    val = _validate_finite(value, name)
    if val < 0.0:
        raise ValueError(f"{name} must be non-negative, got {value!r}")
    return val


def calc_moist_air_enthalpy(temp_c: float, omega: float) -> float:
    """Compute specific enthalpy of moist air (kJ/kg_dry_air).

    Uses ``h = 1.006 * T + omega * (2501 + 1.86 * T)``.
    """
    t = _validate_finite(temp_c, "temp_c")
    w = _validate_non_negative(omega, "omega")
    return 1.006 * t + w * (LATENT_HEAT_VAPORIZATION_KJ_PER_KG + 1.86 * t)


def calc_water_mass_flow_kg_s(yield_l: float, dt_hours: float = 1.0) -> float:
    """Convert water condensate yield (L) over ``dt_hours`` to mass flow (kg/s)."""
    yld = _validate_non_negative(yield_l, "yield_l")
    dt = _validate_finite(dt_hours, "dt_hours")
    if dt <= 0.0:
        raise ValueError(f"dt_hours must be positive, got {dt_hours!r}")
    return yld / (dt * _SEC_PER_HOUR)


def calc_latent_condensation_heat_kw(
    water_mass_flow_kg_s: float,
    h_fg_kj_per_kg: float = LATENT_HEAT_VAPORIZATION_KJ_PER_KG,
) -> float:
    """Compute latent condensation heat transfer rate Q_latent = m_dot_w * h_fg (kW)."""
    m_dot = _validate_non_negative(water_mass_flow_kg_s, "water_mass_flow_kg_s")
    h_fg = _validate_finite(h_fg_kj_per_kg, "h_fg_kj_per_kg")
    if h_fg <= 0.0:
        raise ValueError(f"h_fg_kj_per_kg must be positive, got {h_fg_kj_per_kg!r}")
    return m_dot * h_fg


def apply_frost_guard(
    yield_l: float,
    tevp_c: float,
    threshold_c: float = FROST_GUARD_THRESHOLD_C,
) -> tuple[float, bool]:
    """Enforce automated Frost-Protection / Defrost Guard whenever Tevp <= threshold."""
    yld = _validate_non_negative(yield_l, "yield_l")
    t_evp = _validate_finite(tevp_c, "tevp_c")
    thresh = _validate_finite(threshold_c, "threshold_c")
    if t_evp <= thresh:
        return (0.0, True)
    return (yld, False)


def cfm_to_dry_air_mass_flow_kg_s(
    cfm: float,
    temp_c: float = 25.0,
    pressure_kpa: float = 101.325,
) -> float:
    """Convert volumetric fan airflow (CFM) to dry-air mass flow rate (kg/s)."""
    flow_cfm = _validate_non_negative(cfm, "cfm")
    t_c = _validate_finite(temp_c, "temp_c")
    p_kpa = _validate_finite(pressure_kpa, "pressure_kpa")
    t_k = t_c + _KELVIN_OFFSET
    if t_k <= 0.0:
        raise ValueError(f"temp_c must exceed absolute zero, got {temp_c!r}")
    if p_kpa <= 0.0:
        raise ValueError(f"pressure_kpa must be positive, got {pressure_kpa!r}")
    if flow_cfm == 0.0:
        return 0.0
    vol_flow_m3_s = flow_cfm * _CFM_TO_M3_PER_S
    density_kg_m3 = (p_kpa * 1000.0) / (_R_DRY_AIR_J_PER_KG_K * t_k)
    return vol_flow_m3_s * density_kg_m3


def _build_synthetic_24h_profile(
    *,
    month: int,
    day: int,
    t_mean: float,
    t_amp: float,
    rh_mean: float,
    rh_amp: float,
    pm2_5_base: float,
    pm2_5_amp: float,
    wind_base: float,
    solar_peak: float,
    pressure_kpa: float,
    nominal_cfm: float,
) -> list[dict[str, float | int]]:
    """Build a deterministic 24-hour diurnal synthetic climate profile."""
    rows: list[dict[str, float | int]] = []
    for hour in range(24):
        # Peak temperature around 14:00, minimum around 04:00
        phase = (hour - 14.0) * (2.0 * math.pi / 24.0)
        ambient_temp = round(t_mean + t_amp * math.cos(phase), 3)
        rh = round(min(98.0, max(8.0, rh_mean - rh_amp * math.cos(phase))), 3)
        dew_point = round(calc_dew_point(ambient_temp, rh), 3)

        if 6 <= hour <= 18:
            solar_factor = math.sin(((hour - 6.0) / 12.0) * math.pi)
            solar_rad = round(max(0.0, solar_peak * solar_factor), 2)
            solar_hours = round(float(hour - 5), 2)
        else:
            solar_rad = 0.0
            solar_hours = 0.0

        pm2_5 = round(max(2.0, pm2_5_base + pm2_5_amp * math.sin((hour / 24.0) * 2.0 * math.pi)), 2)
        wind = round(max(0.4, wind_base + 0.6 * math.cos(phase)), 2)

        rows.append(
            {
                "hour": hour,
                "Month": month,
                "Day": day,
                "Solar_Hours": solar_hours,
                "Solar_Radiation": solar_rad,
                "Ambient_Temp": ambient_temp,
                "Relative_Humidity": rh,
                "Wind_Speed": wind,
                "Absolute_Pressure": pressure_kpa,
                "Dew_Point_Temp": dew_point,
                "PM2_5": pm2_5,
                "nominal_cfm": nominal_cfm,
            }
        )
    return rows


_SYNTHETIC_PROFILE_CONFIGS: dict[str, dict[str, float | int]] = {
    "coastal_humid": {
        "month": 4,
        "day": 15,
        "t_mean": 30.0,
        "t_amp": 3.2,
        "rh_mean": 79.0,
        "rh_amp": 9.0,
        "pm2_5_base": 24.0,
        "pm2_5_amp": 6.0,
        "wind_base": 2.6,
        "solar_peak": 820.0,
        "pressure_kpa": 101.1,
        "nominal_cfm": 115.0,
    },
    "arid_desert": {
        "month": 5,
        "day": 10,
        "t_mean": 36.5,
        "t_amp": 7.5,
        "rh_mean": 24.0,
        "rh_amp": 8.0,
        "pm2_5_base": 145.0,
        "pm2_5_amp": 35.0,
        "wind_base": 3.8,
        "solar_peak": 980.0,
        "pressure_kpa": 100.6,
        "nominal_cfm": 120.0,
    },
    "tropical_monsoon": {
        "month": 7,
        "day": 15,
        "t_mean": 27.2,
        "t_amp": 2.0,
        "rh_mean": 88.0,
        "rh_amp": 5.5,
        "pm2_5_base": 11.0,
        "pm2_5_amp": 3.0,
        "wind_base": 3.4,
        "solar_peak": 480.0,
        "pressure_kpa": 100.8,
        "nominal_cfm": 115.0,
    },
}


def get_synthetic_profile(name: str) -> list[dict[str, float | int]]:
    """Return a pre-loaded 24-hour synthetic environmental profile."""
    if not isinstance(name, str):
        raise ValueError(f"Profile name must be a string, got {name!r}")
    key = name.strip().lower()
    if key not in _SYNTHETIC_PROFILE_CONFIGS:
        raise ValueError(
            f"Unknown synthetic profile {name!r}; expected one of {sorted(_SYNTHETIC_PROFILE_CONFIGS)}"
        )
    cfg = _SYNTHETIC_PROFILE_CONFIGS[key]
    return _build_synthetic_24h_profile(
        month=int(cfg["month"]),
        day=int(cfg["day"]),
        t_mean=float(cfg["t_mean"]),
        t_amp=float(cfg["t_amp"]),
        rh_mean=float(cfg["rh_mean"]),
        rh_amp=float(cfg["rh_amp"]),
        pm2_5_base=float(cfg["pm2_5_base"]),
        pm2_5_amp=float(cfg["pm2_5_amp"]),
        wind_base=float(cfg["wind_base"]),
        solar_peak=float(cfg["solar_peak"]),
        pressure_kpa=float(cfg["pressure_kpa"]),
        nominal_cfm=float(cfg["nominal_cfm"]),
    )


@dataclass(frozen=True, slots=True)
class StorageAndFiltrationState:
    """Snapshot of post-treatment water quality, filtration, and storage mass balance."""

    tank_level_l: float
    tank_capacity_l: float
    inflow_l: float
    evaporation_loss_l: float
    actual_withdrawal_l: float
    overflow_l: float
    tds_ppm: float
    uv_intensity_mw_cm2: float
    uv_sterilization_ok: bool
    filter_health_pct: float
    effective_cfm: float


class StorageAndFiltrationModel:
    """Stateful post-treatment water quality, intake filtration, and 20 L tank model."""

    __slots__ = (
        "capacity_l",
        "initial_level_l",
        "evaporation_rate_l_per_h",
        "uv_nominal_mw_cm2",
        "uv_min_mw_cm2",
        "filter_wear_coeff",
        "_tank_level_l",
        "_filter_health_pct",
        "_clogging_factor",
    )

    def __init__(
        self,
        capacity_l: float = DEFAULT_TANK_CAPACITY_L,
        initial_level_l: float = 2.0,
        evaporation_rate_l_per_h: float = 0.012,
        uv_nominal_mw_cm2: float = 42.0,
        uv_min_mw_cm2: float = 30.0,
        filter_wear_coeff: float = 0.00025,
    ) -> None:
        cap = _validate_finite(capacity_l, "capacity_l")
        if cap <= 0.0:
            raise ValueError(f"capacity_l must be positive, got {capacity_l!r}")
        init = _validate_non_negative(initial_level_l, "initial_level_l")
        if init > cap:
            raise ValueError(f"initial_level_l ({init}) cannot exceed capacity_l ({cap})")
        self.capacity_l = cap
        self.initial_level_l = init
        self.evaporation_rate_l_per_h = _validate_non_negative(
            evaporation_rate_l_per_h, "evaporation_rate_l_per_h"
        )
        self.uv_nominal_mw_cm2 = _validate_non_negative(uv_nominal_mw_cm2, "uv_nominal_mw_cm2")
        self.uv_min_mw_cm2 = _validate_non_negative(uv_min_mw_cm2, "uv_min_mw_cm2")
        self.filter_wear_coeff = _validate_non_negative(filter_wear_coeff, "filter_wear_coeff")

        self._tank_level_l = init
        self._filter_health_pct = 100.0
        self._clogging_factor = 1.0

    @property
    def tank_level_l(self) -> float:
        """Current storage tank volume (L)."""
        return self._tank_level_l

    @property
    def filter_health_pct(self) -> float:
        """Current intake air filter health (%)."""
        return self._filter_health_pct

    def replace_filter(self) -> None:
        """Restore intake filter health to 100% and clear clogging restriction."""
        self._filter_health_pct = 100.0
        self._clogging_factor = 1.0

    def drain_tank(self) -> None:
        """Empty the storage tank to 0.0 L."""
        self._tank_level_l = 0.0

    def reset(self) -> None:
        """Reset tank level, filter health, and clogging state to initial values."""
        self._tank_level_l = self.initial_level_l
        self._filter_health_pct = 100.0
        self._clogging_factor = 1.0

    def peek_effective_cfm(self, nominal_cfm: float, fault_mode: str = "normal") -> float:
        """Preview effective CFM after current filter health and clogging restriction."""
        nom = _validate_non_negative(nominal_cfm, "nominal_cfm")
        health_factor = 0.45 + 0.55 * (self._filter_health_pct / 100.0)
        clog_factor = self._clogging_factor if fault_mode == "filter_clogging" else min(1.0, self._clogging_factor)
        return nom * health_factor * clog_factor

    def step(
        self,
        inflow_l: float,
        withdrawal_l: float = 0.0,
        pm2_5_ug_m3: float = 25.0,
        nominal_cfm: float = 110.0,
        dt_hours: float = 1.0,
        fault_mode: str = "normal",
        ambient_temp_c: float = 28.0,
    ) -> StorageAndFiltrationState:
        """Advance storage mass balance, water quality, and filter degradation by dt_hours."""
        inflow = _validate_non_negative(inflow_l, "inflow_l")
        withdrawal = _validate_non_negative(withdrawal_l, "withdrawal_l")
        pm2_5 = _validate_non_negative(pm2_5_ug_m3, "pm2_5_ug_m3")
        nom_cfm = _validate_non_negative(nominal_cfm, "nominal_cfm")
        dt = _validate_finite(dt_hours, "dt_hours")
        t_amb = _validate_finite(ambient_temp_c, "ambient_temp_c")
        if dt <= 0.0:
            raise ValueError(f"dt_hours must be positive, got {dt_hours!r}")

        if fault_mode == "filter_clogging":
            self._clogging_factor = max(0.25, self._clogging_factor * (0.90 ** dt))
        elif self._clogging_factor < 1.0:
            # Non-clogging recovery if filter wasn't replaced yet stays bounded by health
            self._clogging_factor = min(1.0, self._clogging_factor)

        effective_cfm = self.peek_effective_cfm(nom_cfm, fault_mode=fault_mode)

        # Filter health degrades proportional to intake PM2.5 * effective CFM * dt_hours
        clog_wear_mult = 2.5 if fault_mode == "filter_clogging" else 1.0
        wear_pct = self.filter_wear_coeff * pm2_5 * (effective_cfm / 100.0) * dt * clog_wear_mult
        self._filter_health_pct = max(0.0, self._filter_health_pct - wear_pct)

        # Recompute effective_cfm after wear update for reporting consistency
        effective_cfm = self.peek_effective_cfm(nom_cfm, fault_mode=fault_mode)

        # Storage tank mass balance: end = start + inflow - evap - withdrawal - overflow
        temp_evap_scale = max(0.5, 1.0 + 0.02 * (t_amb - 25.0))
        available = self._tank_level_l + inflow
        desired_evap = self.evaporation_rate_l_per_h * temp_evap_scale * dt if available > 0.0 else 0.0
        evaporation_loss = min(available, desired_evap)
        after_evap = available - evaporation_loss

        actual_withdrawal = min(after_evap, withdrawal)
        pre_cap = after_evap - actual_withdrawal
        overflow = max(0.0, pre_cap - self.capacity_l)
        self._tank_level_l = pre_cap - overflow

        # Post-mineralization cartridge targets 45-85 ppm TDS
        tds_ppm = min(85.0, max(45.0, 56.0 + 22.0 * (1.0 - self._filter_health_pct / 100.0)))
        uv_intensity = self.uv_nominal_mw_cm2 * (0.62 + 0.38 * (self._filter_health_pct / 100.0))
        uv_ok = uv_intensity >= self.uv_min_mw_cm2

        return StorageAndFiltrationState(
            tank_level_l=self._tank_level_l,
            tank_capacity_l=self.capacity_l,
            inflow_l=inflow,
            evaporation_loss_l=evaporation_loss,
            actual_withdrawal_l=actual_withdrawal,
            overflow_l=overflow,
            tds_ppm=tds_ppm,
            uv_intensity_mw_cm2=uv_intensity,
            uv_sterilization_ok=uv_ok,
            filter_health_pct=self._filter_health_pct,
            effective_cfm=effective_cfm,
        )


@dataclass(frozen=True, slots=True)
class TariffBreakdown:
    """Time-of-Use tariff and Solar PV net grid cost breakdown for a single tick."""

    hour: int
    tariff_band: TariffBand
    tariff_rate_inr_per_kwh: float
    gross_energy_kwh: float
    solar_pv_offset_kwh: float
    net_grid_energy_kwh: float
    net_grid_cost_inr: float
    net_cost_per_litre_inr: float | None


class GridTariffScheduler:
    """Simulated Time-of-Use (ToU) electricity tariff and Solar PV offset scheduler."""

    __slots__ = (
        "off_peak_rate_inr",
        "normal_rate_inr",
        "peak_rate_inr",
        "pv_area_m2",
        "pv_efficiency",
        "pv_derate",
    )

    def __init__(
        self,
        off_peak_rate_inr: float = 5.20,
        normal_rate_inr: float = 7.20,
        peak_rate_inr: float = 10.50,
        pv_area_m2: float = 2.0,
        pv_efficiency: float = 0.20,
        pv_derate: float = 0.85,
    ) -> None:
        self.off_peak_rate_inr = _validate_non_negative(off_peak_rate_inr, "off_peak_rate_inr")
        self.normal_rate_inr = _validate_non_negative(normal_rate_inr, "normal_rate_inr")
        self.peak_rate_inr = _validate_non_negative(peak_rate_inr, "peak_rate_inr")
        self.pv_area_m2 = _validate_non_negative(pv_area_m2, "pv_area_m2")
        self.pv_efficiency = _validate_non_negative(pv_efficiency, "pv_efficiency")
        self.pv_derate = _validate_non_negative(pv_derate, "pv_derate")

    def get_tariff_for_hour(self, hour: int) -> tuple[TariffBand, float]:
        """Return ToU band and unit rate (INR/kWh) for hour-of-day (0..23)."""
        h = int(hour) % 24
        if h >= 22 or h <= 5:
            return ("off_peak", self.off_peak_rate_inr)
        if 18 <= h <= 21:
            return ("peak", self.peak_rate_inr)
        return ("normal", self.normal_rate_inr)

    def calculate_tick_cost(
        self,
        hour: int,
        gross_energy_kwh: float,
        solar_radiation_w_m2: float,
        yield_l: float,
        dt_hours: float = 1.0,
    ) -> TariffBreakdown:
        """Compute Solar PV offset, net grid kWh, and Net Grid Cost per Litre (INR/L)."""
        gross = _validate_non_negative(gross_energy_kwh, "gross_energy_kwh")
        solar_rad = _validate_non_negative(solar_radiation_w_m2, "solar_radiation_w_m2")
        yld = _validate_non_negative(yield_l, "yield_l")
        dt = _validate_finite(dt_hours, "dt_hours")
        if dt <= 0.0:
            raise ValueError(f"dt_hours must be positive, got {dt_hours!r}")

        band, rate = self.get_tariff_for_hour(hour)
        pv_kw = (solar_rad / 1000.0) * self.pv_area_m2 * self.pv_efficiency * self.pv_derate
        pv_kwh = pv_kw * dt
        solar_offset = min(gross, pv_kwh)
        net_grid_kwh = max(0.0, gross - solar_offset)
        net_cost_inr = net_grid_kwh * rate
        cost_per_l = None if yld <= 0.0 else net_cost_inr / yld

        return TariffBreakdown(
            hour=int(hour) % 24,
            tariff_band=band,
            tariff_rate_inr_per_kwh=rate,
            gross_energy_kwh=gross,
            solar_pv_offset_kwh=solar_offset,
            net_grid_energy_kwh=net_grid_kwh,
            net_grid_cost_inr=net_cost_inr,
            net_cost_per_litre_inr=cost_per_l,
        )


class SandboxOverrides(BaseModel):
    """Real-time manual override hooks for the standalone thermodynamic sandbox."""

    Tamb: float | None = Field(default=None, ge=-10.0, le=60.0)
    RH: float | None = Field(default=None, ge=1.0, le=100.0)
    PM2_5: float | None = Field(default=None, ge=0.0, le=1000.0)
    CFM: float | None = Field(default=None, ge=0.0, le=500.0)
    Tevp: float | None = Field(default=None, ge=-10.0, le=45.0)
    Tcold: float | None = Field(default=None, ge=-15.0, le=45.0)
    fault_mode: SandboxFaultMode | None = None
    scenario: ScenarioName | None = None


class SandboxTickPayload(BaseModel):
    """Complete deterministic state emitted by ``ThermodynamicSandbox.step()``."""

    timestamp: datetime
    tick: int = Field(..., ge=1)
    hour: int = Field(..., ge=0, le=23)
    scenario: ScenarioName
    fault_mode: SandboxFaultMode
    Month: int = Field(..., ge=1, le=12)
    Day: int = Field(..., ge=1, le=31)
    Solar_Hours: float
    Solar_Radiation: float
    Ambient_Temp: float
    Relative_Humidity: float
    Dew_Point_Temp: float
    Absolute_Pressure: float
    Wind_Speed: float
    PM2_5: float
    Tevp: float
    Tcold: float
    Thot: float
    Th_TEC: float
    nominal_cfm: float
    effective_cfm: float
    airflow_kg_s: float
    omega_amb_g_kg: float
    omega_evp_g_kg: float
    delta_omega_g_kg: float
    enthalpy_amb_kj_kg: float
    enthalpy_evp_kj_kg: float
    q_latent_kw: float
    condensation_active: bool
    defrost_active: bool
    psychrometric_max_l: float
    yield_l: float
    projected_24h_yield_l: float
    estimated_power_kw: float
    gross_energy_kwh: float
    solar_pv_offset_kwh: float
    net_grid_energy_kwh: float
    specific_energy_kwh_per_l: float
    tariff_band: TariffBand
    tariff_rate_inr_per_kwh: float
    net_grid_cost_inr: float
    net_cost_per_litre_inr: float | None
    tank_level_l: float
    tank_capacity_l: float
    evaporation_loss_l: float
    overflow_l: float
    tds_ppm: float
    uv_intensity_mw_cm2: float
    uv_sterilization_ok: bool
    filter_health_pct: float


class ThermodynamicSandbox:
    """Standalone thermodynamic sandbox orchestrator (SIL extension, zero core edits)."""

    __slots__ = (
        "_scenario",
        "_fault_mode",
        "_records",
        "_tick",
        "_fouling_offset_c",
        "_degraded_tevp",
        "_overrides",
        "coupling_model",
        "storage_model",
        "tariff_scheduler",
        "weather_client",
        "_last_payload",
    )

    def __init__(
        self,
        scenario: ScenarioName = "coastal_humid",
        fault_mode: SandboxFaultMode = "normal",
        coupling_model: ThermalCouplingModel | None = None,
        storage_model: StorageAndFiltrationModel | None = None,
        tariff_scheduler: GridTariffScheduler | None = None,
        weather_client: OpenMeteoClient | None = None,
    ) -> None:
        if scenario not in VALID_SCENARIOS:
            raise ValueError(f"scenario must be one of {VALID_SCENARIOS}, got {scenario!r}")
        if fault_mode not in VALID_SANDBOX_FAULTS:
            raise ValueError(
                f"fault_mode must be one of {VALID_SANDBOX_FAULTS}, got {fault_mode!r}"
            )
        self._scenario: ScenarioName = scenario
        self._fault_mode: SandboxFaultMode = fault_mode
        self.coupling_model = coupling_model if coupling_model is not None else ThermalCouplingModel()
        self.storage_model = storage_model if storage_model is not None else StorageAndFiltrationModel()
        self.tariff_scheduler = (
            tariff_scheduler if tariff_scheduler is not None else GridTariffScheduler()
        )
        self.weather_client = weather_client if weather_client is not None else OpenMeteoClient()

        self._records = self._load_scenario_records(scenario)
        self._tick = 0
        self._fouling_offset_c = 0.0
        self._degraded_tevp: float | None = None
        self._overrides = SandboxOverrides()
        self._last_payload: SandboxTickPayload | None = None

    @property
    def scenario(self) -> ScenarioName:
        """Return active climate scenario name."""
        return self._scenario

    @property
    def fault_mode(self) -> SandboxFaultMode:
        """Return active fault mode."""
        return self._fault_mode

    @property
    def tick(self) -> int:
        """Return number of simulated steps executed."""
        return self._tick

    @property
    def fouling_offset(self) -> float:
        """Return cumulative heatsink fouling temperature offset (C)."""
        return self._fouling_offset_c

    @property
    def last_payload(self) -> SandboxTickPayload | None:
        """Return the most recently emitted ``SandboxTickPayload`` if any."""
        return self._last_payload

    def _load_scenario_records(self, scenario: ScenarioName) -> list[dict[str, Any]]:
        if scenario == "live_open_meteo":
            raw = self.weather_client.fetch_hourly_forecast(forecast_days=1)
            records: list[dict[str, Any]] = []
            for idx, row in enumerate(raw):
                ts = row["timestamp"]
                records.append(
                    {
                        "hour": ts.hour if hasattr(ts, "hour") else idx % 24,
                        "Month": int(row["Month"]),
                        "Day": int(row["Day"]),
                        "Solar_Hours": float(row["Solar_Hours"]),
                        "Solar_Radiation": float(row["Solar_Radiation"]),
                        "Ambient_Temp": float(row["Ambient_Temp"]),
                        "Relative_Humidity": float(row["Relative_Humidity"]),
                        "Wind_Speed": float(row["Wind_Speed"]),
                        "Absolute_Pressure": float(row["Absolute_Pressure"]),
                        "Dew_Point_Temp": float(row["Dew_Point_Temp"]),
                        "PM2_5": 22.0,
                        "nominal_cfm": 115.0,
                    }
                )
            return records
        return get_synthetic_profile(scenario)

    def set_scenario(self, scenario: ScenarioName, reset_cursor: bool = False) -> None:
        """Switch climate scenario profile at runtime."""
        if scenario not in VALID_SCENARIOS:
            raise ValueError(f"scenario must be one of {VALID_SCENARIOS}, got {scenario!r}")
        self._scenario = scenario
        self._records = self._load_scenario_records(scenario)
        if reset_cursor:
            self._tick = 0

    def set_fault_mode(self, fault_mode: SandboxFaultMode) -> None:
        """Switch fault injection mode at runtime."""
        if fault_mode not in VALID_SANDBOX_FAULTS:
            raise ValueError(
                f"fault_mode must be one of {VALID_SANDBOX_FAULTS}, got {fault_mode!r}"
            )
        self._fault_mode = fault_mode
        if fault_mode != "tec_degradation":
            self._degraded_tevp = None

    def apply_overrides(self, overrides: SandboxOverrides) -> None:
        """Merge non-None manual overrides into the active sandbox configuration."""
        if overrides.scenario is not None and overrides.scenario != self._scenario:
            self.set_scenario(overrides.scenario)
        if overrides.fault_mode is not None:
            self.set_fault_mode(overrides.fault_mode)

        merged = self._overrides.model_dump()
        incoming = overrides.model_dump(exclude_none=True)
        for key, val in incoming.items():
            if key not in ("fault_mode", "scenario"):
                merged[key] = val
        self._overrides = SandboxOverrides(**merged)

    def clear_overrides(self) -> None:
        """Clear all manual environmental and setpoint overrides."""
        self._overrides = SandboxOverrides()

    def clean_heatsink(self) -> None:
        """Clear heatsink fouling offset and restore normal mode if fouled."""
        self._fouling_offset_c = 0.0
        if self._fault_mode == "heatsink_fouling":
            self._fault_mode = "normal"

    def replace_filter(self) -> None:
        """Restore intake filter health to 100% and clear filter clogging fault."""
        self.storage_model.replace_filter()
        if self._fault_mode == "filter_clogging":
            self._fault_mode = "normal"

    def drain_tank(self) -> None:
        """Empty the storage tank."""
        self.storage_model.drain_tank()

    def reset(self) -> None:
        """Reset tick counter, faults, storage/filter model, and overrides."""
        self._tick = 0
        self._fouling_offset_c = 0.0
        self._degraded_tevp = None
        self._fault_mode = "normal"
        self._overrides = SandboxOverrides()
        self.storage_model.reset()
        self._last_payload = None

    def get_current_baseline_conditions(self) -> dict[str, float]:
        """Return un-overridden baseline environmental conditions for the current cursor."""
        rec = self._records[self._tick % len(self._records)]
        ambient_temp = float(rec["Ambient_Temp"])
        rh = float(rec["Relative_Humidity"])
        dew_point = float(rec["Dew_Point_Temp"])
        default_tevp = max(4.0, round(dew_point - 8.0, 2))
        return {
            "Tamb": ambient_temp,
            "RH": rh,
            "PM2_5": float(rec.get("PM2_5", 25.0)),
            "CFM": float(rec.get("nominal_cfm", 115.0)),
            "Tevp": default_tevp,
            "Dew_Point_Temp": dew_point,
        }

    def preview(self, dt_hours: float = 1.0) -> SandboxTickPayload:
        """Compute instantaneous sandbox state for current overrides without advancing tick or storage."""
        return self._evaluate_tick(advance=False, dt_hours=dt_hours, withdrawal_l=0.0)

    def step(self, dt_hours: float = 1.0, withdrawal_l: float = 0.0) -> SandboxTickPayload:
        """Advance the thermodynamic sandbox by one deterministic step."""
        return self._evaluate_tick(advance=True, dt_hours=dt_hours, withdrawal_l=withdrawal_l)

    def _evaluate_tick(
        self,
        *,
        advance: bool,
        dt_hours: float = 1.0,
        withdrawal_l: float = 0.0,
    ) -> SandboxTickPayload:
        """Evaluate one sandbox step, optionally mutating state when ``advance=True``."""
        dt = _validate_finite(dt_hours, "dt_hours")
        if dt <= 0.0:
            raise ValueError(f"dt_hours must be positive, got {dt_hours!r}")
        withdrawal = _validate_non_negative(withdrawal_l, "withdrawal_l")

        rec = self._records[self._tick % len(self._records)]
        hour = int(rec.get("hour", self._tick % 24)) % 24
        base_ts = datetime(2026, int(rec["Month"]), int(rec["Day"]), hour, 0, 0, tzinfo=timezone.utc)
        ts = base_ts + timedelta(hours=self._tick)

        ambient_temp = (
            self._overrides.Tamb
            if self._overrides.Tamb is not None
            else float(rec["Ambient_Temp"])
        )
        rh = (
            self._overrides.RH
            if self._overrides.RH is not None
            else float(rec["Relative_Humidity"])
        )
        pm2_5 = (
            self._overrides.PM2_5
            if self._overrides.PM2_5 is not None
            else float(rec.get("PM2_5", 25.0))
        )
        nominal_cfm = (
            self._overrides.CFM
            if self._overrides.CFM is not None
            else float(rec.get("nominal_cfm", 115.0))
        )

        pressure_kpa = float(rec["Absolute_Pressure"])
        wind_speed = float(rec["Wind_Speed"])
        solar_rad = float(rec["Solar_Radiation"])
        solar_hours = float(rec["Solar_Hours"])
        dew_point = calc_dew_point(ambient_temp, max(rh, 1e-3))

        if self._overrides.Tevp is not None:
            tevp_target = self._overrides.Tevp
        else:
            tevp_target = max(4.0, dew_point - 8.0)

        if self._fault_mode == "tec_degradation":
            if self._degraded_tevp is None:
                degraded_tevp = (
                    min(tevp_target, dew_point - 0.5)
                    if tevp_target < dew_point
                    else tevp_target
                )
            else:
                gap = max(0.0, dew_point - self._degraded_tevp)
                degraded_tevp = min(dew_point, self._degraded_tevp + max(0.35, 0.15 * gap))
            if advance:
                self._degraded_tevp = degraded_tevp
            tevp = degraded_tevp
        else:
            tevp = tevp_target

        if self._overrides.Tcold is not None:
            tcold = min(self._overrides.Tcold, tevp)
        else:
            tcold = tevp - 2.5

        fouling_offset = self._fouling_offset_c
        if advance and self._fault_mode == "heatsink_fouling":
            fouling_offset += 0.45 * dt
            self._fouling_offset_c = fouling_offset

        thot = self.coupling_model.estimate_thot(tcold=tcold, ambient_temp=ambient_temp) + fouling_offset
        th_tec = self.coupling_model.estimate_th_tec(
            thot=thot,
            wind_speed=wind_speed,
            fouling_offset=fouling_offset,
            ambient_temp=ambient_temp,
        )

        # Peek pre-step effective CFM for aerodynamic mass flow, then advance storage/filtration
        effective_cfm_preview = self.storage_model.peek_effective_cfm(
            nominal_cfm=nominal_cfm,
            fault_mode=self._fault_mode,
        )
        if self._fault_mode == "filter_clogging":
            effective_cfm_preview *= 0.90 ** dt

        airflow_kg_s = cfm_to_dry_air_mass_flow_kg_s(
            cfm=effective_cfm_preview,
            temp_c=ambient_temp,
            pressure_kpa=pressure_kpa,
        )

        psychro_max_l = calc_psychrometric_max_yield_l(
            ambient_temp_c=ambient_temp,
            rh_pct=rh,
            tevp_c=tevp,
            pressure_kpa=pressure_kpa,
            airflow_kg_s=airflow_kg_s,
            dt_hours=dt,
        )
        coil_efficiency = min(
            0.55,
            max(
                0.15,
                0.24
                + 0.014 * max(0.0, dew_point - tevp)
                + 0.012 * wind_speed
                - 0.0025 * max(0.0, th_tec - 52.0),
            ),
        )
        raw_yield_l = psychro_max_l * coil_efficiency
        gated_yield_l, condensation_active = apply_condensation_gate(raw_yield_l, tevp, dew_point)
        final_yield_l, defrost_active = apply_frost_guard(gated_yield_l, tevp)
        if defrost_active:
            condensation_active = False

        omega_amb = calc_humidity_ratio(ambient_temp, rh, pressure_kpa)
        omega_evp = calc_humidity_ratio(tevp, 100.0, pressure_kpa)
        delta_omega_g_kg = max(0.0, (omega_amb - omega_evp) * 1000.0) if condensation_active else 0.0

        enthalpy_amb = calc_moist_air_enthalpy(ambient_temp, omega_amb)
        enthalpy_evp = calc_moist_air_enthalpy(tevp, omega_evp)
        m_dot_w = calc_water_mass_flow_kg_s(final_yield_l, dt_hours=dt)
        q_latent_kw = calc_latent_condensation_heat_kw(m_dot_w)

        if defrost_active:
            power_kw = 0.08
            gross_energy_kwh = power_kw * dt
        else:
            power_kw = estimate_tec_power_kw(
                thot=thot,
                tcold=tcold,
                th_tec=th_tec,
                ambient_temp=ambient_temp,
            )
            gross_energy_kwh = estimate_tec_energy_kwh(
                thot=thot,
                tcold=tcold,
                th_tec=th_tec,
                ambient_temp=ambient_temp,
                dt_hours=dt,
            )

        sec_kwh_per_l = calc_specific_energy_kwh_per_l(gross_energy_kwh, final_yield_l)

        if advance:
            storage_state = self.storage_model.step(
                inflow_l=final_yield_l,
                withdrawal_l=withdrawal,
                pm2_5_ug_m3=pm2_5,
                nominal_cfm=nominal_cfm,
                dt_hours=dt,
                fault_mode=self._fault_mode,
                ambient_temp_c=ambient_temp,
            )
            self._tick += 1
            tick_num = self._tick
        else:
            filter_pct = self.storage_model.filter_health_pct
            tds_ppm = min(85.0, max(45.0, 56.0 + 22.0 * (1.0 - filter_pct / 100.0)))
            uv_intensity = self.storage_model.uv_nominal_mw_cm2 * (0.62 + 0.38 * (filter_pct / 100.0))
            storage_state = StorageAndFiltrationState(
                tank_level_l=self.storage_model.tank_level_l,
                tank_capacity_l=self.storage_model.capacity_l,
                inflow_l=final_yield_l,
                evaporation_loss_l=0.0,
                actual_withdrawal_l=0.0,
                overflow_l=0.0,
                tds_ppm=tds_ppm,
                uv_intensity_mw_cm2=uv_intensity,
                uv_sterilization_ok=uv_intensity >= self.storage_model.uv_min_mw_cm2,
                filter_health_pct=filter_pct,
                effective_cfm=effective_cfm_preview,
            )
            tick_num = max(1, self._tick)

        tariff = self.tariff_scheduler.calculate_tick_cost(
            hour=hour,
            gross_energy_kwh=gross_energy_kwh,
            solar_radiation_w_m2=solar_rad,
            yield_l=final_yield_l,
            dt_hours=dt,
        )

        payload = SandboxTickPayload(
            timestamp=ts,
            tick=tick_num,
            hour=hour,
            scenario=self._scenario,
            fault_mode=self._fault_mode,
            Month=int(rec["Month"]),
            Day=int(rec["Day"]),
            Solar_Hours=solar_hours,
            Solar_Radiation=solar_rad,
            Ambient_Temp=ambient_temp,
            Relative_Humidity=rh,
            Dew_Point_Temp=dew_point,
            Absolute_Pressure=pressure_kpa,
            Wind_Speed=wind_speed,
            PM2_5=pm2_5,
            Tevp=tevp,
            Tcold=tcold,
            Thot=thot,
            Th_TEC=th_tec,
            nominal_cfm=nominal_cfm,
            effective_cfm=storage_state.effective_cfm,
            airflow_kg_s=airflow_kg_s,
            omega_amb_g_kg=omega_amb * 1000.0,
            omega_evp_g_kg=omega_evp * 1000.0,
            delta_omega_g_kg=delta_omega_g_kg,
            enthalpy_amb_kj_kg=enthalpy_amb,
            enthalpy_evp_kj_kg=enthalpy_evp,
            q_latent_kw=q_latent_kw,
            condensation_active=condensation_active,
            defrost_active=defrost_active,
            psychrometric_max_l=psychro_max_l,
            yield_l=final_yield_l,
            projected_24h_yield_l=(final_yield_l / dt) * 24.0,
            estimated_power_kw=power_kw,
            gross_energy_kwh=gross_energy_kwh,
            solar_pv_offset_kwh=tariff.solar_pv_offset_kwh,
            net_grid_energy_kwh=tariff.net_grid_energy_kwh,
            specific_energy_kwh_per_l=sec_kwh_per_l,
            tariff_band=tariff.tariff_band,
            tariff_rate_inr_per_kwh=tariff.tariff_rate_inr_per_kwh,
            net_grid_cost_inr=tariff.net_grid_cost_inr,
            net_cost_per_litre_inr=tariff.net_cost_per_litre_inr,
            tank_level_l=storage_state.tank_level_l,
            tank_capacity_l=storage_state.tank_capacity_l,
            evaporation_loss_l=storage_state.evaporation_loss_l,
            overflow_l=storage_state.overflow_l,
            tds_ppm=storage_state.tds_ppm,
            uv_intensity_mw_cm2=storage_state.uv_intensity_mw_cm2,
            uv_sterilization_ok=storage_state.uv_sterilization_ok,
            filter_health_pct=storage_state.filter_health_pct,
        )
        if advance:
            self._last_payload = payload
        return payload

    @staticmethod
    def to_telemetry_packet(payload: SandboxTickPayload) -> TelemetryPacket:
        """Convert a ``SandboxTickPayload`` into a canonical 13-feature ``TelemetryPacket``."""
        core_fault: Literal["normal", "heatsink_fouling", "tec_degradation"] = (
            payload.fault_mode
            if payload.fault_mode in ("normal", "heatsink_fouling", "tec_degradation")
            else "normal"
        )
        return TelemetryPacket(
            timestamp=payload.timestamp,
            Month=payload.Month,
            Day=payload.Day,
            Solar_Hours=payload.Solar_Hours,
            Solar_Radiation=payload.Solar_Radiation,
            Tevp=payload.Tevp,
            Thot=payload.Thot,
            Tcold=payload.Tcold,
            Th_TEC=payload.Th_TEC,
            Ambient_Temp=payload.Ambient_Temp,
            Relative_Humidity=payload.Relative_Humidity,
            Wind_Speed=payload.Wind_Speed,
            Absolute_Pressure=payload.Absolute_Pressure,
            Dew_Point_Temp=payload.Dew_Point_Temp,
            actual_yield_l=payload.yield_l,
            fault_mode=core_fault,
        )
