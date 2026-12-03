"""Software-in-the-Loop (SIL) Virtual AWG Plant Emulator (not physical IIoT hardware).

Provides ``VirtualAWGPlant`` for deterministic replay of Parquet telemetry streams
and Open-Meteo hourly weather records with reproducible Gaussian sensor noise,
coupled Peltier thermal dynamics, closed-loop setpoint actuation, and injectable
fault modes (``normal``, ``heatsink_fouling``, ``tec_degradation``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np

from src.optimizer import ThermalCouplingModel
from src.physics import apply_condensation_gate, calc_psychrometric_max_yield_l
from src.schemas import ControlSetpoint, TelemetryPacket

FaultMode = Literal["normal", "heatsink_fouling", "tec_degradation"]
_VALID_FAULT_MODES: frozenset[str] = frozenset({"normal", "heatsink_fouling", "tec_degradation"})
_DEFAULT_STREAM_PATH = Path("data/processed/test_stream.parquet")


def _compute_physics_yield_l(
    ambient_temp_c: float,
    rh_pct: float,
    tevp_c: float,
    dew_point_c: float,
    pressure_kpa: float,
    wind_speed_m_s: float,
    solar_radiation: float,
    th_tec_c: float,
    dt_hours: float,
) -> float:
    """Compute physics-consistent water yield (L) bounded by the condensation gate."""
    psychro_max = calc_psychrometric_max_yield_l(
        ambient_temp_c=ambient_temp_c,
        rh_pct=rh_pct,
        tevp_c=tevp_c,
        pressure_kpa=pressure_kpa,
        airflow_kg_s=0.05,
        dt_hours=dt_hours,
    )
    coil_efficiency = min(
        0.55,
        max(
            0.12,
            0.22
            + 0.014 * max(0.0, dew_point_c - tevp_c)
            + 0.015 * wind_speed_m_s
            + 0.00012 * solar_radiation
            - 0.0025 * max(0.0, th_tec_c - 52.0),
        ),
    )
    raw_yield = psychro_max * coil_efficiency
    gated_yield, _ = apply_condensation_gate(raw_yield, tevp_c, dew_point_c)
    return max(0.0, gated_yield)


def _normalize_timestamp(value: Any) -> datetime:
    """Coerce pandas/ISO/datetime timestamp values to timezone-aware UTC datetime."""
    if hasattr(value, "to_pydatetime"):
        ts = value.to_pydatetime()
    elif isinstance(value, datetime):
        ts = value
    elif isinstance(value, str):
        ts = datetime.fromisoformat(value.replace("Z", "+00:00"))
    else:
        raise TypeError(f"Unsupported timestamp value: {value!r}")
    if ts.tzinfo is None:
        return ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(timezone.utc)


def _load_parquet_records(stream_path: Path) -> list[dict[str, Any]]:
    """Load sequential telemetry replay rows from Parquet into plain dicts."""
    if not stream_path.exists():
        raise FileNotFoundError(f"Stream parquet file not found: {stream_path}")
    import pandas as pd

    df = pd.read_parquet(stream_path)
    if df.empty:
        raise ValueError(f"Stream parquet file is empty: {stream_path}")
    return df.to_dict(orient="records")


class VirtualAWGPlant:
    """Software-in-the-Loop (SIL) Virtual AWG Plant Emulator (not physical IIoT hardware)."""

    __slots__ = (
        "_records",
        "_fault_mode",
        "_seed",
        "_rng",
        "temp_noise_std",
        "rh_noise_std",
        "fouling_rate_c_per_tick",
        "coupling_model",
        "dt_hours",
        "_tick",
        "_fouling_offset_c",
        "_degraded_tevp",
        "_degraded_tcold",
        "_has_active_setpoint",
        "_active_tevp",
        "_active_tcold",
    )

    def __init__(
        self,
        stream_path: Path | str | None = _DEFAULT_STREAM_PATH,
        weather_records: Sequence[Mapping[str, Any]] | None = None,
        fault_mode: FaultMode = "normal",
        seed: int = 42,
        temp_noise_std: float = 0.15,
        rh_noise_std: float = 1.0,
        fouling_rate_c_per_tick: float = 0.3,
        coupling_model: ThermalCouplingModel | None = None,
        dt_hours: float = 1.0,
    ) -> None:
        if fault_mode not in _VALID_FAULT_MODES:
            raise ValueError(
                f"fault_mode must be one of {sorted(_VALID_FAULT_MODES)}, got {fault_mode!r}"
            )
        if temp_noise_std < 0.0:
            raise ValueError(f"temp_noise_std must be non-negative, got {temp_noise_std!r}")
        if rh_noise_std < 0.0:
            raise ValueError(f"rh_noise_std must be non-negative, got {rh_noise_std!r}")
        if fouling_rate_c_per_tick < 0.0:
            raise ValueError(
                f"fouling_rate_c_per_tick must be non-negative, got {fouling_rate_c_per_tick!r}"
            )
        if dt_hours <= 0.0:
            raise ValueError(f"dt_hours must be positive, got {dt_hours!r}")

        if weather_records is not None:
            if len(weather_records) == 0:
                raise ValueError("weather_records must not be empty")
            self._records = [dict(rec) for rec in weather_records]
        elif stream_path is not None:
            self._records = _load_parquet_records(Path(stream_path))
        else:
            raise ValueError("Either stream_path or weather_records must be provided")

        self._fault_mode: FaultMode = fault_mode
        self._seed = int(seed)
        self._rng = np.random.default_rng(self._seed)
        self.temp_noise_std = float(temp_noise_std)
        self.rh_noise_std = float(rh_noise_std)
        self.fouling_rate_c_per_tick = float(fouling_rate_c_per_tick)
        self.coupling_model = coupling_model if coupling_model is not None else ThermalCouplingModel()
        self.dt_hours = float(dt_hours)

        self._tick = 0
        self._fouling_offset_c = 0.0
        self._degraded_tevp: float | None = None
        self._degraded_tcold: float | None = None
        self._has_active_setpoint = False
        self._active_tevp = 0.0
        self._active_tcold = 0.0

    @property
    def tick(self) -> int:
        """Return total number of simulated ticks executed."""
        return self._tick

    @property
    def fault_mode(self) -> FaultMode:
        """Return the current active plant fault mode."""
        return self._fault_mode

    @property
    def fouling_offset(self) -> float:
        """Return cumulative heatsink fouling temperature offset (C)."""
        return self._fouling_offset_c

    def set_fault_mode(self, fault_mode: FaultMode) -> None:
        """Switch plant fault mode at runtime."""
        if fault_mode not in _VALID_FAULT_MODES:
            raise ValueError(
                f"fault_mode must be one of {sorted(_VALID_FAULT_MODES)}, got {fault_mode!r}"
            )
        self._fault_mode = fault_mode
        if fault_mode != "tec_degradation":
            self._degraded_tevp = None
            self._degraded_tcold = None

    def clean_heatsink(self) -> None:
        """Reset accumulated heatsink fouling offset and restore normal fault mode."""
        self._fouling_offset_c = 0.0
        if self._fault_mode == "heatsink_fouling":
            self._fault_mode = "normal"

    def apply_setpoint(self, setpoint: ControlSetpoint) -> None:
        """Queue recommended (Tevp, Tcold) setpoints to actuate on the next step()."""
        self._active_tevp = float(setpoint.recommended_tevp)
        self._active_tcold = float(setpoint.recommended_tcold)
        self._has_active_setpoint = True

    def clear_setpoint(self) -> None:
        """Release setpoint override and revert to open-loop record operating points."""
        self._has_active_setpoint = False

    def reset(self) -> None:
        """Reset plant tick counter, RNG stream, fault accumulation, and setpoint state."""
        self._rng = np.random.default_rng(self._seed)
        self._tick = 0
        self._fouling_offset_c = 0.0
        self._degraded_tevp = None
        self._degraded_tcold = None
        self._has_active_setpoint = False
        self._active_tevp = 0.0
        self._active_tcold = 0.0

    def _draw_sensor_noise(self) -> tuple[float, float, float, float, float, float]:
        """Draw reproducible sensor noise in fixed order across all fault modes."""
        if self.temp_noise_std > 0.0:
            n_tevp = float(self._rng.normal(0.0, self.temp_noise_std))
            n_thot = float(self._rng.normal(0.0, self.temp_noise_std))
            n_tcold = float(self._rng.normal(0.0, self.temp_noise_std))
            n_th_tec = float(self._rng.normal(0.0, self.temp_noise_std))
            n_amb = float(self._rng.normal(0.0, self.temp_noise_std))
        else:
            n_tevp = n_thot = n_tcold = n_th_tec = n_amb = 0.0

        n_rh = float(self._rng.normal(0.0, self.rh_noise_std)) if self.rh_noise_std > 0.0 else 0.0
        return n_tevp, n_thot, n_tcold, n_th_tec, n_amb, n_rh

    def step(self) -> TelemetryPacket:
        """Advance the SIL Virtual AWG Plant by one tick and emit a TelemetryPacket."""
        n_records = len(self._records)
        rec = self._records[self._tick % n_records]
        wrap_count = self._tick // n_records

        base_ts = _normalize_timestamp(rec["timestamp"])
        if wrap_count > 0:
            ts = base_ts + timedelta(hours=wrap_count * n_records * self.dt_hours)
            month = ts.month
            day = ts.day
            solar_hours = round(ts.hour + ts.minute / 60.0, 4)
        else:
            ts = base_ts
            month = int(rec.get("Month", ts.month))
            day = int(rec.get("Day", ts.day))
            solar_hours = float(rec.get("Solar_Hours", ts.hour + ts.minute / 60.0))

        solar_radiation = max(0.0, float(rec["Solar_Radiation"]))
        base_amb = float(rec["Ambient_Temp"])
        base_rh = min(100.0, max(0.0, float(rec["Relative_Humidity"])))
        wind_speed = max(0.0, float(rec["Wind_Speed"]))
        pressure_kpa = float(rec["Absolute_Pressure"])
        base_dew_point = float(rec["Dew_Point_Temp"])

        if self._has_active_setpoint:
            tevp_base = self._active_tevp
            tcold_base = self._active_tcold
            thot_base = self.coupling_model.estimate_thot(tcold=tcold_base, ambient_temp=base_amb)
            th_tec_base = self.coupling_model.estimate_th_tec(
                thot=thot_base,
                wind_speed=wind_speed,
                fouling_offset=0.0,
                ambient_temp=base_amb,
            )
        elif "Tevp" in rec and "Tcold" in rec and "Thot" in rec and "Th_TEC" in rec:
            tevp_base = float(rec["Tevp"])
            tcold_base = float(rec["Tcold"])
            thot_base = float(rec["Thot"])
            th_tec_base = float(rec["Th_TEC"])
        else:
            tevp_base = max(4.0, base_dew_point - 7.5)
            tcold_base = max(2.0, tevp_base - 2.5)
            thot_base = self.coupling_model.estimate_thot(tcold=tcold_base, ambient_temp=base_amb)
            th_tec_base = self.coupling_model.estimate_th_tec(
                thot=thot_base,
                wind_speed=wind_speed,
                fouling_offset=0.0,
                ambient_temp=base_amb,
            )

        if self._fault_mode == "heatsink_fouling":
            self._fouling_offset_c += self.fouling_rate_c_per_tick

        thot_clean = thot_base + self._fouling_offset_c
        th_tec_clean = th_tec_base + self._fouling_offset_c

        if self._fault_mode == "tec_degradation":
            if self._degraded_tevp is None or self._degraded_tcold is None:
                self._degraded_tevp = (
                    min(tevp_base, base_dew_point - 0.5)
                    if tevp_base < base_dew_point
                    else tevp_base
                )
                self._degraded_tcold = min(tcold_base, self._degraded_tevp - 1.5)
            else:
                gap = max(0.0, base_dew_point - self._degraded_tevp)
                step_up = max(0.25, 0.12 * gap) if gap > 0.0 else 0.0
                self._degraded_tevp = min(base_dew_point, self._degraded_tevp + step_up)
                self._degraded_tcold = min(
                    self._degraded_tevp - 0.5, self._degraded_tcold + step_up
                )
            tevp_clean = self._degraded_tevp
            tcold_clean = self._degraded_tcold
        else:
            tevp_clean = tevp_base
            tcold_clean = tcold_base

        use_recorded_yield = (
            not self._has_active_setpoint
            and self._fault_mode == "normal"
            and self._fouling_offset_c == 0.0
            and rec.get("Actual_Yield_L") is not None
        )
        if use_recorded_yield:
            actual_yield_l = max(0.0, float(rec["Actual_Yield_L"]))
        else:
            actual_yield_l = _compute_physics_yield_l(
                ambient_temp_c=base_amb,
                rh_pct=base_rh,
                tevp_c=tevp_clean,
                dew_point_c=base_dew_point,
                pressure_kpa=pressure_kpa,
                wind_speed_m_s=wind_speed,
                solar_radiation=solar_radiation,
                th_tec_c=th_tec_clean,
                dt_hours=self.dt_hours,
            )

        n_tevp, n_thot, n_tcold, n_th_tec, n_amb, n_rh = self._draw_sensor_noise()
        self._tick += 1

        return TelemetryPacket(
            timestamp=ts,
            Month=month,
            Day=day,
            Solar_Hours=solar_hours,
            Solar_Radiation=solar_radiation,
            Tevp=tevp_clean + n_tevp,
            Thot=thot_clean + n_thot,
            Tcold=tcold_clean + n_tcold,
            Th_TEC=th_tec_clean + n_th_tec,
            Ambient_Temp=base_amb + n_amb,
            Relative_Humidity=min(100.0, max(0.0, base_rh + n_rh)),
            Wind_Speed=wind_speed,
            Absolute_Pressure=pressure_kpa,
            Dew_Point_Temp=base_dew_point,
            actual_yield_l=actual_yield_l,
            fault_mode=self._fault_mode,
        )
