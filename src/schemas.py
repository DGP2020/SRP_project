"""Canonical feature contracts and Pydantic v2 schemas for the AWG Digital Twin."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

CANONICAL_FEATURES: tuple[str, ...] = (
    "Month",
    "Day",
    "Solar_Hours",
    "Solar_Radiation",
    "Tevp",
    "Thot",
    "Tcold",
    "Th_TEC",
    "Ambient_Temp",
    "Relative_Humidity",
    "Wind_Speed",
    "Absolute_Pressure",
    "Dew_Point_Temp",
)

CONTEXT_COLUMN_ALIASES: dict[str, str] = {
    "Solar Hours": "Solar_Hours",
    "Solar Radiation": "Solar_Radiation",
    "Ambient Temperature": "Ambient_Temp",
    "Relative Humidity": "Relative_Humidity",
    "Wind Speed": "Wind_Speed",
    "Absolute Pressure": "Absolute_Pressure",
    "Dew Point Temperature": "Dew_Point_Temp",
}


class TelemetryPacket(BaseModel):
    """Single-tick telemetry observation for the Virtual AWG Plant and Twin core."""

    timestamp: datetime
    Month: int = Field(..., ge=1, le=12)
    Day: int = Field(..., ge=1, le=31)
    Solar_Hours: float = Field(..., ge=0.0, le=24.0)
    Solar_Radiation: float = Field(..., ge=0.0)
    Tevp: float
    Thot: float
    Tcold: float
    Th_TEC: float
    Ambient_Temp: float
    Relative_Humidity: float = Field(..., ge=0.0, le=100.0)
    Wind_Speed: float = Field(..., ge=0.0)
    Absolute_Pressure: float = Field(..., gt=0.0)
    Dew_Point_Temp: float
    actual_yield_l: float | None = Field(default=None, ge=0.0)
    fault_mode: Literal["normal", "heatsink_fouling", "tec_degradation"] = "normal"

    def to_feature_array(self) -> np.ndarray:
        """Return the 13 canonical model inputs as a float32 NumPy vector."""
        return np.array(
            [getattr(self, feature_name) for feature_name in CANONICAL_FEATURES],
            dtype=np.float32,
        )


class TwinPrediction(BaseModel):
    """Hybrid physics-gated ML prediction, energy estimate, and SHAP attribution."""

    predicted_yield_l: float
    psychrometric_max_l: float
    condensation_active: bool
    estimated_power_kw: float
    estimated_energy_kwh: float
    specific_energy_kwh_per_l: float
    shap_top_features: dict[str, float] = Field(default_factory=dict)
    yield_ci_lower: float | None = None
    yield_ci_upper: float | None = None
    is_ood: bool = False


class DiagnosticReport(BaseModel):
    """Dual-layer anomaly detection and predictive maintenance health output."""

    residual_error: float
    z_score: float
    is_anomaly: bool
    anomaly_reason: str
    health_index: float = Field(..., ge=0.0, le=100.0)
    rul_hours_estimate: float
    maintenance_alert: bool


class ControlSetpoint(BaseModel):
    """Constrained optimizer output for closed-loop TEC setpoint actuation."""

    recommended_tevp: float
    recommended_tcold: float
    expected_yield_l: float
    expected_kwh_per_l: float
    baseline_kwh_per_l: float
    estimated_savings_pct: float
    optimization_converged: bool
    solve_time_ms: float = 0.0


class EconomicReport(BaseModel):
    """KSEB electricity tariff and water-cost feasibility breakdown."""

    yield_l: float
    energy_kwh: float
    litres_per_kwh: float
    tariff_category: str
    unit_rate_inr_per_kwh: float
    cost_per_litre_inr: float | None
    bottled_water_benchmark_inr: float
    tanker_water_benchmark_inr: float
    is_cheaper_than_bottled: bool
    is_cheaper_than_tanker: bool


class SeasonalProfileRow(BaseModel):
    """Representative monthly yield, energy, and cost row for Kerala climate simulation."""

    month: int = Field(..., ge=1, le=12)
    month_name: str
    season: str
    ambient_temp_c: float
    relative_humidity_pct: float = Field(..., ge=0.0, le=100.0)
    dew_point_c: float
    expected_yield_l_per_day: float
    energy_kwh_per_day: float
    litres_per_kwh: float
    cost_per_litre_inr: float | None
    is_ood: bool
