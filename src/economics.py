"""KSEB electricity tariff engine and 12-month Kerala seasonal AWG simulation.

Off-hot-path economic analysis module converting HybridPredictor hourly water-yield
and TEC energy predictions into KSEB INR/L cost breakdowns and Kollam seasonal
comparison profiles.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timezone
import math
from pathlib import Path
from typing import Any

import pandas as pd

from src.ml_engine import HybridPredictor
from src.optimizer import ThermalCouplingModel
from src.schemas import EconomicReport, SeasonalProfileRow, TelemetryPacket

DEFAULT_BOTTLED_WATER_BENCHMARK_INR = 20.0
DEFAULT_TANKER_WATER_BENCHMARK_INR = 0.50
VALID_TARIFF_CATEGORIES: tuple[str, ...] = ("domestic", "commercial")
VALID_REGIMES: tuple[str, ...] = ("conservative", "nominal", "high_cooling")

_DAYS_IN_MONTH: tuple[int, ...] = (0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)

# Regime parameters: (dew_point_depression_c, tevp_to_tcold_lift_c, min_tevp_c, min_tcold_c)
_REGIME_PARAMS: dict[str, tuple[float, float, float, float]] = {
    "conservative": (5.5, 2.0, 6.0, 3.0),
    "nominal": (8.5, 2.5, 5.5, 2.5),
    "high_cooling": (11.5, 3.0, 5.0, 2.0),
}


def _validate_non_negative(value: float, name: str) -> float:
    """Validate that a numeric input is finite and non-negative."""
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be finite and non-negative, got {value!r}")
    return val


def _validate_positive(value: float, name: str) -> float:
    """Validate that a numeric input is finite and strictly positive."""
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and positive, got {value!r}")
    return val


def _normalize_category(tariff_category: str) -> str:
    """Normalize and validate a KSEB tariff category."""
    if not isinstance(tariff_category, str):
        raise ValueError(
            f"tariff_category must be one of {VALID_TARIFF_CATEGORIES}, got {tariff_category!r}"
        )
    normalized = tariff_category.strip().lower()
    if normalized not in VALID_TARIFF_CATEGORIES:
        raise ValueError(
            f"Unsupported tariff_category {tariff_category!r}; expected one of {VALID_TARIFF_CATEGORIES}"
        )
    return normalized


class KSEBTariffCalculator:
    """Kerala State Electricity Board (KSEB) energy tariff slab calculator.

    Models:
    - ``domestic`` (LT-I(a)): telescopic slab billing for monthly consumption <= 250 kWh
      and non-telescopic bracket billing above 250 kWh.
    - ``commercial`` (LT-VII(A)): non-telescopic progressive slab brackets.
    """

    __slots__ = ()

    TELESCOPIC_THRESHOLD_KWH: float = 250.0

    _DOMESTIC_TELESCOPIC_SLABS: tuple[tuple[float, float], ...] = (
        (50.0, 3.25),
        (100.0, 4.05),
        (150.0, 5.10),
        (200.0, 6.95),
        (250.0, 8.20),
    )

    _DOMESTIC_NON_TELESCOPIC_SLABS: tuple[tuple[float, float], ...] = (
        (300.0, 6.40),
        (350.0, 7.25),
        (400.0, 7.60),
        (500.0, 7.90),
        (math.inf, 8.80),
    )

    _COMMERCIAL_SLABS: tuple[tuple[float, float], ...] = (
        (100.0, 6.05),
        (200.0, 6.80),
        (300.0, 7.50),
        (500.0, 8.15),
        (math.inf, 9.30),
    )

    @staticmethod
    def _lookup_flat_bracket_rate(
        monthly_kwh: float,
        slabs: tuple[tuple[float, float], ...],
    ) -> float:
        for upper_kwh, rate in slabs:
            if monthly_kwh <= upper_kwh:
                return rate
        return slabs[-1][1]  # pragma: no cover - math.inf upper bound is unreachable fallback

    def calculate_energy_charge(
        self,
        monthly_kwh: float,
        tariff_category: str = "domestic",
    ) -> float:
        """Compute total monthly KSEB energy charge (INR) for the given kWh and category."""
        kwh = _validate_non_negative(monthly_kwh, "monthly_kwh")
        category = _normalize_category(tariff_category)

        if kwh == 0.0:
            return 0.0

        if category == "domestic":
            if kwh <= self.TELESCOPIC_THRESHOLD_KWH:
                charge = 0.0
                prev_upper = 0.0
                for upper_kwh, rate in self._DOMESTIC_TELESCOPIC_SLABS:
                    if kwh <= prev_upper:
                        break
                    slab_units = min(kwh, upper_kwh) - prev_upper
                    charge += slab_units * rate
                    prev_upper = upper_kwh
                return charge
            rate = self._lookup_flat_bracket_rate(kwh, self._DOMESTIC_NON_TELESCOPIC_SLABS)
            return kwh * rate

        rate = self._lookup_flat_bracket_rate(kwh, self._COMMERCIAL_SLABS)
        return kwh * rate

    def get_unit_rate(
        self,
        monthly_kwh: float,
        tariff_category: str = "domestic",
    ) -> float:
        """Return effective KSEB unit rate (INR/kWh) for the given monthly usage."""
        kwh = _validate_non_negative(monthly_kwh, "monthly_kwh")
        category = _normalize_category(tariff_category)

        if kwh == 0.0:
            if category == "domestic":
                return self._DOMESTIC_TELESCOPIC_SLABS[0][1]
            return self._COMMERCIAL_SLABS[0][1]

        return self.calculate_energy_charge(kwh, category) / kwh


def calculate_economic_report(
    yield_l: float,
    energy_kwh: float,
    tariff_category: str = "domestic",
    monthly_kwh: float | None = None,
    bottled_water_benchmark_inr: float = DEFAULT_BOTTLED_WATER_BENCHMARK_INR,
    tanker_water_benchmark_inr: float = DEFAULT_TANKER_WATER_BENCHMARK_INR,
    calculator: KSEBTariffCalculator | None = None,
) -> EconomicReport:
    """Build an EconomicReport with zero-yield safety and KSEB tariff benchmarking."""
    yld = _validate_non_negative(yield_l, "yield_l")
    energy = _validate_non_negative(energy_kwh, "energy_kwh")
    category = _normalize_category(tariff_category)
    bottled_bench = _validate_positive(
        bottled_water_benchmark_inr, "bottled_water_benchmark_inr"
    )
    tanker_bench = _validate_positive(
        tanker_water_benchmark_inr, "tanker_water_benchmark_inr"
    )

    effective_monthly_kwh = (
        energy if monthly_kwh is None else _validate_non_negative(monthly_kwh, "monthly_kwh")
    )
    calc = calculator if calculator is not None else KSEBTariffCalculator()
    unit_rate = calc.get_unit_rate(effective_monthly_kwh, tariff_category=category)

    if yld == 0.0:
        return EconomicReport(
            yield_l=0.0,
            energy_kwh=energy,
            litres_per_kwh=0.0,
            tariff_category=category,
            unit_rate_inr_per_kwh=unit_rate,
            cost_per_litre_inr=None,
            bottled_water_benchmark_inr=bottled_bench,
            tanker_water_benchmark_inr=tanker_bench,
            is_cheaper_than_bottled=False,
            is_cheaper_than_tanker=False,
        )

    litres_per_kwh = yld / energy if energy > 0.0 else 0.0
    cost_per_litre_inr = (energy * unit_rate) / yld

    return EconomicReport(
        yield_l=yld,
        energy_kwh=energy,
        litres_per_kwh=litres_per_kwh,
        tariff_category=category,
        unit_rate_inr_per_kwh=unit_rate,
        cost_per_litre_inr=cost_per_litre_inr,
        bottled_water_benchmark_inr=bottled_bench,
        tanker_water_benchmark_inr=tanker_bench,
        is_cheaper_than_bottled=cost_per_litre_inr < bottled_bench,
        is_cheaper_than_tanker=cost_per_litre_inr < tanker_bench,
    )


def compute_regime_setpoints(
    ambient_temp_c: float,
    dew_point_c: float,
    wind_speed_m_s: float,
    regime: str = "nominal",
    coupling_model: ThermalCouplingModel | None = None,
) -> tuple[float, float, float, float]:
    """Compute ambient-conditioned, thermally coupled (Tevp, Tcold, Thot, Th_TEC) setpoints."""
    if not isinstance(regime, str) or regime.strip().lower() not in VALID_REGIMES:
        raise ValueError(f"Unsupported regime {regime!r}; expected one of {VALID_REGIMES}")

    norm_regime = regime.strip().lower()
    t_amb = float(ambient_temp_c)
    t_dp = float(dew_point_c)
    wind = _validate_non_negative(wind_speed_m_s, "wind_speed_m_s")
    if not (math.isfinite(t_amb) and math.isfinite(t_dp)):
        raise ValueError("ambient_temp_c and dew_point_c must be finite numbers.")

    depression, lift, min_tevp, min_tcold = _REGIME_PARAMS[norm_regime]
    tevp = max(min_tevp, t_dp - depression)
    tcold = max(min_tcold, tevp - lift)

    model = coupling_model if coupling_model is not None else ThermalCouplingModel()
    thot = model.estimate_thot(tcold=tcold, ambient_temp=t_amb)
    th_tec = model.estimate_th_tec(
        thot=thot,
        wind_speed=wind,
        fouling_offset=0.0,
        ambient_temp=t_amb,
    )
    return tevp, tcold, thot, th_tec


def run_kerala_seasonal_simulation(
    predictor: HybridPredictor,
    climate_csv_path: Path | str = Path("data/processed/kollam_12month_climate.csv"),
    tariff_category: str = "domestic",
    regime: str = "nominal",
    operating_hours_per_day: float = 24.0,
    coupling_model: ThermalCouplingModel | None = None,
    calculator: KSEBTariffCalculator | None = None,
) -> list[SeasonalProfileRow]:
    """Run an off-hot-path 12-month Kerala climate simulation using hourly HybridPredictor calls."""
    op_hours = float(operating_hours_per_day)
    if not math.isfinite(op_hours) or op_hours <= 0.0 or op_hours > 24.0:
        raise ValueError(
            f"operating_hours_per_day must be in (0, 24], got {operating_hours_per_day!r}"
        )

    category = _normalize_category(tariff_category)
    model = coupling_model if coupling_model is not None else ThermalCouplingModel()
    calc = calculator if calculator is not None else KSEBTariffCalculator()

    df = pd.read_csv(Path(climate_csv_path))
    rows: list[SeasonalProfileRow] = []

    for _, record in df.iterrows():
        month = int(record["Month"])
        day = int(record["Day"])
        ambient_temp = float(record["Ambient_Temp"])
        rh_pct = float(record["Relative_Humidity"])
        wind_speed = float(record["Wind_Speed"])
        dew_point = float(record["Dew_Point_Temp"])

        tevp, tcold, thot, th_tec = compute_regime_setpoints(
            ambient_temp_c=ambient_temp,
            dew_point_c=dew_point,
            wind_speed_m_s=wind_speed,
            regime=regime,
            coupling_model=model,
        )

        packet = TelemetryPacket(
            timestamp=datetime(2026, month, day, 12, 0, 0, tzinfo=timezone.utc),
            Month=month,
            Day=day,
            Solar_Hours=float(record["Solar_Hours"]),
            Solar_Radiation=float(record["Solar_Radiation"]),
            Tevp=tevp,
            Thot=thot,
            Tcold=tcold,
            Th_TEC=th_tec,
            Ambient_Temp=ambient_temp,
            Relative_Humidity=rh_pct,
            Wind_Speed=wind_speed,
            Absolute_Pressure=float(record["Absolute_Pressure"]),
            Dew_Point_Temp=dew_point,
            actual_yield_l=None,
            fault_mode="normal",
        )

        hourly_pred = predictor.predict_fast(packet, dt_hours=1.0)
        daily_yield_l = hourly_pred.predicted_yield_l * op_hours
        daily_energy_kwh = hourly_pred.estimated_energy_kwh * op_hours
        days_in_month = _DAYS_IN_MONTH[month] if 1 <= month <= 12 else 30
        monthly_kwh = daily_energy_kwh * days_in_month

        econ = calculate_economic_report(
            yield_l=daily_yield_l,
            energy_kwh=daily_energy_kwh,
            tariff_category=category,
            monthly_kwh=monthly_kwh,
            calculator=calc,
        )

        rows.append(
            SeasonalProfileRow(
                month=month,
                month_name=str(record["Month_Name"]),
                season=str(record["Season"]),
                ambient_temp_c=ambient_temp,
                relative_humidity_pct=rh_pct,
                dew_point_c=dew_point,
                expected_yield_l_per_day=daily_yield_l,
                energy_kwh_per_day=daily_energy_kwh,
                litres_per_kwh=econ.litres_per_kwh,
                cost_per_litre_inr=econ.cost_per_litre_inr,
                is_ood=hourly_pred.is_ood,
            )
        )

    return rows


def _mean_or_none(values: list[float | None]) -> float | None:
    """Compute arithmetic mean ignoring None values, or return None if empty."""
    valid = [v for v in values if v is not None]
    if not valid:
        return None
    return sum(valid) / len(valid)


def summarize_seasonal_comparison(rows: Sequence[SeasonalProfileRow]) -> dict[str, Any]:
    """Dynamically summarize Peak Summer vs SW Monsoon yield, efficiency, and cost."""
    if not rows:
        raise ValueError("rows must be non-empty.")

    summer_rows = [r for r in rows if r.season == "Summer"]
    monsoon_rows = [r for r in rows if r.season == "SW Monsoon"]
    if not summer_rows or not monsoon_rows:
        raise ValueError("rows must include both 'Summer' and 'SW Monsoon' seasons.")

    peak_summer = max(summer_rows, key=lambda r: r.ambient_temp_c)

    summer_mean_yield = sum(r.expected_yield_l_per_day for r in summer_rows) / len(summer_rows)
    monsoon_mean_yield = sum(r.expected_yield_l_per_day for r in monsoon_rows) / len(monsoon_rows)

    summer_mean_eff = sum(r.litres_per_kwh for r in summer_rows) / len(summer_rows)
    monsoon_mean_eff = sum(r.litres_per_kwh for r in monsoon_rows) / len(monsoon_rows)

    summer_mean_cost = _mean_or_none([r.cost_per_litre_inr for r in summer_rows])
    monsoon_mean_cost = _mean_or_none([r.cost_per_litre_inr for r in monsoon_rows])

    yield_advantage_pct = (
        ((monsoon_mean_yield - summer_mean_yield) / summer_mean_yield) * 100.0
        if summer_mean_yield > 0.0
        else 0.0
    )
    efficiency_advantage_pct = (
        ((monsoon_mean_eff - summer_mean_eff) / summer_mean_eff) * 100.0
        if summer_mean_eff > 0.0
        else 0.0
    )
    cost_reduction_pct = (
        ((summer_mean_cost - monsoon_mean_cost) / summer_mean_cost) * 100.0
        if (summer_mean_cost is not None and monsoon_mean_cost is not None and summer_mean_cost > 0.0)
        else 0.0
    )

    annual_total_yield_l = sum(
        r.expected_yield_l_per_day * (_DAYS_IN_MONTH[r.month] if 1 <= r.month <= 12 else 30)
        for r in rows
    )
    annual_total_energy_kwh = sum(
        r.energy_kwh_per_day * (_DAYS_IN_MONTH[r.month] if 1 <= r.month <= 12 else 30)
        for r in rows
    )

    return {
        "peak_summer_month": peak_summer.month_name,
        "peak_summer_ambient_temp_c": peak_summer.ambient_temp_c,
        "peak_summer_yield_l_per_day": peak_summer.expected_yield_l_per_day,
        "peak_summer_litres_per_kwh": peak_summer.litres_per_kwh,
        "peak_summer_cost_per_litre_inr": peak_summer.cost_per_litre_inr,
        "summer_mean_yield_l_per_day": summer_mean_yield,
        "sw_monsoon_mean_yield_l_per_day": monsoon_mean_yield,
        "summer_mean_litres_per_kwh": summer_mean_eff,
        "sw_monsoon_mean_litres_per_kwh": monsoon_mean_eff,
        "summer_mean_cost_per_litre_inr": summer_mean_cost,
        "sw_monsoon_mean_cost_per_litre_inr": monsoon_mean_cost,
        "sw_monsoon_yield_advantage_pct": yield_advantage_pct,
        "sw_monsoon_efficiency_advantage_pct": efficiency_advantage_pct,
        "sw_monsoon_cost_reduction_pct": cost_reduction_pct,
        "annual_total_yield_l": annual_total_yield_l,
        "annual_total_energy_kwh": annual_total_energy_kwh,
        "ood_months": [r.month_name for r in rows if r.is_ood],
    }
