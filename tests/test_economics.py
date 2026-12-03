"""Comprehensive unit and seasonal simulation tests for src/economics.py."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest

from src.economics import (
    KSEBTariffCalculator,
    calculate_economic_report,
    compute_regime_setpoints,
    run_kerala_seasonal_simulation,
    summarize_seasonal_comparison,
)
from src.ml_engine import HybridPredictor
from src.optimizer import ThermalCouplingModel
from src.physics import calc_dew_point
from src.schemas import EconomicReport, SeasonalProfileRow

_CLIMATE_CSV_PATH = Path("data/processed/kollam_12month_climate.csv")
_MODEL_PATH = Path("models/xgb_water_yield.json")
_METADATA_PATH = Path("models/scaler_metadata.json")
_VALID_SEASONS = {"Winter", "Summer", "SW Monsoon", "NE Monsoon"}


class TestKSEBTariffCalculator:
    """Tests for KSEB domestic (telescopic + non-telescopic) and commercial tariffs."""

    @pytest.mark.parametrize(
        ("category", "usage_brackets"),
        [
            ("domestic", [25.0, 75.0, 125.0, 175.0, 225.0, 275.0, 325.0, 375.0, 450.0, 600.0]),
            ("commercial", [50.0, 150.0, 250.0, 400.0, 600.0]),
        ],
    )
    def test_unit_rates_increase_monotonically_across_brackets(
        self, category: str, usage_brackets: list[float]
    ) -> None:
        calc = KSEBTariffCalculator()
        rates = [calc.get_unit_rate(kwh, tariff_category=category) for kwh in usage_brackets]
        charges = [
            calc.calculate_energy_charge(kwh, tariff_category=category) for kwh in usage_brackets
        ]
        assert all(rate > 0.0 for rate in rates)
        assert all(rates[idx] < rates[idx + 1] for idx in range(len(rates) - 1))
        assert all(charges[idx] < charges[idx + 1] for idx in range(len(charges) - 1))

    def test_domestic_telescopic_vs_non_telescopic_boundary(self) -> None:
        calc = KSEBTariffCalculator()
        charge_250 = calc.calculate_energy_charge(250.0, tariff_category="domestic")
        charge_251 = calc.calculate_energy_charge(251.0, tariff_category="domestic")
        rate_250 = calc.get_unit_rate(250.0, tariff_category="domestic")
        rate_251 = calc.get_unit_rate(251.0, tariff_category="domestic")

        # Telescopic rate at 250 kWh is a weighted blend across slabs (< top slab rate),
        # while >250 kWh switches to non-telescopic flat bracket pricing.
        assert rate_250 < rate_251
        assert charge_250 < charge_251
        assert math.isclose(charge_250 / 250.0, rate_250, rel_tol=1e-9)
        assert math.isclose(charge_251 / 251.0, rate_251, rel_tol=1e-9)

    def test_commercial_exceeds_domestic_for_low_to_mid_usage(self) -> None:
        calc = KSEBTariffCalculator()
        for kwh in (50.0, 150.0, 250.0, 550.0):
            assert calc.get_unit_rate(kwh, "commercial") > calc.get_unit_rate(kwh, "domestic")

    def test_zero_kwh_returns_zero_charge_and_base_rate(self) -> None:
        calc = KSEBTariffCalculator()
        for category in ("domestic", "commercial"):
            assert calc.calculate_energy_charge(0.0, category) == 0.0
            assert calc.get_unit_rate(0.0, category) > 0.0

    @pytest.mark.parametrize("bad_category", ["industrial", "agriculture", "", "unknown"])
    def test_invalid_tariff_category_raises_value_error(self, bad_category: str) -> None:
        calc = KSEBTariffCalculator()
        with pytest.raises(ValueError, match="tariff_category"):
            calc.get_unit_rate(100.0, tariff_category=bad_category)
        with pytest.raises(ValueError, match="tariff_category"):
            calc.calculate_energy_charge(100.0, tariff_category=bad_category)

    @pytest.mark.parametrize("bad_kwh", [-1.0, -0.01, float("nan"), float("inf")])
    def test_negative_or_non_finite_kwh_raises_value_error(self, bad_kwh: float) -> None:
        calc = KSEBTariffCalculator()
        with pytest.raises(ValueError):
            calc.get_unit_rate(bad_kwh, tariff_category="domestic")
        with pytest.raises(ValueError):
            calc.calculate_energy_charge(bad_kwh, tariff_category="commercial")


class TestCalculateEconomicReport:
    """Tests for calculate_economic_report and zero/negative edge cases."""

    def test_computes_efficiency_tariff_cost_and_benchmark_flags(self) -> None:
        report = calculate_economic_report(
            yield_l=12.0,
            energy_kwh=6.0,
            tariff_category="domestic",
            monthly_kwh=180.0,
            bottled_water_benchmark_inr=20.0,
            tanker_water_benchmark_inr=0.50,
        )
        assert isinstance(report, EconomicReport)
        assert math.isclose(report.litres_per_kwh, 2.0, rel_tol=1e-9)
        assert report.tariff_category == "domestic"
        assert report.unit_rate_inr_per_kwh > 0.0
        assert report.cost_per_litre_inr is not None
        expected_cost = (6.0 * report.unit_rate_inr_per_kwh) / 12.0
        assert math.isclose(report.cost_per_litre_inr, expected_cost, rel_tol=1e-9)
        assert report.is_cheaper_than_bottled is True
        assert report.is_cheaper_than_tanker is False

    def test_zero_yield_safety_no_zero_division(self) -> None:
        report = calculate_economic_report(
            yield_l=0.0,
            energy_kwh=4.5,
            tariff_category="domestic",
            monthly_kwh=135.0,
        )
        assert report.litres_per_kwh == 0.0
        assert report.cost_per_litre_inr is None
        assert report.is_cheaper_than_bottled is False
        assert report.is_cheaper_than_tanker is False

    def test_zero_energy_and_zero_yield_safe(self) -> None:
        report = calculate_economic_report(
            yield_l=0.0,
            energy_kwh=0.0,
            tariff_category="commercial",
        )
        assert report.litres_per_kwh == 0.0
        assert report.cost_per_litre_inr is None
        assert report.is_cheaper_than_bottled is False
        assert report.is_cheaper_than_tanker is False

    @pytest.mark.parametrize(
        ("yield_l", "energy_kwh"),
        [
            (-0.1, 5.0),
            (5.0, -0.1),
            (-1.0, -1.0),
            (float("nan"), 5.0),
            (5.0, float("inf")),
        ],
    )
    def test_negative_or_non_finite_inputs_raise_value_error(
        self, yield_l: float, energy_kwh: float
    ) -> None:
        with pytest.raises(ValueError):
            calculate_economic_report(yield_l=yield_l, energy_kwh=energy_kwh)


class TestKollamClimateDataset:
    """Tests for data/processed/kollam_12month_climate.csv schema and psychrometrics."""

    def test_kollam_climate_csv_has_12_months_valid_seasons_and_dewpoint_consistency(
        self,
    ) -> None:
        assert _CLIMATE_CSV_PATH.exists(), f"Missing {_CLIMATE_CSV_PATH}"
        df = pd.read_csv(_CLIMATE_CSV_PATH)

        assert len(df) == 12
        assert list(df["Month"]) == list(range(1, 13))
        assert set(df["Season"]).issubset(_VALID_SEASONS)
        assert set(df["Season"]) == _VALID_SEASONS

        for _, row in df.iterrows():
            expected_dp = calc_dew_point(
                float(row["Ambient_Temp"]), float(row["Relative_Humidity"])
            )
            assert abs(float(row["Dew_Point_Temp"]) - expected_dp) < 0.5


class TestKeralaSeasonalSimulation:
    """Tests for ambient-conditioned setpoints, 12-month simulation, and summary."""

    def test_regime_setpoints_coupled_and_distinct(self) -> None:
        coupling = ThermalCouplingModel()
        cons = compute_regime_setpoints(
            ambient_temp_c=30.5,
            dew_point_c=24.5,
            wind_speed_m_s=2.2,
            regime="conservative",
            coupling_model=coupling,
        )
        nom = compute_regime_setpoints(
            ambient_temp_c=30.5,
            dew_point_c=24.5,
            wind_speed_m_s=2.2,
            regime="nominal",
            coupling_model=coupling,
        )
        high = compute_regime_setpoints(
            ambient_temp_c=30.5,
            dew_point_c=24.5,
            wind_speed_m_s=2.2,
            regime="high_cooling",
            coupling_model=coupling,
        )

        # Conservative has highest Tevp/Tcold; high_cooling has lowest Tevp/Tcold and highest Thot/Th_TEC
        assert cons[0] > nom[0] > high[0]
        assert cons[1] > nom[1] > high[1]
        assert high[2] > nom[2] > cons[2]
        assert high[3] > nom[3] > cons[3]

        with pytest.raises(ValueError, match="regime"):
            compute_regime_setpoints(30.0, 24.0, 2.0, regime="turbo")

    def test_run_kerala_seasonal_simulation_12_months_and_operating_hours_scaling(self) -> None:
        predictor = HybridPredictor(_MODEL_PATH, _METADATA_PATH)
        rows_12h = run_kerala_seasonal_simulation(
            predictor=predictor,
            climate_csv_path=_CLIMATE_CSV_PATH,
            tariff_category="domestic",
            regime="nominal",
            operating_hours_per_day=12.0,
        )
        rows_24h = run_kerala_seasonal_simulation(
            predictor=predictor,
            climate_csv_path=_CLIMATE_CSV_PATH,
            tariff_category="domestic",
            regime="nominal",
            operating_hours_per_day=24.0,
        )

        assert len(rows_12h) == 12
        assert all(isinstance(row, SeasonalProfileRow) for row in rows_12h)
        assert [row.month for row in rows_12h] == list(range(1, 13))
        assert all(isinstance(row.is_ood, bool) for row in rows_12h)
        assert all(row.expected_yield_l_per_day >= 0.0 for row in rows_12h)
        assert all(row.energy_kwh_per_day > 0.0 for row in rows_12h)

        # Hourly predict_fast(dt_hours=1.0) scaled cleanly by operating_hours_per_day
        for r12, r24 in zip(rows_12h, rows_24h, strict=True):
            assert math.isclose(
                r24.expected_yield_l_per_day, 2.0 * r12.expected_yield_l_per_day, rel_tol=1e-9
            )
            assert math.isclose(
                r24.energy_kwh_per_day, 2.0 * r12.energy_kwh_per_day, rel_tol=1e-9
            )

    def test_simulation_varies_setpoints_across_months_and_regimes(self) -> None:
        predictor = HybridPredictor(_MODEL_PATH, _METADATA_PATH)
        cons_rows = run_kerala_seasonal_simulation(
            predictor=predictor,
            climate_csv_path=_CLIMATE_CSV_PATH,
            regime="conservative",
            operating_hours_per_day=24.0,
        )
        high_rows = run_kerala_seasonal_simulation(
            predictor=predictor,
            climate_csv_path=_CLIMATE_CSV_PATH,
            regime="high_cooling",
            operating_hours_per_day=24.0,
        )

        # High cooling draws more daily energy than conservative in every month
        assert all(
            hi.energy_kwh_per_day > lo.energy_kwh_per_day
            for hi, lo in zip(high_rows, cons_rows, strict=True)
        )
        # Ambient/dewpoint variation produces distinct energy & yield values across months
        assert len({round(r.energy_kwh_per_day, 4) for r in cons_rows}) > 1
        assert len({round(r.expected_yield_l_per_day, 4) for r in high_rows}) > 1

    def test_summarize_seasonal_comparison_is_dynamic_and_non_hardcoded(self) -> None:
        predictor = HybridPredictor(_MODEL_PATH, _METADATA_PATH)
        rows = run_kerala_seasonal_simulation(
            predictor=predictor,
            climate_csv_path=_CLIMATE_CSV_PATH,
            tariff_category="domestic",
            regime="nominal",
            operating_hours_per_day=24.0,
        )
        summary = summarize_seasonal_comparison(rows)

        assert summary["peak_summer_month"] in {"March", "April", "May"}
        assert summary["summer_mean_yield_l_per_day"] > 0.0
        assert summary["sw_monsoon_mean_yield_l_per_day"] > 0.0
        assert summary["summer_mean_litres_per_kwh"] > 0.0
        assert summary["sw_monsoon_mean_litres_per_kwh"] > 0.0
        assert summary["summer_mean_cost_per_litre_inr"] is not None
        assert summary["sw_monsoon_mean_cost_per_litre_inr"] is not None
        assert summary["annual_total_yield_l"] > 0.0
        assert summary["annual_total_energy_kwh"] > 0.0

        # Verify dynamic computation on custom synthetic rows (not hardcoded)
        custom_rows = [
            SeasonalProfileRow(
                month=4,
                month_name="April",
                season="Summer",
                ambient_temp_c=33.0,
                relative_humidity_pct=70.0,
                dew_point_c=26.8,
                expected_yield_l_per_day=8.0,
                energy_kwh_per_day=4.0,
                litres_per_kwh=2.0,
                cost_per_litre_inr=3.0,
                is_ood=False,
            ),
            SeasonalProfileRow(
                month=7,
                month_name="July",
                season="SW Monsoon",
                ambient_temp_c=26.5,
                relative_humidity_pct=91.0,
                dew_point_c=24.9,
                expected_yield_l_per_day=12.0,
                energy_kwh_per_day=3.0,
                litres_per_kwh=4.0,
                cost_per_litre_inr=1.5,
                is_ood=False,
            ),
        ]
        custom_summary = summarize_seasonal_comparison(custom_rows)
        assert math.isclose(custom_summary["summer_mean_yield_l_per_day"], 8.0)
        assert math.isclose(custom_summary["sw_monsoon_mean_yield_l_per_day"], 12.0)
        assert math.isclose(custom_summary["sw_monsoon_yield_advantage_pct"], 50.0)
        assert math.isclose(custom_summary["sw_monsoon_efficiency_advantage_pct"], 100.0)
        assert math.isclose(custom_summary["sw_monsoon_cost_reduction_pct"], 50.0)

    def test_invalid_simulation_inputs_raise_value_error(self) -> None:
        predictor = HybridPredictor(_MODEL_PATH, _METADATA_PATH)
        with pytest.raises(ValueError, match="operating_hours_per_day"):
            run_kerala_seasonal_simulation(
                predictor=predictor,
                climate_csv_path=_CLIMATE_CSV_PATH,
                operating_hours_per_day=25.0,
            )
        with pytest.raises(ValueError):
            summarize_seasonal_comparison([])
