"""Comprehensive unit, constraint, and latency tests for src/optimizer.py."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import time
from unittest.mock import MagicMock

import numpy as np
import pytest

from src.ml_engine import HybridPredictor
from src.optimizer import SetpointOptimizer, ThermalCouplingModel
from src.physics import calc_dew_point
from src.schemas import ControlSetpoint, TelemetryPacket, TwinPrediction

_MODEL_PATH = Path("models/xgb_water_yield.json")
_METADATA_PATH = Path("models/scaler_metadata.json")


def _make_packet(
    *,
    month: int,
    day: int,
    solar_hours: float,
    solar_radiation: float,
    ambient_temp: float,
    rh_pct: float,
    wind_speed: float,
    pressure_kpa: float = 101.1,
    tevp: float | None = None,
    tcold: float | None = None,
    thot: float = 62.0,
    th_tec: float = 48.0,
) -> TelemetryPacket:
    """Build a valid TelemetryPacket with dynamically computed dew point."""
    dew_point = round(calc_dew_point(ambient_temp, rh_pct), 3)
    chosen_tevp = dew_point - 6.0 if tevp is None else tevp
    chosen_tcold = chosen_tevp - 2.5 if tcold is None else tcold
    return TelemetryPacket(
        timestamp=datetime(2026, month, day, 12, 0, 0, tzinfo=timezone.utc),
        Month=month,
        Day=day,
        Solar_Hours=solar_hours,
        Solar_Radiation=solar_radiation,
        Tevp=chosen_tevp,
        Thot=thot,
        Tcold=chosen_tcold,
        Th_TEC=th_tec,
        Ambient_Temp=ambient_temp,
        Relative_Humidity=rh_pct,
        Wind_Speed=wind_speed,
        Absolute_Pressure=pressure_kpa,
        Dew_Point_Temp=dew_point,
        actual_yield_l=0.35,
        fault_mode="normal",
    )


def _diverse_weather_profiles() -> list[TelemetryPacket]:
    """Create 10 diverse Kerala-envelope and boundary weather telemetry packets."""
    return [
        # 1. Cool dry January morning
        _make_packet(
            month=1,
            day=12,
            solar_hours=7.5,
            solar_radiation=240.0,
            ambient_temp=24.0,
            rh_pct=60.0,
            wind_speed=1.8,
        ),
        # 2. Warm dry February afternoon
        _make_packet(
            month=2,
            day=18,
            solar_hours=13.5,
            solar_radiation=640.0,
            ambient_temp=31.0,
            rh_pct=58.0,
            wind_speed=2.1,
        ),
        # 3. Hot humid March midday
        _make_packet(
            month=3,
            day=22,
            solar_hours=12.0,
            solar_radiation=690.0,
            ambient_temp=33.5,
            rh_pct=68.0,
            wind_speed=2.4,
        ),
        # 4. Peak summer April heat
        _make_packet(
            month=4,
            day=15,
            solar_hours=14.0,
            solar_radiation=620.0,
            ambient_temp=35.0,
            rh_pct=72.0,
            wind_speed=1.5,
        ),
        # 5. Pre-monsoon May sultry evening
        _make_packet(
            month=5,
            day=25,
            solar_hours=16.5,
            solar_radiation=310.0,
            ambient_temp=30.5,
            rh_pct=82.0,
            wind_speed=2.6,
        ),
        # 6. Southwest monsoon June heavy humidity
        _make_packet(
            month=6,
            day=15,
            solar_hours=11.0,
            solar_radiation=350.0,
            ambient_temp=27.2,
            rh_pct=90.0,
            wind_speed=3.5,
        ),
        # 7. Peak monsoon July breezy rain
        _make_packet(
            month=7,
            day=10,
            solar_hours=10.0,
            solar_radiation=280.0,
            ambient_temp=26.2,
            rh_pct=92.0,
            wind_speed=4.2,
        ),
        # 8. August sub-optimal high baseline Tevp (near dew point)
        _make_packet(
            month=8,
            day=19,
            solar_hours=15.0,
            solar_radiation=420.0,
            ambient_temp=27.8,
            rh_pct=86.0,
            wind_speed=3.0,
            tevp=24.8,
            tcold=23.5,
            thot=55.0,
            th_tec=44.0,
        ),
        # 9. Post-monsoon October calm wind
        _make_packet(
            month=10,
            day=8,
            solar_hours=12.5,
            solar_radiation=510.0,
            ambient_temp=29.0,
            rh_pct=80.0,
            wind_speed=0.6,
        ),
        # 10. December baseline already above dew point (dry coil baseline)
        _make_packet(
            month=12,
            day=5,
            solar_hours=9.0,
            solar_radiation=460.0,
            ambient_temp=27.0,
            rh_pct=68.0,
            wind_speed=2.0,
            tevp=23.0,
            tcold=21.5,
            thot=50.0,
            th_tec=41.0,
        ),
    ]


@pytest.fixture(scope="module")
def real_predictor() -> HybridPredictor:
    """Load and warm up the real HybridPredictor once for optimizer tests."""
    predictor = HybridPredictor(_MODEL_PATH, _METADATA_PATH)
    warmup_packet = _diverse_weather_profiles()[0]
    predictor.predict_fast(warmup_packet)
    return predictor


class TestThermalCouplingModel:
    """Behavioral and boundary tests for coupled hot-side and heatsink temperatures."""

    @pytest.mark.parametrize(
        ("ambient_temp", "tcold_low", "tcold_high"),
        [
            (24.0, 4.0, 14.0),
            (29.0, 6.0, 18.0),
            (35.0, 8.0, 22.0),
        ],
    )
    def test_thot_increases_as_tcold_decreases(
        self, ambient_temp: float, tcold_low: float, tcold_high: float
    ) -> None:
        model = ThermalCouplingModel()
        thot_at_low_tcold = model.estimate_thot(tcold=tcold_low, ambient_temp=ambient_temp)
        thot_at_high_tcold = model.estimate_thot(tcold=tcold_high, ambient_temp=ambient_temp)
        assert thot_at_low_tcold > thot_at_high_tcold

    @pytest.mark.parametrize("tcold", [5.0, 12.0, 20.0])
    def test_thot_increases_with_ambient_temp(self, tcold: float) -> None:
        model = ThermalCouplingModel()
        thot_cool = model.estimate_thot(tcold=tcold, ambient_temp=22.0)
        thot_warm = model.estimate_thot(tcold=tcold, ambient_temp=34.0)
        assert thot_warm > thot_cool

    def test_th_tec_increases_with_thot_and_fouling(self) -> None:
        model = ThermalCouplingModel()
        t_base = model.estimate_th_tec(thot=52.0, wind_speed=2.5, fouling_offset=0.0)
        t_hotter = model.estimate_th_tec(thot=68.0, wind_speed=2.5, fouling_offset=0.0)
        t_fouled = model.estimate_th_tec(thot=52.0, wind_speed=2.5, fouling_offset=6.0)
        assert t_hotter > t_base
        assert t_fouled > t_base

    @pytest.mark.parametrize("wind_low,wind_high", [(0.2, 2.0), (2.0, 5.0)])
    def test_th_tec_decreases_with_higher_wind_speed(
        self, wind_low: float, wind_high: float
    ) -> None:
        model = ThermalCouplingModel()
        t_calm = model.estimate_th_tec(thot=60.0, wind_speed=wind_low, fouling_offset=0.0)
        t_windy = model.estimate_th_tec(thot=60.0, wind_speed=wind_high, fouling_offset=0.0)
        assert t_windy < t_calm

    def test_rejects_invalid_inputs(self) -> None:
        model = ThermalCouplingModel()
        with pytest.raises(ValueError, match="finite"):
            model.estimate_thot(float("nan"), 28.0)
        with pytest.raises(ValueError, match="wind_speed"):
            model.estimate_th_tec(55.0, -0.5)


class TestSetpointOptimizer:
    """Constraint, latency, lazy-loading, and edge-case tests for SetpointOptimizer."""

    def test_optimizes_10_diverse_weather_profiles_within_budget_and_constraints(
        self, real_predictor: HybridPredictor
    ) -> None:
        coupling = ThermalCouplingModel()
        optimizer = SetpointOptimizer(
            predictor=real_predictor,
            thermal_limit_c=65.0,
            lambda_thermal=10.0,
            coupling_model=coupling,
        )

        profiles = _diverse_weather_profiles()
        assert len(profiles) == 10

        for packet in profiles:
            t0 = time.perf_counter()
            result = optimizer.optimize(packet)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            assert isinstance(result, ControlSetpoint)
            assert result.optimization_converged is True
            assert elapsed_ms < 250.0, f"Wall-clock solve exceeded 250 ms: {elapsed_ms:.2f} ms"
            assert result.solve_time_ms < 250.0
            assert result.expected_kwh_per_l <= result.baseline_kwh_per_l + 1e-9
            assert 0.0 <= result.recommended_tcold <= result.recommended_tevp
            assert result.recommended_tevp <= packet.Dew_Point_Temp - 0.5 + 1e-6

            coupled_thot = coupling.estimate_thot(
                tcold=result.recommended_tcold,
                ambient_temp=packet.Ambient_Temp,
            )
            coupled_th_tec = coupling.estimate_th_tec(
                thot=coupled_thot,
                wind_speed=packet.Wind_Speed,
                fouling_offset=0.0,
                ambient_temp=packet.Ambient_Temp,
            )
            assert coupled_th_tec <= 65.0 + 1e-6

            if result.baseline_kwh_per_l > 0.0:
                expected_pct = (
                    (result.baseline_kwh_per_l - result.expected_kwh_per_l)
                    / result.baseline_kwh_per_l
                ) * 100.0
                assert result.estimated_savings_pct == pytest.approx(expected_pct, rel=1e-4, abs=1e-4)

    def test_lazy_loading_invariant_shap_never_loaded(self) -> None:
        fresh_predictor = HybridPredictor(_MODEL_PATH, _METADATA_PATH)
        optimizer = SetpointOptimizer(
            predictor=fresh_predictor,
            thermal_limit_c=65.0,
            lambda_thermal=10.0,
        )
        packet = _diverse_weather_profiles()[2]
        result = optimizer.optimize(packet)

        assert result.optimization_converged is True
        assert fresh_predictor._explainer is None

    @pytest.mark.parametrize("dew_point_c", [0.5, 0.0, -3.5])
    def test_infeasible_dew_point_returns_unconverged_gracefully(
        self, real_predictor: HybridPredictor, dew_point_c: float
    ) -> None:
        packet = TelemetryPacket(
            timestamp=datetime(2026, 1, 5, 6, 0, 0, tzinfo=timezone.utc),
            Month=1,
            Day=5,
            Solar_Hours=6.0,
            Solar_Radiation=50.0,
            Tevp=2.0,
            Thot=44.0,
            Tcold=1.0,
            Th_TEC=35.0,
            Ambient_Temp=10.0,
            Relative_Humidity=50.0,
            Wind_Speed=2.0,
            Absolute_Pressure=101.3,
            Dew_Point_Temp=dew_point_c,
            actual_yield_l=0.0,
            fault_mode="normal",
        )
        optimizer = SetpointOptimizer(real_predictor, thermal_limit_c=65.0, lambda_thermal=10.0)
        result = optimizer.optimize(packet)

        assert result.optimization_converged is False
        assert result.expected_kwh_per_l == pytest.approx(result.baseline_kwh_per_l)
        assert result.estimated_savings_pct == pytest.approx(0.0)
        assert result.recommended_tevp == pytest.approx(packet.Tevp)
        assert result.recommended_tcold == pytest.approx(packet.Tcold)

    def test_thermal_limit_constrains_tcold_under_high_ambient_fouling(
        self, real_predictor: HybridPredictor
    ) -> None:
        coupling = ThermalCouplingModel()
        optimizer = SetpointOptimizer(
            predictor=real_predictor,
            thermal_limit_c=54.0,
            lambda_thermal=25.0,
            coupling_model=coupling,
        )
        packet = _make_packet(
            month=4,
            day=20,
            solar_hours=13.0,
            solar_radiation=650.0,
            ambient_temp=34.0,
            rh_pct=70.0,
            wind_speed=0.4,
            tevp=22.0,
            tcold=20.0,
            thot=72.0,
            th_tec=58.0,
        )
        result = optimizer.optimize(packet, fouling_offset=4.0)

        coupled_thot = coupling.estimate_thot(result.recommended_tcold, packet.Ambient_Temp)
        coupled_th_tec = coupling.estimate_th_tec(
            coupled_thot,
            packet.Wind_Speed,
            fouling_offset=4.0,
            ambient_temp=packet.Ambient_Temp,
        )
        assert result.optimization_converged is True
        assert coupled_th_tec <= 54.0 + 1e-6

    def test_candidate_safeguard_keeps_feasible_baseline_if_baseline_is_better(self) -> None:
        mock_predictor = MagicMock(spec=HybridPredictor)
        mock_predictor._explainer = None

        # Baseline has unrealistically low energy -> baseline_kwh_per_l < any coupled point
        packet = _make_packet(
            month=6,
            day=15,
            solar_hours=12.0,
            solar_radiation=500.0,
            ambient_temp=29.0,
            rh_pct=80.0,
            wind_speed=2.5,
            tevp=14.0,
            tcold=12.0,
            thot=42.0,
            th_tec=34.0,
        )
        mock_predictor.predict_fast.return_value = TwinPrediction(
            predicted_yield_l=0.50,
            psychrometric_max_l=1.20,
            condensation_active=True,
            estimated_power_kw=0.10,
            estimated_energy_kwh=0.10,
            specific_energy_kwh_per_l=0.20,
            shap_top_features={},
            yield_ci_lower=0.44,
            yield_ci_upper=0.56,
            is_ood=False,
        )
        mock_predictor.predict_raw_batch.side_effect = lambda X: np.full(
            X.shape[0], 0.40, dtype=np.float64
        )

        optimizer = SetpointOptimizer(mock_predictor, thermal_limit_c=65.0, lambda_thermal=10.0)
        result = optimizer.optimize(packet)

        assert result.optimization_converged is True
        assert result.expected_kwh_per_l <= result.baseline_kwh_per_l
        assert result.recommended_tevp == pytest.approx(packet.Tevp)
        assert result.recommended_tcold == pytest.approx(packet.Tcold)
        assert result.estimated_savings_pct == pytest.approx(0.0)

    def test_rejects_negative_dt_hours(self, real_predictor: HybridPredictor) -> None:
        optimizer = SetpointOptimizer(real_predictor)
        packet = _diverse_weather_profiles()[0]
        with pytest.raises(ValueError, match="dt_hours"):
            optimizer.optimize(packet, dt_hours=-1.0)
