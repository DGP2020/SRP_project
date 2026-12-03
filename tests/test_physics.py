"""Unit tests for psychrometric physics, condensation gate, and TEC energy estimator."""

from __future__ import annotations

import math

import pytest

from src.physics import (
    apply_condensation_gate,
    calc_dew_point,
    calc_humidity_ratio,
    calc_psychrometric_max_yield_l,
    calc_saturation_vapor_pressure,
    calc_specific_energy_kwh_per_l,
    estimate_tec_energy_kwh,
)


class TestSaturationVaporPressure:
    """Tests for calc_saturation_vapor_pressure."""

    def test_reference_25c_matches_standard(self) -> None:
        es_25 = calc_saturation_vapor_pressure(25.0)
        assert es_25 == pytest.approx(3.169, rel=0.005)

    def test_reference_bounds_0c_and_50c(self) -> None:
        assert calc_saturation_vapor_pressure(0.0) == pytest.approx(0.611, rel=0.01)
        assert calc_saturation_vapor_pressure(50.0) == pytest.approx(12.35, rel=0.01)

    def test_strictly_monotonic_0_to_50c(self) -> None:
        temps = [float(t) for t in range(0, 51)]
        pressures = [calc_saturation_vapor_pressure(t) for t in temps]
        assert all(p2 > p1 for p1, p2 in zip(pressures, pressures[1:]))

    def test_subzero_temperature_positive_and_below_0c(self) -> None:
        es_neg10 = calc_saturation_vapor_pressure(-10.0)
        assert 0.0 < es_neg10 < calc_saturation_vapor_pressure(0.0)

    @pytest.mark.parametrize("bad_temp", [float("nan"), float("inf"), float("-inf"), -273.2])
    def test_invalid_temperature_raises_value_error(self, bad_temp: float) -> None:
        with pytest.raises(ValueError):
            calc_saturation_vapor_pressure(bad_temp)


class TestHumidityRatio:
    """Tests for calc_humidity_ratio."""

    def test_standard_psychrometric_25c_60rh(self) -> None:
        w = calc_humidity_ratio(temp_c=25.0, rh_pct=60.0, pressure_kpa=101.325)
        assert w == pytest.approx(0.01190, rel=0.015)

    def test_zero_rh_returns_zero_humidity_ratio(self) -> None:
        assert calc_humidity_ratio(temp_c=25.0, rh_pct=0.0, pressure_kpa=101.325) == 0.0

    def test_increases_with_rh_and_decreases_with_pressure(self) -> None:
        w_low_rh = calc_humidity_ratio(30.0, 40.0, 101.325)
        w_high_rh = calc_humidity_ratio(30.0, 80.0, 101.325)
        w_high_press = calc_humidity_ratio(30.0, 80.0, 105.0)
        assert w_high_rh > w_low_rh
        assert w_high_rh > w_high_press

    @pytest.mark.parametrize("bad_rh", [-0.1, -10.0, 100.1, 150.0, float("nan")])
    def test_invalid_rh_raises_value_error(self, bad_rh: float) -> None:
        with pytest.raises(ValueError):
            calc_humidity_ratio(25.0, bad_rh, 101.325)

    @pytest.mark.parametrize("bad_pressure", [0.0, -10.0, 1.0, float("nan"), float("inf")])
    def test_invalid_pressure_raises_value_error(self, bad_pressure: float) -> None:
        with pytest.raises(ValueError):
            calc_humidity_ratio(25.0, 80.0, bad_pressure)


class TestDewPoint:
    """Tests for calc_dew_point."""

    @pytest.mark.parametrize("temp_c", [0.0, 15.0, 25.0, 38.5])
    def test_rh_100_equals_ambient_temp(self, temp_c: float) -> None:
        assert calc_dew_point(temp_c, 100.0) == pytest.approx(temp_c, abs=1e-9)

    def test_magnus_tetens_inverse_reference(self) -> None:
        a, b = 17.625, 243.04
        t, rh = 25.0, 60.0
        gamma = math.log(rh / 100.0) + (a * t) / (b + t)
        expected = (b * gamma) / (a - gamma)
        assert calc_dew_point(t, rh) == pytest.approx(expected, abs=1e-9)
        assert calc_dew_point(t, rh) < t

    @pytest.mark.parametrize("bad_rh", [0.0, -1.0, 100.01, 120.0, float("nan")])
    def test_invalid_rh_raises_value_error(self, bad_rh: float) -> None:
        with pytest.raises(ValueError):
            calc_dew_point(25.0, bad_rh)

    def test_invalid_temperature_below_magnus_pole_raises_value_error(self) -> None:
        with pytest.raises(ValueError):
            calc_dew_point(-243.1, 50.0)


class TestPsychrometricMaxYield:
    """Tests for calc_psychrometric_max_yield_l."""

    def test_zero_when_tevp_above_or_equal_dew_point(self) -> None:
        dp = calc_dew_point(30.0, 70.0)
        assert calc_psychrometric_max_yield_l(30.0, 70.0, tevp_c=dp + 2.0) == 0.0
        assert calc_psychrometric_max_yield_l(30.0, 70.0, tevp_c=dp) == 0.0

    def test_zero_when_rh_is_zero(self) -> None:
        assert calc_psychrometric_max_yield_l(30.0, 0.0, tevp_c=10.0) == 0.0

    def test_positive_and_linear_with_dt_hours_below_dew_point(self) -> None:
        y_1h = calc_psychrometric_max_yield_l(
            ambient_temp_c=29.5,
            rh_pct=78.0,
            tevp_c=14.5,
            pressure_kpa=101.1,
            airflow_kg_s=0.05,
            dt_hours=1.0,
        )
        y_2h = calc_psychrometric_max_yield_l(
            ambient_temp_c=29.5,
            rh_pct=78.0,
            tevp_c=14.5,
            pressure_kpa=101.1,
            airflow_kg_s=0.05,
            dt_hours=2.0,
        )
        y_0h = calc_psychrometric_max_yield_l(
            ambient_temp_c=29.5,
            rh_pct=78.0,
            tevp_c=14.5,
            pressure_kpa=101.1,
            airflow_kg_s=0.05,
            dt_hours=0.0,
        )
        assert y_1h > 0.0
        assert y_2h == pytest.approx(2.0 * y_1h, rel=1e-9)
        assert y_0h == 0.0

    def test_yield_increases_with_deeper_subcooling(self) -> None:
        y_warm_coil = calc_psychrometric_max_yield_l(30.0, 75.0, tevp_c=20.0)
        y_cold_coil = calc_psychrometric_max_yield_l(30.0, 75.0, tevp_c=10.0)
        assert y_cold_coil > y_warm_coil > 0.0

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"dt_hours": -0.5},
            {"airflow_kg_s": -0.01},
            {"rh_pct": -1.0},
            {"rh_pct": 101.0},
            {"pressure_kpa": 0.0},
        ],
    )
    def test_invalid_inputs_raise_value_error(self, kwargs: dict[str, float]) -> None:
        params: dict[str, float] = {
            "ambient_temp_c": 28.0,
            "rh_pct": 70.0,
            "tevp_c": 12.0,
            "pressure_kpa": 101.325,
            "airflow_kg_s": 0.05,
            "dt_hours": 1.0,
        }
        params.update(kwargs)
        with pytest.raises(ValueError):
            calc_psychrometric_max_yield_l(**params)


class TestCondensationGate:
    """Tests for apply_condensation_gate."""

    def test_gate_closed_when_tevp_above_dew_point(self) -> None:
        gated, active = apply_condensation_gate(raw_ml_yield=0.55, tevp=26.0, dew_point=24.0)
        assert gated == 0.0
        assert active is False

    def test_gate_closed_at_exact_equality(self) -> None:
        gated, active = apply_condensation_gate(raw_ml_yield=0.35, tevp=24.0, dew_point=24.0)
        assert gated == 0.0
        assert active is False

    def test_gate_open_passes_positive_yield(self) -> None:
        gated, active = apply_condensation_gate(raw_ml_yield=0.42, tevp=14.5, dew_point=25.2)
        assert gated == pytest.approx(0.42)
        assert isinstance(gated, float)
        assert active is True

    def test_gate_open_clamps_negative_ml_noise(self) -> None:
        gated, active = apply_condensation_gate(raw_ml_yield=-0.07, tevp=14.5, dew_point=25.2)
        assert gated == 0.0
        assert active is True


class TestTecEnergyEstimator:
    """Tests for estimate_tec_energy_kwh and calc_specific_energy_kwh_per_l."""

    def test_positive_and_linear_with_dt_hours(self) -> None:
        e_1h = estimate_tec_energy_kwh(
            thot=62.0, tcold=12.0, th_tec=48.0, ambient_temp=29.5, dt_hours=1.0
        )
        e_2h = estimate_tec_energy_kwh(
            thot=62.0, tcold=12.0, th_tec=48.0, ambient_temp=29.5, dt_hours=2.5
        )
        e_0h = estimate_tec_energy_kwh(
            thot=62.0, tcold=12.0, th_tec=48.0, ambient_temp=29.5, dt_hours=0.0
        )
        assert e_1h > 0.0
        assert e_2h == pytest.approx(2.5 * e_1h, rel=1e-9)
        assert e_0h == 0.0

    def test_increases_monotonically_with_thermal_lift(self) -> None:
        lifts = [0.0, 10.0, 25.0, 40.0, 60.0]
        energies = [
            estimate_tec_energy_kwh(
                thot=15.0 + lift,
                tcold=15.0,
                th_tec=45.0,
                ambient_temp=30.0,
                dt_hours=1.0,
            )
            for lift in lifts
        ]
        assert all(e2 > e1 for e1, e2 in zip(energies, energies[1:]))

    def test_increases_monotonically_with_heatsink_load(self) -> None:
        loads = [0.0, 5.0, 15.0, 30.0, 45.0]
        energies = [
            estimate_tec_energy_kwh(
                thot=55.0,
                tcold=15.0,
                th_tec=30.0 + load,
                ambient_temp=30.0,
                dt_hours=1.0,
            )
            for load in loads
        ]
        assert all(e2 > e1 for e1, e2 in zip(energies, energies[1:]))

    def test_negative_thermal_gradients_are_clamped_at_zero(self) -> None:
        e_zero_grad = estimate_tec_energy_kwh(
            thot=20.0, tcold=20.0, th_tec=30.0, ambient_temp=30.0, dt_hours=1.0
        )
        e_neg_grad = estimate_tec_energy_kwh(
            thot=15.0, tcold=20.0, th_tec=25.0, ambient_temp=30.0, dt_hours=1.0
        )
        assert e_zero_grad > 0.0
        assert e_neg_grad == pytest.approx(e_zero_grad, rel=1e-9)

    @pytest.mark.parametrize("bad_dt", [-0.1, -1.0, float("nan"), float("inf")])
    def test_invalid_dt_hours_raises_value_error(self, bad_dt: float) -> None:
        with pytest.raises(ValueError):
            estimate_tec_energy_kwh(60.0, 12.0, 48.0, 29.0, dt_hours=bad_dt)

    def test_specific_energy_normal_and_zero_yield_guard(self) -> None:
        assert calc_specific_energy_kwh_per_l(0.6, 0.4) == pytest.approx(1.5)
        sec_zero = calc_specific_energy_kwh_per_l(0.5, 0.0)
        assert sec_zero == pytest.approx(0.5 / 1e-4)
        sec_tiny = calc_specific_energy_kwh_per_l(0.5, 1e-6)
        assert sec_tiny == pytest.approx(0.5 / 1e-4)

    @pytest.mark.parametrize("energy,yield_l", [(-0.1, 0.5), (0.5, -0.01), (float("nan"), 0.5)])
    def test_specific_energy_invalid_inputs_raise_value_error(
        self, energy: float, yield_l: float
    ) -> None:
        with pytest.raises(ValueError):
            calc_specific_energy_kwh_per_l(energy, yield_l)
