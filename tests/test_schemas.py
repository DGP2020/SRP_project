"""Tests for canonical feature contracts and Pydantic v2 schemas (src/schemas.py)."""

from datetime import datetime, timezone

import numpy as np
import pytest
from pydantic import ValidationError

from src.schemas import (
    CANONICAL_FEATURES,
    CONTEXT_COLUMN_ALIASES,
    ControlSetpoint,
    DiagnosticReport,
    EconomicReport,
    SeasonalProfileRow,
    TelemetryPacket,
    TwinPrediction,
)


def test_canonical_features_count_and_exact_order() -> None:
    expected = (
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
    assert len(CANONICAL_FEATURES) == 13
    assert CANONICAL_FEATURES == expected


def test_context_column_aliases_mapping() -> None:
    expected_aliases = {
        "Solar Hours": "Solar_Hours",
        "Solar Radiation": "Solar_Radiation",
        "Ambient Temperature": "Ambient_Temp",
        "Relative Humidity": "Relative_Humidity",
        "Wind Speed": "Wind_Speed",
        "Absolute Pressure": "Absolute_Pressure",
        "Dew Point Temperature": "Dew_Point_Temp",
    }
    for alias, canonical in expected_aliases.items():
        assert CONTEXT_COLUMN_ALIASES[alias] == canonical
        assert canonical in CANONICAL_FEATURES


def test_telemetry_packet_valid_and_to_feature_array(
    sample_telemetry_data: dict,
) -> None:
    packet = TelemetryPacket(**sample_telemetry_data)
    arr = packet.to_feature_array()

    assert isinstance(arr, np.ndarray)
    assert arr.dtype == np.float32
    assert arr.shape == (13,)

    expected_values = np.array(
        [float(sample_telemetry_data[col]) for col in CANONICAL_FEATURES],
        dtype=np.float32,
    )
    np.testing.assert_allclose(arr, expected_values, rtol=1e-6)


def test_telemetry_packet_defaults(sample_telemetry_data: dict) -> None:
    data = dict(sample_telemetry_data)
    data.pop("actual_yield_l")
    data.pop("fault_mode")
    packet = TelemetryPacket(**data)

    assert packet.actual_yield_l is None
    assert packet.fault_mode == "normal"


@pytest.mark.parametrize(
    "field,invalid_value",
    [
        ("Relative_Humidity", -0.1),
        ("Relative_Humidity", 100.1),
        ("Month", 0),
        ("Month", 13),
        ("Day", 0),
        ("Day", 32),
        ("Solar_Hours", -0.5),
        ("Solar_Hours", 24.1),
        ("Solar_Radiation", -1.0),
        ("Wind_Speed", -0.01),
        ("Absolute_Pressure", 0.0),
        ("Absolute_Pressure", -101.3),
        ("fault_mode", "compressor_explosion"),
    ],
)
def test_telemetry_packet_physical_bounds_rejection(
    sample_telemetry_data: dict,
    field: str,
    invalid_value: object,
) -> None:
    bad_data = dict(sample_telemetry_data)
    bad_data[field] = invalid_value
    with pytest.raises(ValidationError):
        TelemetryPacket(**bad_data)


@pytest.mark.parametrize(
    "field,boundary_value",
    [
        ("Relative_Humidity", 0.0),
        ("Relative_Humidity", 100.0),
        ("Month", 1),
        ("Month", 12),
        ("Day", 1),
        ("Day", 31),
        ("Solar_Hours", 0.0),
        ("Solar_Hours", 24.0),
        ("Solar_Radiation", 0.0),
        ("Wind_Speed", 0.0),
        ("Absolute_Pressure", 0.01),
        ("fault_mode", "heatsink_fouling"),
        ("fault_mode", "tec_degradation"),
    ],
)
def test_telemetry_packet_boundary_values_accepted(
    sample_telemetry_data: dict,
    field: str,
    boundary_value: object,
) -> None:
    good_data = dict(sample_telemetry_data)
    good_data[field] = boundary_value
    packet = TelemetryPacket(**good_data)
    assert getattr(packet, field) == boundary_value


def test_twin_prediction_schema_and_defaults() -> None:
    pred = TwinPrediction(
        predicted_yield_l=0.45,
        psychrometric_max_l=0.80,
        condensation_active=True,
        estimated_power_kw=0.32,
        estimated_energy_kwh=0.32,
        specific_energy_kwh_per_l=0.711,
    )
    assert pred.shap_top_features == {}
    assert pred.yield_ci_lower is None
    assert pred.yield_ci_upper is None
    assert pred.is_ood is False

    pred_with_shap = TwinPrediction(
        predicted_yield_l=0.0,
        psychrometric_max_l=0.0,
        condensation_active=False,
        estimated_power_kw=0.15,
        estimated_energy_kwh=0.15,
        specific_energy_kwh_per_l=1500.0,
        shap_top_features={"Dew_Point_Temp": 0.12, "Relative_Humidity": 0.08},
        yield_ci_lower=0.0,
        yield_ci_upper=0.05,
        is_ood=True,
    )
    assert pred_with_shap.condensation_active is False
    assert pred_with_shap.is_ood is True
    assert "Dew_Point_Temp" in pred_with_shap.shap_top_features


def test_diagnostic_report_bounds() -> None:
    report = DiagnosticReport(
        residual_error=0.05,
        z_score=1.2,
        is_anomaly=False,
        anomaly_reason="Nominal",
        health_index=94.5,
        rul_hours_estimate=320.0,
        maintenance_alert=False,
    )
    assert 0.0 <= report.health_index <= 100.0

    with pytest.raises(ValidationError):
        DiagnosticReport(
            residual_error=0.5,
            z_score=4.0,
            is_anomaly=True,
            anomaly_reason="Out of range",
            health_index=105.0,
            rul_hours_estimate=0.0,
            maintenance_alert=True,
        )

    with pytest.raises(ValidationError):
        DiagnosticReport(
            residual_error=0.5,
            z_score=4.0,
            is_anomaly=True,
            anomaly_reason="Out of range",
            health_index=-1.0,
            rul_hours_estimate=0.0,
            maintenance_alert=True,
        )


def test_control_setpoint_schema() -> None:
    sp = ControlSetpoint(
        recommended_tevp=11.5,
        recommended_tcold=9.0,
        expected_yield_l=0.52,
        expected_kwh_per_l=0.61,
        baseline_kwh_per_l=0.78,
        estimated_savings_pct=21.79,
        optimization_converged=True,
    )
    assert sp.solve_time_ms == 0.0
    assert sp.optimization_converged is True


def test_economic_report_schema() -> None:
    econ = EconomicReport(
        yield_l=10.0,
        energy_kwh=6.5,
        litres_per_kwh=1.538,
        tariff_category="KSEB Domestic LT-I (251-300 kWh)",
        unit_rate_inr_per_kwh=6.4,
        cost_per_litre_inr=4.16,
        bottled_water_benchmark_inr=20.0,
        tanker_water_benchmark_inr=1.5,
        is_cheaper_than_bottled=True,
        is_cheaper_than_tanker=False,
    )
    assert econ.cost_per_litre_inr == 4.16

    econ_zero_yield = EconomicReport(
        yield_l=0.0,
        energy_kwh=0.2,
        litres_per_kwh=0.0,
        tariff_category="KSEB Domestic LT-I",
        unit_rate_inr_per_kwh=6.4,
        cost_per_litre_inr=None,
        bottled_water_benchmark_inr=20.0,
        tanker_water_benchmark_inr=1.5,
        is_cheaper_than_bottled=False,
        is_cheaper_than_tanker=False,
    )
    assert econ_zero_yield.cost_per_litre_inr is None


def test_seasonal_profile_row_schema() -> None:
    row = SeasonalProfileRow(
        month=7,
        month_name="July",
        season="Southwest Monsoon",
        ambient_temp_c=27.0,
        relative_humidity_pct=88.0,
        dew_point_c=24.8,
        expected_yield_l_per_day=8.4,
        energy_kwh_per_day=4.2,
        litres_per_kwh=2.0,
        cost_per_litre_inr=3.2,
        is_ood=False,
    )
    assert row.month == 7

    with pytest.raises(ValidationError):
        SeasonalProfileRow(
            month=13,
            month_name="Invalid",
            season="None",
            ambient_temp_c=27.0,
            relative_humidity_pct=88.0,
            dew_point_c=24.8,
            expected_yield_l_per_day=0.0,
            energy_kwh_per_day=0.0,
            litres_per_kwh=0.0,
            cost_per_litre_inr=None,
            is_ood=True,
        )
