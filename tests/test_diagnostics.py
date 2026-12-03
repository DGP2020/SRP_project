"""Unit and behavioral tests for residual anomaly detection and RUL diagnostics."""

from __future__ import annotations

import math
import time
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

from src.diagnostics import (
    DiagnosticsEngine,
    PredictiveMaintenanceTracker,
    ResidualAnomalyDetector,
)
from src.schemas import DiagnosticReport, TelemetryPacket, TwinPrediction


def _make_packet(
    base: dict[str, Any],
    *,
    hour_offset: int = 0,
    **overrides: Any,
) -> TelemetryPacket:
    payload = dict(base)
    payload["timestamp"] = base["timestamp"] + timedelta(hours=hour_offset)
    payload.update(overrides)
    return TelemetryPacket(**payload)


def _make_prediction(
    predicted_yield_l: float = 0.42,
    *,
    condensation_active: bool = True,
    is_ood: bool = False,
) -> TwinPrediction:
    return TwinPrediction(
        predicted_yield_l=predicted_yield_l,
        psychrometric_max_l=max(predicted_yield_l * 2.0, 0.5),
        condensation_active=condensation_active,
        estimated_power_kw=0.45,
        estimated_energy_kwh=0.45,
        specific_energy_kwh_per_l=1.07 if predicted_yield_l > 0 else 0.0,
        shap_top_features={},
        is_ood=is_ood,
    )


class TestResidualAnomalyDetector:
    """Verify O(1) sliding-window residual z-score and physical fault rules."""

    def test_invalid_hyperparameters_raise_value_error(self) -> None:
        with pytest.raises(ValueError, match="window_size"):
            ResidualAnomalyDetector(window_size=1)
        with pytest.raises(ValueError, match="z_threshold"):
            ResidualAnomalyDetector(z_threshold=0.0)
        with pytest.raises(ValueError, match="min_baseline_samples"):
            ResidualAnomalyDetector(min_baseline_samples=0)

    def test_steady_normal_residuals_stay_normal_and_o1_window_bounded(
        self, sample_telemetry_data: dict[str, Any]
    ) -> None:
        detector = ResidualAnomalyDetector(window_size=30, z_threshold=3.0, thermal_runaway_c=75.0)
        # Small oscillatory noise around 0.0 (zero bias, ~0.01 std)
        noise_pattern = [0.008, -0.009, 0.005, -0.006, 0.011, -0.010, 0.004, -0.003]

        for tick in range(45):
            noise = noise_pattern[tick % len(noise_pattern)]
            packet = _make_packet(
                sample_telemetry_data,
                hour_offset=tick,
                actual_yield_l=0.42 + noise,
            )
            pred = _make_prediction(predicted_yield_l=0.42)
            result = detector.update(packet, pred)

            assert result.is_anomaly is False
            assert result.anomaly_reason == "Normal"
            assert result.residual_error == pytest.approx(noise, abs=1e-9)

        # Sliding window must stay bounded at maxlen=30 and track exact window stats in O(1)
        assert len(detector._window) == 30
        expected_mean = sum(detector._window) / 30.0
        expected_sq_mean = sum(x * x for x in detector._window) / 30.0
        assert detector._sum / 30.0 == pytest.approx(expected_mean, abs=1e-12)
        assert detector._sum_sq / 30.0 == pytest.approx(expected_sq_mean, abs=1e-12)

    @pytest.mark.parametrize(
        ("th_tec", "expected_anomaly"),
        [
            (75.0, False),
            (75.1, True),
            (84.5, True),
        ],
    )
    def test_heatsink_thermal_runaway_rule(
        self,
        sample_telemetry_data: dict[str, Any],
        th_tec: float,
        expected_anomaly: bool,
    ) -> None:
        detector = ResidualAnomalyDetector(window_size=30, z_threshold=3.0, thermal_runaway_c=75.0)
        packet = _make_packet(sample_telemetry_data, Th_TEC=th_tec)
        pred = _make_prediction(predicted_yield_l=0.42)

        result = detector.update(packet, pred)
        assert result.is_anomaly is expected_anomaly
        if expected_anomaly:
            assert "Heatsink thermal runaway" in result.anomaly_reason
        else:
            assert result.anomaly_reason == "Normal"

    @pytest.mark.parametrize(
        ("tevp", "dew_point", "th_tec", "ambient", "thot", "tcold", "expected_anomaly"),
        [
            # Running machine with sub-dewpoint margin preserved -> Normal
            (24.0, 25.2, 48.0, 29.5, 62.0, 12.0, False),
            # Running machine at exact dew point -> Sub-dewpoint margin lost
            (25.2, 25.2, 48.0, 29.5, 62.0, 12.0, True),
            # Running machine above dew point -> Sub-dewpoint margin lost
            (27.0, 25.2, 48.0, 29.5, 62.0, 12.0, True),
            # Active TEC cooling (Thot > Tcold + 1) even if Th_TEC == Ambient -> triggers
            (26.0, 25.2, 29.5, 29.5, 42.0, 26.0, True),
            # Idle machine (not heating heatsink and no TEC delta) -> Normal
            (28.0, 25.2, 29.5, 29.5, 29.5, 29.5, False),
        ],
    )
    def test_sub_dewpoint_margin_lost_rule(
        self,
        sample_telemetry_data: dict[str, Any],
        tevp: float,
        dew_point: float,
        th_tec: float,
        ambient: float,
        thot: float,
        tcold: float,
        expected_anomaly: bool,
    ) -> None:
        detector = ResidualAnomalyDetector()
        packet = _make_packet(
            sample_telemetry_data,
            Tevp=tevp,
            Dew_Point_Temp=dew_point,
            Th_TEC=th_tec,
            Ambient_Temp=ambient,
            Thot=thot,
            Tcold=tcold,
        )
        pred = _make_prediction(predicted_yield_l=0.42, condensation_active=not expected_anomaly)
        result = detector.update(packet, pred)

        assert result.is_anomaly is expected_anomaly
        if expected_anomaly:
            assert "Sub-dewpoint margin lost" in result.anomaly_reason
        else:
            assert result.anomaly_reason == "Normal"

    @pytest.mark.parametrize("spike_yield", [0.85, 0.02])
    def test_residual_spike_triggers_after_baseline_samples(
        self,
        sample_telemetry_data: dict[str, Any],
        spike_yield: float,
    ) -> None:
        detector = ResidualAnomalyDetector(window_size=30, z_threshold=3.0)
        pred = _make_prediction(predicted_yield_l=0.42)

        # Warm up 10 baseline ticks with small alternating noise
        for tick in range(10):
            noise = 0.01 if tick % 2 == 0 else -0.01
            packet = _make_packet(
                sample_telemetry_data,
                hour_offset=tick,
                actual_yield_l=0.42 + noise,
            )
            res = detector.update(packet, pred)
            assert res.is_anomaly is False

        spike_packet = _make_packet(
            sample_telemetry_data,
            hour_offset=10,
            actual_yield_l=spike_yield,
        )
        spike_res = detector.update(spike_packet, pred)
        assert spike_res.is_anomaly is True
        assert abs(spike_res.z_score) > 3.0
        assert "Yield residual spike" in spike_res.anomaly_reason

    def test_fewer_than_min_baseline_samples_does_not_false_spike(
        self, sample_telemetry_data: dict[str, Any]
    ) -> None:
        detector = ResidualAnomalyDetector(window_size=30, z_threshold=3.0)
        pred = _make_prediction(predicted_yield_l=0.42)

        for tick in range(4):
            packet = _make_packet(
                sample_telemetry_data,
                hour_offset=tick,
                actual_yield_l=0.80 if tick == 3 else 0.42,
            )
            res = detector.update(packet, pred)
            assert res.z_score == 0.0
            assert res.is_anomaly is False

    def test_none_actual_yield_defaults_residual_safely_and_runs_thermal_rules(
        self, sample_telemetry_data: dict[str, Any]
    ) -> None:
        detector = ResidualAnomalyDetector(thermal_runaway_c=75.0)
        pred = _make_prediction(predicted_yield_l=0.42)

        normal_pkt = _make_packet(sample_telemetry_data, actual_yield_l=None)
        normal_res = detector.update(normal_pkt, pred)
        assert normal_res.residual_error == 0.0
        assert normal_res.z_score == 0.0
        assert normal_res.is_anomaly is False
        assert normal_res.anomaly_reason == "Normal"
        assert len(detector._window) == 0

        hot_pkt = _make_packet(sample_telemetry_data, actual_yield_l=None, Th_TEC=81.0)
        hot_res = detector.update(hot_pkt, pred)
        assert hot_res.residual_error == 0.0
        assert hot_res.is_anomaly is True
        assert "Heatsink thermal runaway" in hot_res.anomaly_reason

    def test_reset_clears_detector_state(self, sample_telemetry_data: dict[str, Any]) -> None:
        detector = ResidualAnomalyDetector()
        pred = _make_prediction(predicted_yield_l=0.42)
        for tick in range(8):
            detector.update(
                _make_packet(sample_telemetry_data, hour_offset=tick, actual_yield_l=0.42),
                pred,
            )
        assert len(detector._window) == 8

        detector.reset()
        assert len(detector._window) == 0
        assert detector._sum == 0.0
        assert detector._sum_sq == 0.0


class TestPredictiveMaintenanceTracker:
    """Verify thermal-resistance EMA, health index, RUL bounds, and alert triggers."""

    def test_invalid_parameters_raise_value_error(self) -> None:
        with pytest.raises(ValueError, match="alpha"):
            PredictiveMaintenanceTracker(alpha=0.0)
        with pytest.raises(ValueError, match="alpha"):
            PredictiveMaintenanceTracker(alpha=1.5)
        with pytest.raises(ValueError, match="slope_window"):
            PredictiveMaintenanceTracker(slope_window=1)
        with pytest.raises(ValueError, match="r_th_critical"):
            PredictiveMaintenanceTracker(r_th_baseline=0.5, r_th_critical=0.5)

    def test_r_th_formula_denominator_guard_and_ema_smoothing(
        self, sample_telemetry_data: dict[str, Any]
    ) -> None:
        tracker = PredictiveMaintenanceTracker(alpha=0.2, r_th_baseline=0.37, r_th_critical=0.87)

        pkt0 = _make_packet(
            sample_telemetry_data,
            hour_offset=0,
            Th_TEC=48.0,
            Ambient_Temp=29.5,
            Thot=62.0,
            Tcold=12.0,
        )
        s0 = tracker.update(pkt0)
        expected_r0 = (48.0 - 29.5) / 50.0  # 0.37
        assert s0.r_th == pytest.approx(expected_r0, abs=1e-9)
        assert s0.r_th_ema == pytest.approx(expected_r0, abs=1e-9)
        assert s0.health_index == pytest.approx(100.0, abs=1e-6)

        # Next tick with small Thot - Tcold (< 1.0) tests max(..., 1.0) denominator guard
        pkt1 = _make_packet(
            sample_telemetry_data,
            hour_offset=1,
            Th_TEC=35.0,
            Ambient_Temp=30.0,
            Thot=30.2,
            Tcold=30.0,
        )
        s1 = tracker.update(pkt1)
        expected_r1 = (35.0 - 30.0) / 1.0  # 5.0
        expected_ema1 = 0.2 * expected_r1 + 0.8 * expected_r0
        assert s1.r_th == pytest.approx(expected_r1, abs=1e-9)
        assert s1.r_th_ema == pytest.approx(expected_ema1, abs=1e-9)

    def test_gradual_heatsink_fouling_degrades_health_and_triggers_alert(
        self, sample_telemetry_data: dict[str, Any]
    ) -> None:
        tracker = PredictiveMaintenanceTracker(
            alpha=0.2,
            r_th_baseline=None,
            r_th_critical=None,
            slope_window=15,
        )

        health_history: list[float] = []
        rul_history: list[float] = []
        alert_ticks: list[int] = []

        # Simulate gradual fouling: Th_TEC rises +0.9 C/hour over 45 hours
        for hour in range(45):
            pkt = _make_packet(
                sample_telemetry_data,
                hour_offset=hour,
                Th_TEC=48.0 + 0.9 * hour,
                Ambient_Temp=29.5,
                Thot=62.0,
                Tcold=12.0,
            )
            status = tracker.update(pkt)
            health_history.append(status.health_index)
            rul_history.append(status.rul_hours_estimate)
            if status.maintenance_alert:
                alert_ticks.append(hour)

        assert health_history[0] == pytest.approx(100.0, abs=1e-6)
        assert health_history[-1] < 30.0
        assert health_history[-1] >= 0.0
        # Strictly non-increasing health under monotonic fouling
        assert all(
            health_history[i + 1] <= health_history[i] + 1e-9
            for i in range(len(health_history) - 1)
        )
        # RUL decreases once drift establishes and ends below 24h
        assert rul_history[-1] < rul_history[2]
        assert rul_history[-1] < 24.0
        assert len(alert_ticks) > 0

    def test_maintenance_alert_threshold_conditions(
        self, sample_telemetry_data: dict[str, Any]
    ) -> None:
        # Case A: health_index < 30 triggers alert even with flat/slow slope (RUL large)
        tracker_health = PredictiveMaintenanceTracker(
            alpha=1.0,
            r_th_baseline=0.30,
            r_th_critical=0.80,
            slope_window=15,
        )
        # r_th = (57.0 - 29.5) / 50 = 0.55 -> health = 50% (no alert)
        s_ok = tracker_health.update(
            _make_packet(sample_telemetry_data, hour_offset=0, Th_TEC=57.0)
        )
        assert s_ok.health_index == pytest.approx(50.0, abs=1e-6)
        assert s_ok.maintenance_alert is False

        # Jump to r_th = 0.67 -> health = 26% (< 30%) -> alert True even if RUL >= 24
        tracker_health_low = PredictiveMaintenanceTracker(
            alpha=1.0,
            r_th_baseline=0.30,
            r_th_critical=0.80,
            slope_window=15,
        )
        s_low = tracker_health_low.update(
            _make_packet(sample_telemetry_data, hour_offset=0, Th_TEC=63.0)
        )
        # r_th = (63.0 - 29.5)/50 = 0.67 -> (0.80 - 0.67)/(0.80 - 0.30)*100 = 26.0
        assert s_low.health_index == pytest.approx(26.0, abs=1e-6)
        assert s_low.maintenance_alert is True

        # Case B: health >= 30 but fast slope pushes RUL < 24h -> alert True
        tracker_fast = PredictiveMaintenanceTracker(
            alpha=0.5,
            r_th_baseline=0.37,
            r_th_critical=0.87,
            slope_window=15,
        )
        statuses = [
            tracker_fast.update(
                _make_packet(sample_telemetry_data, hour_offset=h, Th_TEC=48.0 + 2.5 * h)
            )
            for h in range(5)
        ]
        # At hour 4, Th_TEC=58 -> r_th=0.57, r_th_ema < 0.57 -> health > 60%, yet RUL < 24h
        last = statuses[-1]
        assert last.health_index > 30.0
        assert last.rul_hours_estimate < 24.0
        assert last.maintenance_alert is True

    def test_zero_or_negative_slope_keeps_rul_finite_and_bounded(
        self, sample_telemetry_data: dict[str, Any]
    ) -> None:
        tracker = PredictiveMaintenanceTracker(alpha=0.2, slope_window=15)

        # Steady healthy operation (slope == 0)
        for hour in range(10):
            s = tracker.update(
                _make_packet(sample_telemetry_data, hour_offset=hour, Th_TEC=48.0)
            )
            assert math.isfinite(s.rul_hours_estimate)
            assert 0.0 < s.rul_hours_estimate <= 10_000.0
            assert s.maintenance_alert is False

        # Improving/cooling heatsink (negative slope)
        for hour in range(10, 20):
            s = tracker.update(
                _make_packet(
                    sample_telemetry_data,
                    hour_offset=hour,
                    Th_TEC=max(35.0, 48.0 - 0.5 * (hour - 10)),
                )
            )
            assert math.isfinite(s.rul_hours_estimate)
            assert 0.0 < s.rul_hours_estimate <= 10_000.0
            assert s.maintenance_alert is False

    def test_duplicate_timestamps_fallback_dt_without_crash(
        self, sample_telemetry_data: dict[str, Any]
    ) -> None:
        tracker = PredictiveMaintenanceTracker()
        for step in range(6):
            # Intentionally same timestamp on every tick
            pkt = _make_packet(sample_telemetry_data, hour_offset=0, Th_TEC=48.0 + step)
            s = tracker.update(pkt)
            assert math.isfinite(s.rul_hours_estimate)
            assert 0.0 <= s.health_index <= 100.0

    def test_reset_restores_initial_state(self, sample_telemetry_data: dict[str, Any]) -> None:
        tracker = PredictiveMaintenanceTracker(alpha=0.2)
        for hour in range(15):
            tracker.update(_make_packet(sample_telemetry_data, hour_offset=hour, Th_TEC=50.0 + hour))

        tracker.reset()
        s_fresh = tracker.update(_make_packet(sample_telemetry_data, hour_offset=0, Th_TEC=48.0))
        assert s_fresh.health_index == pytest.approx(100.0, abs=1e-6)
        assert s_fresh.maintenance_alert is False


class TestDiagnosticsEngine:
    """Verify end-to-end DiagnosticsEngine contract and OOD surfacing."""

    def test_evaluate_returns_valid_diagnostic_report(
        self, sample_telemetry_data: dict[str, Any]
    ) -> None:
        engine = DiagnosticsEngine()
        packet = _make_packet(sample_telemetry_data)
        pred = _make_prediction(predicted_yield_l=0.41, is_ood=False)

        report = engine.evaluate(packet, pred)
        assert isinstance(report, DiagnosticReport)
        assert 0.0 <= report.health_index <= 100.0
        assert report.residual_error == pytest.approx(0.01, abs=1e-9)
        assert report.is_anomaly is False
        assert report.anomaly_reason == "Normal"
        assert math.isfinite(report.rul_hours_estimate)

    def test_evaluate_surfaces_ood_note_when_prediction_is_ood(
        self, sample_telemetry_data: dict[str, Any]
    ) -> None:
        engine = DiagnosticsEngine()
        packet = _make_packet(sample_telemetry_data)

        ood_normal_pred = _make_prediction(predicted_yield_l=0.42, is_ood=True)
        report_normal = engine.evaluate(packet, ood_normal_pred)
        assert "OOD" in report_normal.anomaly_reason
        assert report_normal.is_anomaly is False

        # When both an anomaly and OOD occur, both must be reflected
        hot_packet = _make_packet(sample_telemetry_data, hour_offset=1, Th_TEC=82.0)
        report_hot = engine.evaluate(hot_packet, ood_normal_pred)
        assert report_hot.is_anomaly is True
        assert "Heatsink thermal runaway" in report_hot.anomaly_reason
        assert "OOD" in report_hot.anomaly_reason

    def test_engine_reset_and_hot_path_throughput(
        self, sample_telemetry_data: dict[str, Any]
    ) -> None:
        engine = DiagnosticsEngine()
        pred = _make_prediction(predicted_yield_l=0.42)

        t0 = time.perf_counter()
        for tick in range(500):
            pkt = _make_packet(sample_telemetry_data, hour_offset=tick, actual_yield_l=0.42)
            report = engine.evaluate(pkt, pred)
            assert 0.0 <= report.health_index <= 100.0
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        # Diagnostics should be negligible on hot path (< 1 ms/tick)
        assert elapsed_ms < 500.0

        engine.reset()
        assert len(engine.anomaly_detector._window) == 0
        assert engine.maintenance_tracker._r_th_ema is None
