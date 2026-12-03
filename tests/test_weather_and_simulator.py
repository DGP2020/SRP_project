"""Failing-first unit and behavioral tests for OpenMeteoClient and SIL VirtualAWGPlant."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import numpy as np
import pytest

from src.optimizer import ThermalCouplingModel
from src.physics import apply_condensation_gate, calc_dew_point, calc_psychrometric_max_yield_l
from src.schemas import ControlSetpoint, TelemetryPacket
from src.simulator import VirtualAWGPlant
from src.weather_client import OpenMeteoClient


def _sample_open_meteo_payload(n_hours: int = 24) -> dict:
    """Build a valid Open-Meteo hourly forecast payload for Kollam."""
    times = [f"2026-06-15T{hour:02d}:00" for hour in range(n_hours)]
    temps = [27.0 + 3.0 * np.sin(np.pi * max(0.0, min(1.0, (h - 6) / 12.0))) for h in range(n_hours)]
    rhs = [84.0 - 8.0 * np.sin(np.pi * max(0.0, min(1.0, (h - 6) / 12.0))) for h in range(n_hours)]
    winds = [2.2 + 0.5 * (h % 3) for h in range(n_hours)]
    rads = [620.0 * max(0.0, np.sin(np.pi * max(0.0, min(1.0, (h - 6) / 12.0)))) for h in range(n_hours)]
    pressures_hpa = [1011.0 + 0.5 * np.cos(h / 4.0) for h in range(n_hours)]
    dew_points = [calc_dew_point(t, rh) for t, rh in zip(temps, rhs, strict=True)]
    return {
        "latitude": 8.8932,
        "longitude": 76.6141,
        "hourly": {
            "time": times,
            "temperature_2m": [round(float(x), 2) for x in temps],
            "relative_humidity_2m": [round(float(x), 2) for x in rhs],
            "wind_speed_10m": [round(float(x), 2) for x in winds],
            "shortwave_radiation": [round(float(x), 2) for x in rads],
            "surface_pressure": [round(float(x), 2) for x in pressures_hpa],
            "dew_point_2m": [round(float(x), 2) for x in dew_points],
        },
    }


def test_weather_client_does_not_import_httpx_at_module_load() -> None:
    """Verify httpx is lazily imported inside fetch_hourly_forecast, not at module load."""
    code = (
        "import sys; import src.weather_client; "
        "assert 'httpx' not in sys.modules, 'httpx imported eagerly!'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_open_meteo_client_parses_response_converts_pressure_and_writes_cache(
    tmp_path: Path,
) -> None:
    """Verify Open-Meteo JSON parsing, hPa->kPa conversion, and atomic cache write."""
    cache_file = tmp_path / "cache" / "kollam_weather.json"
    payload = _sample_open_meteo_payload(n_hours=6)

    mock_response = MagicMock()
    mock_response.json.return_value = payload
    mock_response.raise_for_status.return_value = None

    mock_http_client = MagicMock()
    mock_http_client.get.return_value = mock_response
    mock_cm = MagicMock()
    mock_cm.__enter__.return_value = mock_http_client
    mock_cm.__exit__.return_value = False

    client = OpenMeteoClient(latitude=8.8932, longitude=76.6141, cache_path=cache_file)
    with patch("httpx.Client", return_value=mock_cm) as mock_client_cls:
        records = client.fetch_hourly_forecast()

    mock_client_cls.assert_called_once()
    mock_http_client.get.assert_called_once()
    assert len(records) == 6
    assert cache_file.exists()

    first = records[0]
    assert first["Ambient_Temp"] == pytest.approx(payload["hourly"]["temperature_2m"][0])
    assert first["Relative_Humidity"] == pytest.approx(payload["hourly"]["relative_humidity_2m"][0])
    assert first["Wind_Speed"] == pytest.approx(payload["hourly"]["wind_speed_10m"][0])
    assert first["Solar_Radiation"] == pytest.approx(payload["hourly"]["shortwave_radiation"][0])
    assert first["Absolute_Pressure"] == pytest.approx(
        payload["hourly"]["surface_pressure"][0] * 0.1
    )
    assert first["Dew_Point_Temp"] == pytest.approx(payload["hourly"]["dew_point_2m"][0])
    assert isinstance(first["timestamp"], datetime)
    assert first["Month"] == 6
    assert first["Day"] == 15

    saved = json.loads(cache_file.read_text(encoding="utf-8"))
    assert "hourly" in saved
    assert len(saved["hourly"]["time"]) == 6


@pytest.mark.parametrize(
    "exc_factory",
    [
        lambda: httpx.ConnectError("offline"),
        lambda: httpx.TimeoutException("timed out"),
    ],
)
def test_open_meteo_client_falls_back_to_cache_on_network_errors(
    tmp_path: Path,
    exc_factory,
) -> None:
    """Verify graceful offline fallback to local cache on ConnectError and TimeoutException."""
    cache_file = tmp_path / "kollam_cache.json"
    payload = _sample_open_meteo_payload(n_hours=4)
    cache_file.write_text(json.dumps(payload), encoding="utf-8")

    mock_http_client = MagicMock()
    mock_http_client.get.side_effect = exc_factory()
    mock_cm = MagicMock()
    mock_cm.__enter__.return_value = mock_http_client
    mock_cm.__exit__.return_value = False

    client = OpenMeteoClient(latitude=8.8932, longitude=76.6141, cache_path=cache_file)
    with patch("httpx.Client", return_value=mock_cm):
        records = client.fetch_hourly_forecast()

    assert len(records) == 4
    assert records[0]["Absolute_Pressure"] == pytest.approx(
        payload["hourly"]["surface_pressure"][0] * 0.1
    )


def test_open_meteo_client_raises_when_offline_and_cache_missing(tmp_path: Path) -> None:
    """Verify explicit FileNotFoundError when network fails and no cache exists."""
    missing_cache = tmp_path / "does_not_exist.json"
    mock_http_client = MagicMock()
    mock_http_client.get.side_effect = httpx.ConnectError("offline")
    mock_cm = MagicMock()
    mock_cm.__enter__.return_value = mock_http_client
    mock_cm.__exit__.return_value = False

    client = OpenMeteoClient(cache_path=missing_cache)
    with patch("httpx.Client", return_value=mock_cm):
        with pytest.raises(FileNotFoundError):
            client.fetch_hourly_forecast()


def test_default_seeded_open_meteo_cache_exists_and_loads_offline() -> None:
    """Verify data/processed/open_meteo_cache.json exists and loads cleanly offline."""
    default_cache = Path("data/processed/open_meteo_cache.json")
    assert default_cache.exists(), "Seeded Kollam weather cache must exist"

    mock_http_client = MagicMock()
    mock_http_client.get.side_effect = httpx.ConnectError("offline")
    mock_cm = MagicMock()
    mock_cm.__enter__.return_value = mock_http_client
    mock_cm.__exit__.return_value = False

    client = OpenMeteoClient(latitude=8.8932, longitude=76.6141, cache_path=default_cache)
    with patch("httpx.Client", return_value=mock_cm):
        records = client.fetch_hourly_forecast()

    assert len(records) >= 24
    for rec in records:
        assert 95.0 <= rec["Absolute_Pressure"] <= 105.0
        assert 0.0 <= rec["Relative_Humidity"] <= 100.0
        assert rec["Dew_Point_Temp"] <= rec["Ambient_Temp"]


def test_simulator_docstrings_explicitly_document_sil_emulator() -> None:
    """Verify VirtualAWGPlant is explicitly documented as a SIL emulator, not physical hardware."""
    import src.simulator as sim_mod

    mod_doc = (sim_mod.__doc__ or "").lower()
    cls_doc = (VirtualAWGPlant.__doc__ or "").lower()
    assert "software-in-the-loop" in mod_doc or "sil" in mod_doc
    assert "software-in-the-loop" in cls_doc or "sil" in cls_doc
    assert "not physical" in mod_doc or "not physical" in cls_doc


def test_virtual_plant_replays_parquet_100_ticks() -> None:
    """Replay data/processed/test_stream.parquet for 100 consecutive ticks cleanly."""
    plant = VirtualAWGPlant(stream_path=Path("data/processed/test_stream.parquet"), seed=42)
    packets = [plant.step() for _ in range(100)]

    assert len(packets) == 100
    assert all(isinstance(p, TelemetryPacket) for p in packets)
    assert all(p.actual_yield_l is not None and p.actual_yield_l >= 0.0 for p in packets)
    assert all(0.0 <= p.Relative_Humidity <= 100.0 for p in packets)
    assert packets[-1].timestamp > packets[0].timestamp


def test_virtual_plant_replays_weather_records_100_ticks() -> None:
    """Replay weather-driven 24h hourly records for 100 consecutive ticks with wrapping."""
    client = OpenMeteoClient(cache_path=Path("data/processed/open_meteo_cache.json"))
    weather_records = client.load_cache()

    plant = VirtualAWGPlant(stream_path=None, weather_records=weather_records, seed=7)
    packets = [plant.step() for _ in range(100)]

    assert len(packets) == 100
    assert all(isinstance(p, TelemetryPacket) for p in packets)
    assert all(p.actual_yield_l is not None and p.actual_yield_l >= 0.0 for p in packets)
    assert all(packets[i + 1].timestamp > packets[i].timestamp for i in range(99))


def test_virtual_plant_reproducible_gaussian_noise_and_rh_clamping() -> None:
    """Verify seed reproducibility and N(0, 0.15C) / N(0, 1.0%) clamped noise statistics."""
    p1 = VirtualAWGPlant(stream_path=Path("data/processed/test_stream.parquet"), seed=123)
    p2 = VirtualAWGPlant(stream_path=Path("data/processed/test_stream.parquet"), seed=123)
    p3 = VirtualAWGPlant(stream_path=Path("data/processed/test_stream.parquet"), seed=999)
    p_clean = VirtualAWGPlant(
        stream_path=Path("data/processed/test_stream.parquet"),
        seed=123,
        temp_noise_std=0.0,
        rh_noise_std=0.0,
    )

    pkts1 = [p1.step() for _ in range(150)]
    pkts2 = [p2.step() for _ in range(150)]
    pkts3 = [p3.step() for _ in range(150)]
    pkts_clean = [p_clean.step() for _ in range(150)]

    assert [p.model_dump() for p in pkts1] == [p.model_dump() for p in pkts2]
    assert [p.Tevp for p in pkts1] != [p.Tevp for p in pkts3]

    tevp_diffs = np.array([a.Tevp - b.Tevp for a, b in zip(pkts1, pkts_clean, strict=True)])
    amb_diffs = np.array(
        [a.Ambient_Temp - b.Ambient_Temp for a, b in zip(pkts1, pkts_clean, strict=True)]
    )
    rh_diffs = np.array(
        [a.Relative_Humidity - b.Relative_Humidity for a, b in zip(pkts1, pkts_clean, strict=True)]
    )

    assert 0.08 < float(np.std(tevp_diffs)) < 0.25
    assert 0.08 < float(np.std(amb_diffs)) < 0.25
    assert 0.5 < float(np.std(rh_diffs)) < 1.6
    assert all(0.0 <= p.Relative_Humidity <= 100.0 for p in pkts1)


def test_virtual_plant_heatsink_fouling_adds_progressive_0_3c_per_tick() -> None:
    """fault_mode='heatsink_fouling' adds +0.3C/tick to Thot and Th_TEC relative to baseline."""
    baseline = VirtualAWGPlant(
        stream_path=Path("data/processed/test_stream.parquet"),
        fault_mode="normal",
        seed=42,
    )
    fouled = VirtualAWGPlant(
        stream_path=Path("data/processed/test_stream.parquet"),
        fault_mode="heatsink_fouling",
        seed=42,
    )

    for tick_idx in range(1, 16):
        b_pkt = baseline.step()
        f_pkt = fouled.step()
        expected_delta = 0.3 * tick_idx
        assert f_pkt.fault_mode == "heatsink_fouling"
        assert f_pkt.Thot - b_pkt.Thot == pytest.approx(expected_delta, abs=1e-6)
        assert f_pkt.Th_TEC - b_pkt.Th_TEC == pytest.approx(expected_delta, abs=1e-6)

    fouled.clean_heatsink()
    b_after = baseline.step()
    f_after = fouled.step()
    assert f_after.fault_mode == "normal"
    assert f_after.Thot == pytest.approx(b_after.Thot, abs=1e-6)
    assert f_after.Th_TEC == pytest.approx(b_after.Th_TEC, abs=1e-6)


def test_virtual_plant_tec_degradation_drifts_tevp_monotonically_to_dew_point() -> None:
    """fault_mode='tec_degradation' shrinks cooling capacity so Tevp drifts toward Dew_Point."""
    weather = [
        {
            "timestamp": datetime(2026, 6, 15, h % 24, 0, tzinfo=timezone.utc),
            "Month": 6,
            "Day": 15,
            "Solar_Hours": float(h % 24),
            "Solar_Radiation": 400.0,
            "Ambient_Temp": 29.0,
            "Relative_Humidity": 80.0,
            "Wind_Speed": 2.5,
            "Absolute_Pressure": 101.1,
            "Dew_Point_Temp": calc_dew_point(29.0, 80.0),
        }
        for h in range(40)
    ]

    plant = VirtualAWGPlant(
        stream_path=None,
        weather_records=weather,
        fault_mode="tec_degradation",
        seed=42,
        temp_noise_std=0.0,
        rh_noise_std=0.0,
    )

    tevps = []
    yields = []
    dew_points = []
    for _ in range(30):
        pkt = plant.step()
        tevps.append(pkt.Tevp)
        yields.append(pkt.actual_yield_l)
        dew_points.append(pkt.Dew_Point_Temp)
        assert pkt.fault_mode == "tec_degradation"

    # Monotonic non-decreasing drift upward toward Dew_Point_Temp
    assert all(tevps[i + 1] >= tevps[i] - 1e-9 for i in range(len(tevps) - 1))
    assert tevps[-1] > tevps[0]
    assert tevps[-1] <= dew_points[-1] + 1e-6
    assert yields[-1] < yields[0]


def test_virtual_plant_apply_setpoint_updates_next_tick_and_coupled_physics() -> None:
    """apply_setpoint(ControlSetpoint) updates Tevp/Tcold next tick and recalculates Thot/Th_TEC/yield."""
    weather = [
        {
            "timestamp": datetime(2026, 6, 15, 12, 0, tzinfo=timezone.utc),
            "Month": 6,
            "Day": 15,
            "Solar_Hours": 12.0,
            "Solar_Radiation": 600.0,
            "Ambient_Temp": 30.0,
            "Relative_Humidity": 80.0,
            "Wind_Speed": 2.0,
            "Absolute_Pressure": 101.1,
            "Dew_Point_Temp": calc_dew_point(30.0, 80.0),
        },
        {
            "timestamp": datetime(2026, 6, 15, 13, 0, tzinfo=timezone.utc),
            "Month": 6,
            "Day": 15,
            "Solar_Hours": 13.0,
            "Solar_Radiation": 600.0,
            "Ambient_Temp": 30.0,
            "Relative_Humidity": 80.0,
            "Wind_Speed": 2.0,
            "Absolute_Pressure": 101.1,
            "Dew_Point_Temp": calc_dew_point(30.0, 80.0),
        },
        {
            "timestamp": datetime(2026, 6, 15, 14, 0, tzinfo=timezone.utc),
            "Month": 6,
            "Day": 15,
            "Solar_Hours": 14.0,
            "Solar_Radiation": 600.0,
            "Ambient_Temp": 30.0,
            "Relative_Humidity": 80.0,
            "Wind_Speed": 2.0,
            "Absolute_Pressure": 101.1,
            "Dew_Point_Temp": calc_dew_point(30.0, 80.0),
        },
    ]
    coupling = ThermalCouplingModel()
    plant = VirtualAWGPlant(
        stream_path=None,
        weather_records=weather,
        seed=42,
        temp_noise_std=0.0,
        rh_noise_std=0.0,
        coupling_model=coupling,
    )

    _ = plant.step()

    # 1) Actuate an optimal sub-dewpoint setpoint
    setpoint_cold = ControlSetpoint(
        recommended_tevp=11.0,
        recommended_tcold=8.5,
        expected_yield_l=0.45,
        expected_kwh_per_l=0.70,
        baseline_kwh_per_l=0.90,
        estimated_savings_pct=22.2,
        optimization_converged=True,
        solve_time_ms=25.0,
    )
    plant.apply_setpoint(setpoint_cold)
    pkt_cold = plant.step()

    expected_thot = coupling.estimate_thot(tcold=8.5, ambient_temp=30.0)
    expected_th_tec = coupling.estimate_th_tec(
        thot=expected_thot,
        wind_speed=2.0,
        fouling_offset=0.0,
        ambient_temp=30.0,
    )
    max_psychro = calc_psychrometric_max_yield_l(30.0, 80.0, 11.0, pressure_kpa=101.1)

    assert pkt_cold.Tevp == pytest.approx(11.0)
    assert pkt_cold.Tcold == pytest.approx(8.5)
    assert pkt_cold.Thot == pytest.approx(expected_thot)
    assert pkt_cold.Th_TEC == pytest.approx(expected_th_tec)
    assert pkt_cold.actual_yield_l is not None
    assert 0.0 < pkt_cold.actual_yield_l <= max_psychro

    # 2) Actuate an above-dewpoint setpoint -> condensation gate enforces 0.0 L yield
    setpoint_dry = ControlSetpoint(
        recommended_tevp=pkt_cold.Dew_Point_Temp + 1.5,
        recommended_tcold=pkt_cold.Dew_Point_Temp,
        expected_yield_l=0.0,
        expected_kwh_per_l=999.0,
        baseline_kwh_per_l=0.90,
        estimated_savings_pct=0.0,
        optimization_converged=True,
        solve_time_ms=15.0,
    )
    plant.apply_setpoint(setpoint_dry)
    pkt_dry = plant.step()
    gated, active = apply_condensation_gate(1.0, pkt_dry.Tevp, pkt_dry.Dew_Point_Temp)
    assert active is False
    assert gated == 0.0
    assert pkt_dry.actual_yield_l == pytest.approx(0.0)


def test_virtual_plant_rejects_invalid_fault_mode() -> None:
    """Verify explicit ValueError on invalid fault_mode and parameter bounds."""
    with pytest.raises(ValueError, match="fault_mode"):
        VirtualAWGPlant(
            stream_path=Path("data/processed/test_stream.parquet"),
            fault_mode="unknown_fault",  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="temp_noise_std"):
        VirtualAWGPlant(stream_path=Path("data/processed/test_stream.parquet"), temp_noise_std=-0.1)
    with pytest.raises(ValueError, match="rh_noise_std"):
        VirtualAWGPlant(stream_path=Path("data/processed/test_stream.parquet"), rh_noise_std=-1.0)
    with pytest.raises(ValueError, match="dt_hours"):
        VirtualAWGPlant(stream_path=Path("data/processed/test_stream.parquet"), dt_hours=0.0)
    with pytest.raises(ValueError, match="weather_records"):
        VirtualAWGPlant(stream_path=None, weather_records=[])
    with pytest.raises(ValueError, match="Either stream_path"):
        VirtualAWGPlant(stream_path=None, weather_records=None)


def test_virtual_plant_lifecycle_set_fault_mode_clear_setpoint_and_reset() -> None:
    """Verify runtime fault transitions, clear_setpoint(), properties, and reset()."""
    plant = VirtualAWGPlant(
        stream_path=Path("data/processed/test_stream.parquet"),
        seed=42,
        temp_noise_std=0.0,
        rh_noise_std=0.0,
    )
    assert plant.tick == 0
    assert plant.fault_mode == "normal"
    assert plant.fouling_offset == 0.0

    pkt0 = plant.step()
    assert plant.tick == 1

    plant.set_fault_mode("heatsink_fouling")
    assert plant.fault_mode == "heatsink_fouling"
    _ = plant.step()
    assert plant.fouling_offset == pytest.approx(0.3)

    plant.apply_setpoint(
        ControlSetpoint(
            recommended_tevp=12.0,
            recommended_tcold=9.5,
            expected_yield_l=0.4,
            expected_kwh_per_l=0.75,
            baseline_kwh_per_l=0.95,
            estimated_savings_pct=21.0,
            optimization_converged=True,
        )
    )
    pkt_sp = plant.step()
    assert pkt_sp.Tevp == pytest.approx(12.0)
    assert pkt_sp.Tcold == pytest.approx(9.5)

    plant.clear_setpoint()
    plant.set_fault_mode("normal")
    plant.reset()
    assert plant.tick == 0
    assert plant.fouling_offset == 0.0
    pkt_reset = plant.step()
    assert pkt_reset.model_dump() == pkt0.model_dump()


def test_open_meteo_client_validation_and_dew_point_fallback(tmp_path: Path) -> None:
    """Verify input validation, missing dew_point_2m fallback, and malformed payload handling."""
    with pytest.raises(ValueError, match="timeout_s"):
        OpenMeteoClient(timeout_s=0.0)

    client = OpenMeteoClient(cache_path=tmp_path / "cache.json")
    with pytest.raises(ValueError, match="forecast_days"):
        client.fetch_hourly_forecast(forecast_days=0)

    payload_no_dp = _sample_open_meteo_payload(n_hours=2)
    del payload_no_dp["hourly"]["dew_point_2m"]
    records = OpenMeteoClient._parse_payload(payload_no_dp)
    assert len(records) == 2
    assert records[0]["Dew_Point_Temp"] == pytest.approx(
        calc_dew_point(records[0]["Ambient_Temp"], records[0]["Relative_Humidity"]),
        abs=1e-4,
    )

    with pytest.raises(ValueError, match="hourly"):
        OpenMeteoClient._parse_payload({})
    with pytest.raises(ValueError, match="empty"):
        OpenMeteoClient._parse_payload(
            {
                "hourly": {
                    "time": [],
                    "temperature_2m": [],
                    "relative_humidity_2m": [],
                    "wind_speed_10m": [],
                    "shortwave_radiation": [],
                    "surface_pressure": [],
                }
            }
        )

