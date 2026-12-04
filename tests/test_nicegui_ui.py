"""TDD test suite for the NiceGUI Digital Twin session controller and mounted FastAPI + NiceGUI app."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient

from src.nicegui_state import (
    FAULT_LABELS,
    SCENARIO_LABELS,
    DigitalTwinSession,
    get_seasonal_summary,
)


def test_session_initializes_with_default_coastal_humid_and_persists(
    tmp_path: Path,
) -> None:
    """Session initializes in Coastal Humid, steps once, and persists to SQLite."""
    db_path = tmp_path / "twin_init.sqlite"
    session = DigitalTwinSession(db_path=db_path)

    assert session.scenario_label == "Coastal Humid"
    assert session.fault_label == "Normal"
    assert session.auto_control is False
    assert session.is_playing is False
    assert len(session.history) == 1
    assert session.current_state.tick == 1
    assert session.last_prediction is not None
    assert len(session.last_prediction.shap_top_features) > 0
    assert session.last_diagnostic is not None
    assert db_path.exists()


def test_session_scenario_switch_syncs_sliders_and_clears_overrides(
    tmp_path: Path,
) -> None:
    """Switching scenarios updates sandbox scenario and syncs slider values to baseline."""
    session = DigitalTwinSession(db_path=tmp_path / "twin_scenarios.sqlite")

    with patch("httpx.Client", side_effect=httpx.ConnectError("offline test mode")):
        for label in ("Arid Desert", "Tropical Monsoon", "Live Open-Meteo", "Coastal Humid"):
            session.change_scenario(label)
            assert session.scenario_label == label
            assert session.sandbox.scenario == SCENARIO_LABELS[label]
            base = session.sandbox.get_current_baseline_conditions()
            assert session.slider_tamb == pytest.approx(min(50.0, max(0.0, base["Tamb"])))
            assert session.slider_rh == pytest.approx(min(100.0, max(5.0, base["RH"])))
            assert session.slider_tevp == pytest.approx(min(40.0, max(-5.0, base["Tevp"])))
            assert session.slider_pm25 == pytest.approx(min(300.0, max(0.0, base["PM2_5"])))
            assert session.slider_cfm == pytest.approx(min(250.0, max(20.0, base["CFM"])))


def test_session_dry_coil_and_frost_guard_preview(tmp_path: Path) -> None:
    """Moving Tevp above dew point triggers Dry Coil; <= 0.5 C triggers Frost Guard."""
    session = DigitalTwinSession(db_path=tmp_path / "twin_guards.sqlite")

    # Dry Coil: Tevp above dew point
    session.update_overrides(tevp=35.0)
    assert session.current_state.yield_l == 0.0
    assert session.current_state.condensation_active is False
    status_kind, status_text = session.status_badge()
    assert status_kind == "warn"
    assert status_text == "Dry Coil"

    # Frost Guard: Tevp <= 0.5 C
    session.update_overrides(tevp=0.2)
    assert session.current_state.yield_l == 0.0
    assert session.current_state.defrost_active is True
    status_kind, status_text = session.status_badge()
    assert status_kind == "info"
    assert status_text == "Defrost Guard"


def test_session_filter_clogging_step_and_maintenance_recovery(
    tmp_path: Path,
) -> None:
    """Filter Clogging drops filter health on step; maintenance actions recover state."""
    session = DigitalTwinSession(db_path=tmp_path / "twin_maint.sqlite")
    initial_filter = session.current_state.filter_health_pct

    session.update_overrides(tevp=12.0, pm25=200.0, fault_label="Filter Clogging")
    assert session.sandbox.fault_mode == FAULT_LABELS["Filter Clogging"]

    stepped = session.step_once()
    assert stepped.filter_health_pct < initial_filter
    assert len(session.history) == 2

    # Replace filter restores 100% health
    session.replace_filter()
    assert session.current_state.filter_health_pct == pytest.approx(100.0)

    # Drain tank empties tank level
    session.drain_tank()
    assert session.current_state.tank_level_l == pytest.approx(0.0)

    # Clean heatsink resets fouling & diagnostics
    session.clean_heatsink()
    assert session.sandbox.fouling_offset == pytest.approx(0.0)

    # Reset clears history and resets sandbox
    session.reset()
    assert session.history == []
    assert session.last_setpoint is None


def test_session_auto_control_optimizer_and_step(tmp_path: Path) -> None:
    """Enabling Twin Auto-Control computes optimal setpoints and persists on step."""
    session = DigitalTwinSession(db_path=tmp_path / "twin_opt.sqlite")
    session.set_auto_control(True)

    assert session.auto_control is True
    assert session.last_setpoint is not None
    assert session.last_setpoint.recommended_tevp < session.current_state.Dew_Point_Temp
    assert session.last_setpoint.expected_kwh_per_l > 0.0

    prev_len = len(session.history)
    session.step_once()
    assert len(session.history) == prev_len + 1


def test_session_seasonal_summary_cached_and_valid() -> None:
    """12-month Kollam seasonal simulation returns 12 rows and summary KPIs."""
    rows, summary = get_seasonal_summary()
    assert len(rows) == 12
    assert "peak_summer_month" in summary
    assert summary["annual_total_yield_l"] > 0.0
    assert "sw_monsoon_efficiency_advantage_pct" in summary


def test_mounted_fastapi_app_serves_api_and_nicegui_routes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unified FastAPI + NiceGUI app serves REST endpoints and root HTML dashboard."""
    monkeypatch.setenv("AWG_DB_PATH", str(tmp_path / "twin_mount.sqlite"))
    from nicegui_app import create_integrated_app

    fastapi_app = create_integrated_app()
    client = TestClient(fastapi_app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    state = client.get("/state")
    assert state.status_code == 200
    assert "Ambient_Temp" in state.json()

    root = client.get("/")
    assert root.status_code == 200
    assert "text/html" in root.headers.get("content-type", "")
