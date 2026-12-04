"""End-to-end verification tests for EPIC 6 (TICKET-012): Sandbox, WebSocket, Visuals & Streamlit UI."""

from __future__ import annotations

import re
import time
from pathlib import Path
from unittest.mock import patch

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from src.api import create_app
from src.sandbox import ScenarioName, SandboxOverrides, ThermodynamicSandbox
from src.visuals import render_pid_schematic, render_psychrometric_chart


def test_e2e_24h_synthetic_climate_mass_balance_and_tou_economics() -> None:
    """E2E-1: Run 24h simulations across all 3 synthetic profiles verifying mass balance, ToU, and rankings."""
    results: dict[ScenarioName, dict[str, float]] = {}

    for scenario in ("coastal_humid", "arid_desert", "tropical_monsoon"):
        sandbox = ThermodynamicSandbox(scenario=scenario)
        start_level = sandbox.storage_model.tank_level_l
        total_in = 0.0
        total_evap = 0.0
        total_withdrawn = 0.0
        total_overflow = 0.0
        tariff_bands: set[str] = set()
        solar_offsets: list[float] = []

        for hour_idx in range(24):
            withdrawal = 0.25 if hour_idx in (8, 18) else 0.0
            tick = sandbox.step(dt_hours=1.0, withdrawal_l=withdrawal)
            total_in += tick.yield_l
            total_evap += tick.evaporation_loss_l
            # Tank never went negative; check exact balance after loop
            total_withdrawn += withdrawal
            total_overflow += tick.overflow_l
            tariff_bands.add(tick.tariff_band)
            if tick.hour in (11, 12, 13):
                solar_offsets.append(tick.solar_pv_offset_kwh)
            assert 45.0 <= tick.tds_ppm <= 85.0
            assert 0.0 <= tick.tank_level_l <= tick.tank_capacity_l

        expected_end = start_level + total_in - total_evap - total_withdrawn - total_overflow
        assert sandbox.storage_model.tank_level_l == pytest.approx(expected_end, abs=1e-9)
        assert {"off_peak", "normal", "peak"}.issubset(tariff_bands)
        assert max(solar_offsets) > 0.0

        results[scenario] = {
            "total_yield_l": total_in,
            "filter_health_pct": sandbox.storage_model.filter_health_pct,
        }

    assert results["tropical_monsoon"]["total_yield_l"] > results["arid_desert"]["total_yield_l"]
    assert results["coastal_humid"]["total_yield_l"] > results["arid_desert"]["total_yield_l"]
    assert results["arid_desert"]["filter_health_pct"] < results["tropical_monsoon"]["filter_health_pct"]


def test_e2e_websocket_5hz_overrides_frost_guard_and_clogging_recovery() -> None:
    """E2E-2: Stream 5 Hz WebSocket ticks, inject overrides, frost guard, filter clogging, and REST recovery."""
    app = create_app(ThermodynamicSandbox(scenario="coastal_humid"))
    client = TestClient(app)

    with client.websocket_connect("/ws/telemetry?rate_hz=5") as ws:
        initial = [ws.receive_json() for _ in range(3)]
        assert [t["tick"] for t in initial] == [1, 2, 3]

        # Override environment & trigger filter clogging
        ws.send_json(
            {
                "Tamb": 32.0,
                "RH": 82.0,
                "CFM": 125.0,
                "PM2_5": 160.0,
                "Tevp": 11.0,
                "fault_mode": "filter_clogging",
            }
        )

        clog_ticks: list[dict] = []
        for _ in range(12):
            pkt = ws.receive_json()
            if pkt["fault_mode"] == "filter_clogging" and abs(pkt["Ambient_Temp"] - 32.0) < 1e-3:
                clog_ticks.append(pkt)
            if len(clog_ticks) >= 4:
                break

        assert len(clog_ticks) >= 4
        assert clog_ticks[-1]["effective_cfm"] < clog_ticks[0]["effective_cfm"]
        assert clog_ticks[-1]["yield_l"] < clog_ticks[0]["yield_l"]

        # Trigger Frost Guard via live WS payload
        ws.send_json({"Tevp": 0.3})
        frost_pkt = None
        for _ in range(6):
            pkt = ws.receive_json()
            if pkt["defrost_active"] is True:
                frost_pkt = pkt
                break
        assert frost_pkt is not None
        assert frost_pkt["yield_l"] == 0.0
        assert frost_pkt["net_cost_per_litre_inr"] is None

    # Recover via REST POST /overrides
    resp = client.post(
        "/overrides",
        json={"replace_filter": True, "fault_mode": "normal", "Tevp": 12.0},
    )
    assert resp.status_code == 200
    assert resp.json()["fault_mode"] == "normal"

    state_resp = client.get("/state")
    assert state_resp.status_code == 200
    assert state_resp.json()["fault_mode"] == "normal"


def test_e2e_visual_twin_sync_and_frame_latency() -> None:
    """E2E-3: Verify psychrometric collapse, P&ID tank scaling, and < 100 ms SVG p95 frame time."""
    sandbox = ThermodynamicSandbox(scenario="coastal_humid")
    sandbox.drain_tank()
    sandbox.apply_overrides(SandboxOverrides(Tamb=30.0, RH=75.0, Tevp=12.0))
    condensing_tick = sandbox.step(dt_hours=1.0)

    fig_open = render_psychrometric_chart(
        condensing_tick.Ambient_Temp,
        condensing_tick.Relative_Humidity,
        condensing_tick.Tevp,
        condensing_tick.Absolute_Pressure,
        condensing_tick.defrost_active,
    )
    win_open = next(t for t in fig_open.data if t.name == "Condensation Window")
    assert len(win_open.x) >= 4

    # Move Tevp above dew point
    sandbox.apply_overrides(SandboxOverrides(Tevp=condensing_tick.Dew_Point_Temp + 3.0))
    dry_tick = sandbox.step(dt_hours=1.0)
    assert dry_tick.yield_l == 0.0
    fig_closed = render_psychrometric_chart(
        dry_tick.Ambient_Temp,
        dry_tick.Relative_Humidity,
        dry_tick.Tevp,
        dry_tick.Absolute_Pressure,
        dry_tick.defrost_active,
    )
    win_closed = next(t for t in fig_closed.data if t.name == "Condensation Window")
    assert len(win_closed.x) == 0

    # Benchmark 30 SVG P&ID renders
    latencies_ms: list[float] = []
    for _ in range(30):
        t0 = time.perf_counter()
        svg = render_pid_schematic(condensing_tick)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        assert re.search(r'id="tank-fill-bar"', svg) is not None

    p95_ms = float(np.percentile(latencies_ms, 95))
    assert p95_ms < 100.0


def test_e2e_streamlit_app_ui_workflows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """E2E-4: Exercise app.py via Streamlit AppTest across presets, sliders, frost guard, fault, and auto-opt."""
    monkeypatch.setenv("AWG_DB_PATH", str(tmp_path / "e2e_ui.sqlite"))

    at = AppTest.from_file("app.py", default_timeout=90)
    with patch("httpx.Client", side_effect=httpx.ConnectError("offline test mode")):
        at.run()
        assert not at.exception
        assert len(at.metric) == 8

        # 1. Switch across all Scenario Presets
        for label in ("Arid Desert", "Tropical Monsoon", "Live Open-Meteo", "Coastal Humid"):
            at.sidebar.selectbox[0].select(label).run()
            assert not at.exception

        # 2. Move Evaporator Temp slider above dew point -> yield drops to 0.00 L/hr
        at.sidebar.slider[2].set_value(35.0).run()
        assert not at.exception
        assert at.metric[0].value == "0.00 L/hr"

        # 3. Move Evaporator Temp slider to 0.2 C -> Frost Guard banner + 0.00 L/hr
        at.sidebar.slider[2].set_value(0.2).run()
        assert not at.exception
        assert at.metric[0].value == "0.00 L/hr"
        assert any("Frost-Protection" in info.value for info in at.info)

        # 4. Restore condensing Tevp, select Filter Clogging fault, click Step Simulation -> Filter Lifespan drops
        initial_filter = float(at.metric[7].value.rstrip("%"))
        at.sidebar.slider[2].set_value(12.0).run()
        at.sidebar.selectbox[1].select("Filter Clogging").run()
        at.sidebar.slider[3].set_value(200.0).run()
        step_btn = next(b for b in at.sidebar.button if b.label == "Step Simulation")
        step_btn.click().run()
        assert not at.exception
        after_filter = float(at.metric[7].value.rstrip("%"))
        assert after_filter < initial_filter

        # 5. Enable Twin Auto-Control and step simulation -> optimizer runs cleanly
        at.sidebar.toggle[0].set_value(True).run()
        assert not at.exception
        step_btn = next(b for b in at.sidebar.button if b.label == "Step Simulation")
        step_btn.click().run()
        assert not at.exception
