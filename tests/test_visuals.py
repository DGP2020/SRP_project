"""Unit and render-performance tests for TICKET-011 (Psychrometric Chart & SVG P&ID)."""

from __future__ import annotations

import re
import time

import plotly.graph_objects as go
import pytest

from src.physics import calc_dew_point, calc_humidity_ratio
from src.sandbox import SandboxOverrides, ThermodynamicSandbox
from src.visuals import (
    render_pid_schematic,
    render_psychrometric_chart,
    render_shap_bar_chart,
    render_thermal_profile_chart,
    render_yield_history_chart,
)


def test_psychrometric_chart_curves_and_condensation_window() -> None:
    """Verify 100% saturation, iso-RH lines, live markers, and shaded condensation window."""
    tamb = 30.0
    rh = 80.0
    tevp = 12.0
    fig = render_psychrometric_chart(
        ambient_temp_c=tamb,
        rh_pct=rh,
        tevp_c=tevp,
        pressure_kpa=101.325,
        defrost_active=False,
    )
    assert isinstance(fig, go.Figure)

    trace_names = {trace.name for trace in fig.data if trace.name}
    for expected in (
        "100% RH (Saturation)",
        "80% RH",
        "60% RH",
        "40% RH",
        "20% RH",
        "Ambient Intake State",
        "Evaporator Coil Point",
        "Condensation Window",
    ):
        assert expected in trace_names

    sat_trace = next(t for t in fig.data if t.name == "100% RH (Saturation)")
    assert min(sat_trace.x) == pytest.approx(0.0)
    assert max(sat_trace.x) == pytest.approx(50.0)

    amb_trace = next(t for t in fig.data if t.name == "Ambient Intake State")
    evp_trace = next(t for t in fig.data if t.name == "Evaporator Coil Point")
    window_trace = next(t for t in fig.data if t.name == "Condensation Window")

    expected_w_amb = calc_humidity_ratio(tamb, rh, 101.325) * 1000.0
    expected_w_evp = calc_humidity_ratio(tevp, 100.0, 101.325) * 1000.0
    assert list(amb_trace.x) == pytest.approx([tamb])
    assert list(amb_trace.y) == pytest.approx([expected_w_amb], rel=1e-4)
    assert list(evp_trace.x) == pytest.approx([tevp])
    assert list(evp_trace.y) == pytest.approx([expected_w_evp], rel=1e-4)
    assert len(window_trace.x) >= 4
    assert max(window_trace.y) > min(window_trace.y)


def test_psychrometric_chart_collapses_window_above_dewpoint_and_in_defrost() -> None:
    """Condensation window must collapse when Tevp >= Tdp or defrost_active=True."""
    tamb = 30.0
    rh = 50.0
    tdp = calc_dew_point(tamb, rh)

    dry_fig = render_psychrometric_chart(
        ambient_temp_c=tamb,
        rh_pct=rh,
        tevp_c=tdp + 3.0,
        pressure_kpa=101.325,
        defrost_active=False,
    )
    dry_window = next(t for t in dry_fig.data if t.name == "Condensation Window")
    assert len(dry_window.x) == 0

    frost_fig = render_psychrometric_chart(
        ambient_temp_c=tamb,
        rh_pct=80.0,
        tevp_c=0.4,
        pressure_kpa=101.325,
        defrost_active=True,
    )
    frost_window = next(t for t in frost_fig.data if t.name == "Condensation Window")
    assert len(frost_window.x) == 0


def test_pid_schematic_svg_stages_tank_scaling_and_fault_badges() -> None:
    """Verify inline SVG P&ID stages, zero JS deps, tank fill bar scaling, and status badges."""
    sandbox = ThermodynamicSandbox(scenario="coastal_humid")
    sandbox.apply_overrides(SandboxOverrides(Tamb=31.0, RH=80.0, Tevp=12.0, CFM=115.0))
    tick = sandbox.step(dt_hours=1.0)

    svg = render_pid_schematic(tick)
    assert svg.strip().startswith("<svg")
    assert svg.strip().endswith("</svg>")
    assert "<script" not in svg.lower()

    for stage_label in ("PM2.5 Filter", "TEC Cold Plate", "Hot-Side Heatsink", "UV-C", "Storage Tank"):
        assert stage_label in svg

    # Tank fill bar scales proportionally with tank_level_l (0 L vs 10 L vs 20 L)
    def _extract_fill_height(svg_text: str) -> float:
        match = re.search(r'id="tank-fill-bar"[^>]*height="([0-9.]+)"', svg_text)
        assert match is not None
        return float(match.group(1))

    empty_state = tick.model_copy(update={"tank_level_l": 0.0, "tank_capacity_l": 20.0})
    half_state = tick.model_copy(update={"tank_level_l": 10.0, "tank_capacity_l": 20.0})
    full_state = tick.model_copy(update={"tank_level_l": 20.0, "tank_capacity_l": 20.0})

    h_empty = _extract_fill_height(render_pid_schematic(empty_state))
    h_half = _extract_fill_height(render_pid_schematic(half_state))
    h_full = _extract_fill_height(render_pid_schematic(full_state))
    assert h_empty == pytest.approx(0.0)
    assert h_half == pytest.approx(h_full * 0.5, rel=1e-2)
    assert h_full > 0.0

    # Fault / Defrost / UV / Runaway badges render properly
    defrost_svg = render_pid_schematic(
        tick.model_copy(update={"defrost_active": True, "Tevp": 0.3, "yield_l": 0.0})
    )
    assert "DEFROST" in defrost_svg.upper()

    clog_svg = render_pid_schematic(
        tick.model_copy(
            update={"fault_mode": "filter_clogging", "uv_sterilization_ok": False, "Th_TEC": 78.0}
        )
    )
    assert "CLOG" in clog_svg.upper()
    assert "UV" in clog_svg.upper()


def test_pid_schematic_render_latency_under_100ms() -> None:
    """Verify SVG P&ID frame render time averages strictly < 100 ms across 50 frames."""
    sandbox = ThermodynamicSandbox(scenario="tropical_monsoon")
    state = sandbox.step(dt_hours=1.0)

    latencies_ms: list[float] = []
    for _ in range(50):
        t0 = time.perf_counter()
        svg = render_pid_schematic(state)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        assert "<svg" in svg

    mean_ms = sum(latencies_ms) / len(latencies_ms)
    assert mean_ms < 100.0


def test_supporting_telemetry_and_shap_charts() -> None:
    """Verify telemetry history, thermal profile, and SHAP bar chart helpers."""
    sandbox = ThermodynamicSandbox(scenario="coastal_humid")
    history = [sandbox.step(dt_hours=1.0) for _ in range(5)]

    yield_fig = render_yield_history_chart(history)
    thermal_fig = render_thermal_profile_chart(history)
    shap_fig = render_shap_bar_chart({"Dew_Point_Temp": 0.14, "Tevp": -0.09, "Relative_Humidity": 0.07})
    empty_fig = render_yield_history_chart([])

    assert isinstance(yield_fig, go.Figure)
    assert isinstance(thermal_fig, go.Figure)
    assert isinstance(shap_fig, go.Figure)
    assert isinstance(empty_fig, go.Figure)
