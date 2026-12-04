"""Interactive Streamlit Digital Twin & Standalone Thermodynamic Sandbox UI."""

from __future__ import annotations

import base64
import os
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.db import TwinDatabase
from src.diagnostics import DiagnosticsEngine
from src.economics import run_kerala_seasonal_simulation, summarize_seasonal_comparison
from src.ml_engine import HybridPredictor
from src.optimizer import SetpointOptimizer
from src.sandbox import (
    SandboxFaultMode,
    SandboxOverrides,
    SandboxTickPayload,
    ScenarioName,
    ThermodynamicSandbox,
)
from src.visuals import (
    render_energy_mix_donut,
    render_pid_schematic,
    render_psychrometric_chart,
    render_shap_bar_chart,
    render_thermal_profile_chart,
    render_yield_history_chart,
)

_MODEL_PATH = Path("models/xgb_water_yield.json")
_METADATA_PATH = Path("models/scaler_metadata.json")
_CLIMATE_CSV_PATH = Path("data/processed/kollam_12month_climate.csv")

_SCENARIO_LABELS: dict[str, ScenarioName] = {
    "Coastal Humid": "coastal_humid",
    "Arid Desert": "arid_desert",
    "Tropical Monsoon": "tropical_monsoon",
    "Live Open-Meteo": "live_open_meteo",
}

_FAULT_LABELS: dict[str, SandboxFaultMode] = {
    "Normal": "normal",
    "Heatsink Fouling": "heatsink_fouling",
    "TEC Degradation": "tec_degradation",
    "Filter Clogging": "filter_clogging",
}

_DASHBOARD_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"], .stApp {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    color: #0F213B;
}

.stApp {
    background-color: #F1F4F8;
}

.block-container {
    padding-top: 3.75rem;
    padding-bottom: 2rem;
    padding-left: 1.75rem;
    padding-right: 1.75rem;
    max-width: 1480px;
}

/* Sidebar styling */
[data-testid="stSidebar"] {
    background-color: #FFFFFF;
    border-right: 1px solid #E2E8F0;
}

[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.25rem;
    padding-left: 1.1rem;
    padding-right: 1.1rem;
}

[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #0F213B;
    font-weight: 700;
    letter-spacing: -0.01em;
}

/* Top Command Header */
.cmd-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 14px 20px;
    margin-bottom: 14px;
}

.cmd-brand {
    display: flex;
    align-items: center;
    gap: 14px;
}

.cmd-icon {
    width: 42px;
    height: 42px;
    border-radius: 8px;
    background: #0F3557;
    color: #FFFFFF;
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 700;
    font-size: 16px;
    flex-shrink: 0;
}

.cmd-title {
    font-size: 20px;
    font-weight: 700;
    color: #0F213B;
    line-height: 1.2;
    margin: 0;
    letter-spacing: -0.02em;
}

.cmd-subtitle {
    font-size: 12.5px;
    color: #64748B;
    margin: 2px 0 0 0;
}

.cmd-meta {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
}

.meta-chip {
    background: #F8FAFC;
    border: 1px solid #CBD5E1;
    border-radius: 6px;
    padding: 6px 11px;
    font-size: 12px;
    font-weight: 600;
    color: #0F213B;
    font-variant-numeric: tabular-nums;
}

.status-chip {
    border-radius: 6px;
    padding: 6px 12px;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.02em;
}

.status-ok { background: #DCFCE7; color: #166534; border: 1px solid #86EFAC; }
.status-warn { background: #FEF3C7; color: #92400E; border: 1px solid #FCD34D; }
.status-info { background: #E0F2FE; color: #075985; border: 1px solid #7DD3FC; }
.status-crit { background: #FEE2E2; color: #991B1B; border: 1px solid #FCA5A5; }

/* KPI Metric Cards */
[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    padding: 13px 16px;
}

[data-testid="stMetricLabel"] {
    color: #475569 !important;
    font-size: 12px !important;
    font-weight: 600 !important;
}

[data-testid="stMetricValue"] {
    color: #0F213B !important;
    font-size: 23px !important;
    font-weight: 700 !important;
    font-variant-numeric: tabular-nums;
    letter-spacing: -0.02em;
}

[data-testid="stMetricDelta"] {
    font-size: 11.5px !important;
    font-weight: 600 !important;
    font-variant-numeric: tabular-nums;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 6px;
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    padding: 5px;
    margin-top: 4px;
    margin-bottom: 12px;
}

.stTabs [data-baseweb="tab"] {
    height: 36px;
    border-radius: 6px;
    padding: 0 16px;
    font-size: 13px;
    font-weight: 600;
    color: #475569;
    background: transparent;
}

.stTabs [aria-selected="true"] {
    background: #0F3557 !important;
    color: #FFFFFF !important;
}

.stTabs [data-baseweb="tab-highlight"] {
    display: none;
}

/* Bordered containers as crisp white dashboard cards */
[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #FFFFFF;
    border-color: #E2E8F0 !important;
    border-radius: 10px !important;
}

/* Horizontal Process Stage Overview Strip */
.pipeline-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 14px 18px;
    margin-bottom: 12px;
}

.pipeline-title {
    font-size: 13.5px;
    font-weight: 700;
    color: #0F213B;
    margin-bottom: 12px;
}

.pipeline-grid {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 10px;
    align-items: start;
}

.stage-node {
    position: relative;
    text-align: center;
    padding: 8px 6px;
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
}

.stage-dot {
    width: 26px;
    height: 26px;
    border-radius: 50%;
    margin: 0 auto 6px auto;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 11px;
    font-weight: 700;
    color: #FFFFFF;
}

.stage-name {
    font-size: 11.5px;
    font-weight: 600;
    color: #475569;
}

.stage-val {
    font-size: 14px;
    font-weight: 700;
    color: #0F213B;
    margin-top: 2px;
    font-variant-numeric: tabular-nums;
}

.stage-sub {
    font-size: 11px;
    color: #64748B;
    font-variant-numeric: tabular-nums;
}

/* Structured Key-Value Ledger */
.section-head {
    font-size: 14.5px;
    font-weight: 700;
    color: #0F213B;
    margin: 0 0 10px 0;
}

.kv-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
}

.kv-table tr {
    border-bottom: 1px solid #F1F5F9;
}

.kv-table tr:last-child {
    border-bottom: none;
}

.kv-table td {
    padding: 8px 2px;
}

.kv-label {
    color: #475569;
    font-weight: 500;
}

.kv-value {
    text-align: right;
    color: #0F213B;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
}

.bar-wrap {
    margin-top: 12px;
}

.bar-head {
    display: flex;
    justify-content: space-between;
    font-size: 12px;
    font-weight: 600;
    color: #475569;
    margin-bottom: 5px;
    font-variant-numeric: tabular-nums;
}

.bar-track {
    width: 100%;
    height: 8px;
    background: #E2E8F0;
    border-radius: 999px;
    overflow: hidden;
}

.bar-fill {
    height: 100%;
    border-radius: 999px;
}

/* Bottom status bar */
.cmd-footer {
    margin-top: 18px;
    background: #0F213B;
    color: #CBD5E1;
    border-radius: 8px;
    padding: 9px 16px;
    display: flex;
    justify-content: space-between;
    font-size: 11.5px;
    font-variant-numeric: tabular-nums;
}

/* Sidebar primary button */
[data-testid="stSidebar"] .stButton > button {
    border-radius: 6px;
    font-weight: 600;
    font-size: 12px;
    min-height: 56px;
    line-height: 1.2;
    border: 1px solid #CBD5E1;
    background-color: #F8FAFC;
    color: #0F213B;
}

[data-testid="stSidebar"] .stButton > button:hover {
    border-color: #0F3557;
    background-color: #0F3557;
    color: #FFFFFF;
}
</style>
"""


@st.cache_resource
def _get_predictor() -> HybridPredictor:
    return HybridPredictor(_MODEL_PATH, _METADATA_PATH)


@st.cache_resource
def _get_optimizer(_predictor: HybridPredictor) -> SetpointOptimizer:
    return SetpointOptimizer(predictor=_predictor, thermal_limit_c=65.0)


@st.cache_data
def _get_seasonal_summary() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    predictor = _get_predictor()
    rows = run_kerala_seasonal_simulation(
        predictor=predictor,
        climate_csv_path=_CLIMATE_CSV_PATH,
        tariff_category="domestic",
        regime="nominal",
        operating_hours_per_day=24.0,
    )
    summary = summarize_seasonal_comparison(rows)
    return [row.model_dump() for row in rows], summary


def _get_db_path() -> Path:
    return Path(os.environ.get("AWG_DB_PATH", "data/processed/twin_state.db"))


def _sync_sliders_to_baseline(sandbox: ThermodynamicSandbox) -> None:
    base = sandbox.get_current_baseline_conditions()
    st.session_state["slider_tamb"] = float(min(50.0, max(0.0, base["Tamb"])))
    st.session_state["slider_rh"] = float(min(100.0, max(5.0, base["RH"])))
    st.session_state["slider_tevp"] = float(min(40.0, max(-5.0, base["Tevp"])))
    st.session_state["slider_pm25"] = float(min(300.0, max(0.0, base["PM2_5"])))
    st.session_state["slider_cfm"] = float(min(250.0, max(20.0, base["CFM"])))


def _on_scenario_change() -> None:
    sandbox: ThermodynamicSandbox = st.session_state["sandbox"]
    label = st.session_state["scenario_label"]
    sandbox.set_scenario(_SCENARIO_LABELS[label], reset_cursor=True)
    sandbox.clear_overrides()
    _sync_sliders_to_baseline(sandbox)


def _persist_tick(
    sandbox: ThermodynamicSandbox,
    payload: SandboxTickPayload,
    predictor: HybridPredictor,
    diagnostics: DiagnosticsEngine,
    setpoint: Any | None = None,
) -> tuple[Any, Any]:
    packet = sandbox.to_telemetry_packet(payload)
    prediction = predictor.predict(packet, include_shap=True)
    report = diagnostics.evaluate(packet, prediction)
    with TwinDatabase(_get_db_path(), max_rows=5000) as db:
        db.insert_telemetry(packet)
        db.insert_prediction(packet.timestamp, prediction)
        db.insert_diagnostic(packet.timestamp, report)
        if setpoint is not None:
            db.insert_control_action(packet.timestamp, setpoint)
    return prediction, report


def _ensure_session_initialized(
    predictor: HybridPredictor,
) -> None:
    if "sandbox" in st.session_state:
        return
    sandbox = ThermodynamicSandbox(scenario="coastal_humid")
    diagnostics = DiagnosticsEngine()
    st.session_state["sandbox"] = sandbox
    st.session_state["diagnostics"] = diagnostics
    st.session_state["scenario_label"] = "Coastal Humid"
    st.session_state["fault_label"] = "Normal"
    st.session_state["auto_control"] = False
    _sync_sliders_to_baseline(sandbox)

    initial_tick = sandbox.step(dt_hours=1.0)
    pred, diag = _persist_tick(sandbox, initial_tick, predictor, diagnostics)
    st.session_state["history"] = [initial_tick]
    st.session_state["last_prediction"] = pred
    st.session_state["last_diagnostic"] = diag
    st.session_state["last_setpoint"] = None


def _render_kv_ledger(title: str, rows: list[tuple[str, str]], bars: list[tuple[str, float, str]] | None = None) -> str:
    row_html = "".join(
        f'<tr><td class="kv-label">{label}</td><td class="kv-value">{value}</td></tr>'
        for label, value in rows
    )
    bar_html = ""
    if bars:
        for b_label, pct, color in bars:
            clamped = min(100.0, max(0.0, pct))
            bar_html += (
                f'<div class="bar-wrap">'
                f'<div class="bar-head"><span>{b_label}</span><span>{clamped:.1f}%</span></div>'
                f'<div class="bar-track"><div class="bar-fill" style="width:{clamped:.1f}%;background:{color};"></div></div>'
                f"</div>"
            )
    return f'<div class="section-head">{title}</div><table class="kv-table">{row_html}</table>{bar_html}'


def _render_pipeline_strip(state: SandboxTickPayload) -> str:
    filter_bg = "#DC2626" if state.filter_health_pct < 40.0 or state.fault_mode == "filter_clogging" else "#0F3557"
    coil_bg = "#0284C7" if state.defrost_active else ("#059669" if state.condensation_active else "#64748B")
    heat_bg = "#DC2626" if state.Th_TEC > 75.0 else ("#D97706" if state.Th_TEC > 65.0 else "#0F3557")
    uv_bg = "#059669" if state.uv_sterilization_ok else "#DC2626"
    fill_pct = min(100.0, max(0.0, (state.tank_level_l / max(1e-6, state.tank_capacity_l)) * 100.0))

    return (
        '<div class="pipeline-card">'
        '<div class="pipeline-title">Process Stage Overview</div>'
        '<div class="pipeline-grid">'
        f'<div class="stage-node"><div class="stage-dot" style="background:#0F3557;">IN</div>'
        f'<div class="stage-name">Ambient Intake</div>'
        f'<div class="stage-val">{state.Ambient_Temp:.1f}°C · {state.Relative_Humidity:.0f}%</div>'
        f'<div class="stage-sub">Dew Point {state.Dew_Point_Temp:.1f}°C</div></div>'
        f'<div class="stage-node"><div class="stage-dot" style="background:{filter_bg};">F1</div>'
        f'<div class="stage-name">PM2.5 Intake Filter</div>'
        f'<div class="stage-val">{state.filter_health_pct:.1f}% Health</div>'
        f'<div class="stage-sub">{state.effective_cfm:.0f} CFM · {state.PM2_5:.0f} µg/m³</div></div>'
        f'<div class="stage-node"><div class="stage-dot" style="background:{coil_bg};">EC</div>'
        f'<div class="stage-name">TEC Evaporator</div>'
        f'<div class="stage-val">{state.yield_l:.2f} L/hr</div>'
        f'<div class="stage-sub">Tevp {state.Tevp:.1f}°C · Δω {state.delta_omega_g_kg:.1f} g/kg</div></div>'
        f'<div class="stage-node"><div class="stage-dot" style="background:{heat_bg};">HS</div>'
        f'<div class="stage-name">Hot-Side Heatsink</div>'
        f'<div class="stage-val">{state.Th_TEC:.1f}°C</div>'
        f'<div class="stage-sub">Thot {state.Thot:.1f}°C · Limit 75°C</div></div>'
        f'<div class="stage-node"><div class="stage-dot" style="background:{uv_bg};">TK</div>'
        f'<div class="stage-name">UV-C &amp; Storage Tank</div>'
        f'<div class="stage-val">{state.tank_level_l:.2f} / {state.tank_capacity_l:.0f} L</div>'
        f'<div class="stage-sub">{fill_pct:.1f}% Full · {state.tds_ppm:.0f} ppm</div></div>'
        "</div></div>"
    )


def main() -> None:
    """Render the Hybrid SIL AWG Digital Twin & Thermodynamic Sandbox Streamlit dashboard."""
    st.set_page_config(
        page_title="Hybrid SIL AWG Digital Twin & Sandbox",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.html(_DASHBOARD_CSS)

    predictor = _get_predictor()
    optimizer = _get_optimizer(predictor)
    _ensure_session_initialized(predictor)

    sandbox: ThermodynamicSandbox = st.session_state["sandbox"]
    diagnostics: DiagnosticsEngine = st.session_state["diagnostics"]

    # Sidebar Controls (indices & labels preserved for E2E tests)
    st.sidebar.header("Sandbox Controls")
    st.sidebar.selectbox(
        "Scenario Preset",
        options=list(_SCENARIO_LABELS.keys()),
        key="scenario_label",
        on_change=_on_scenario_change,
    )
    fault_label = st.sidebar.selectbox(
        "Fault Injection",
        options=list(_FAULT_LABELS.keys()),
        key="fault_label",
    )
    auto_control = st.sidebar.toggle(
        "Twin Auto-Control",
        key="auto_control",
    )

    st.sidebar.subheader("Environmental & Coil Overrides")
    tamb_val = st.sidebar.slider("Ambient Temp (°C)", 0.0, 50.0, step=0.5, key="slider_tamb")
    rh_val = st.sidebar.slider("Relative Humidity (%)", 5.0, 100.0, step=1.0, key="slider_rh")
    tevp_val = st.sidebar.slider("Evaporator Temp (°C)", -5.0, 40.0, step=0.2, key="slider_tevp")
    pm25_val = st.sidebar.slider("Intake PM2.5 (µg/m³)", 0.0, 300.0, step=2.0, key="slider_pm25")
    cfm_val = st.sidebar.slider("Fan Airflow (CFM)", 20.0, 250.0, step=5.0, key="slider_cfm")

    st.sidebar.divider()
    col_btn1, col_btn2 = st.sidebar.columns(2)
    step_clicked = col_btn1.button("Step Simulation", width="stretch")
    clean_clicked = col_btn2.button("Clean Heatsink", width="stretch")

    col_btn3, col_btn4 = st.sidebar.columns(2)
    replace_filter_clicked = col_btn3.button("Replace Filter", width="stretch")
    drain_clicked = col_btn4.button("Drain Tank", width="stretch")
    reset_clicked = st.sidebar.button("Reset Sandbox", width="stretch")

    if clean_clicked:
        sandbox.clean_heatsink()
        diagnostics.reset()
    if replace_filter_clicked:
        sandbox.replace_filter()
    if drain_clicked:
        sandbox.drain_tank()
    if reset_clicked:
        sandbox.reset()
        diagnostics.reset()
        st.session_state["history"] = []
        st.session_state["last_setpoint"] = None

    sandbox.apply_overrides(
        SandboxOverrides(
            Tamb=tamb_val,
            RH=rh_val,
            Tevp=tevp_val,
            PM2_5=pm25_val,
            CFM=cfm_val,
            fault_mode=_FAULT_LABELS[fault_label],
        )
    )

    active_setpoint = st.session_state.get("last_setpoint")
    if auto_control:
        preview_for_opt = sandbox.preview(dt_hours=1.0)
        opt_packet = sandbox.to_telemetry_packet(preview_for_opt)
        active_setpoint = optimizer.optimize(opt_packet, fouling_offset=sandbox.fouling_offset)
        st.session_state["last_setpoint"] = active_setpoint
        sandbox.apply_overrides(
            SandboxOverrides(
                Tevp=active_setpoint.recommended_tevp,
                Tcold=active_setpoint.recommended_tcold,
            )
        )

    if step_clicked:
        current_state = sandbox.step(dt_hours=1.0)
        history: list[SandboxTickPayload] = st.session_state["history"]
        history.append(current_state)
        if len(history) > 120:
            del history[:-120]
        pred, diag = _persist_tick(
            sandbox,
            current_state,
            predictor,
            diagnostics,
            setpoint=active_setpoint if auto_control else None,
        )
        st.session_state["last_prediction"] = pred
        st.session_state["last_diagnostic"] = diag
    else:
        current_state = sandbox.preview(dt_hours=1.0)
        packet = sandbox.to_telemetry_packet(current_state)
        pred = predictor.predict(packet, include_shap=True)
        st.session_state["last_prediction"] = pred
        diag = st.session_state["last_diagnostic"]

    # Determine header status badge
    if current_state.defrost_active:
        status_cls, status_text = "status-info", "Defrost Guard"
    elif diag.is_anomaly or diag.maintenance_alert or current_state.Th_TEC > 75.0:
        status_cls, status_text = "status-crit", "Attention Required"
    elif not current_state.condensation_active:
        status_cls, status_text = "status-warn", "Dry Coil"
    else:
        status_cls, status_text = "status-ok", "Condensing Nominal"

    # Command Header Bar
    st.html(
        f'<div class="cmd-header">'
        f'<div class="cmd-brand">'
        f'<div class="cmd-icon">AWG</div>'
        f'<div><div class="cmd-title">Hybrid SIL AWG Digital Twin &amp; Sandbox</div>'
        f'<div class="cmd-subtitle">Gray-Box Psychrometrics · XGBoost + Live SHAP · Mass Balance · ToU/Solar Economics</div></div>'
        f"</div>"
        f'<div class="cmd-meta">'
        f'<span class="meta-chip">{st.session_state["scenario_label"]}</span>'
        f'<span class="meta-chip">{current_state.tariff_band.replace("_", " ").title()} · ₹{current_state.tariff_rate_inr_per_kwh:.2f}/kWh</span>'
        f'<span class="meta-chip">Tick {current_state.tick} · Hr {current_state.hour:02d}:00</span>'
        f'<span class="status-chip {status_cls}">{status_text}</span>'
        f"</div></div>"
    )

    # Operational Alert Banners
    if current_state.defrost_active:
        st.info(
            f"Frost-Protection / Defrost Guard Active: Tevp = {current_state.Tevp:.1f}°C <= 0.5°C. "
            "Condensation paused (yield forced to 0.00 L/hr)."
        )
    elif not current_state.condensation_active:
        st.warning(
            f"Condensation Inactive: Tevp ({current_state.Tevp:.1f}°C) >= "
            f"Dew Point ({current_state.Dew_Point_Temp:.1f}°C)."
        )
    if diag.is_anomaly or diag.maintenance_alert:
        st.error(
            f"Diagnostics Alert: {diag.anomaly_reason} | Health: {diag.health_index:.1f}% | "
            f"RUL: {diag.rul_hours_estimate:.1f} h"
        )

    # Extended KPI Ribbon (8 metrics in 2 crisp 4-card rows)
    sub_dp = current_state.Dew_Point_Temp - current_state.Tevp
    r1c1, r1c2, r1c3, r1c4 = st.columns(4)
    r1c1.metric(
        "Live Water Yield (L/hr)",
        f"{current_state.yield_l:.2f} L/hr",
        delta=f"Δω {current_state.delta_omega_g_kg:.2f} g/kg",
        delta_color="normal" if current_state.yield_l > 0.0 else "off",
    )
    r1c2.metric(
        "Specific Energy (kWh/L)",
        f"{current_state.specific_energy_kwh_per_l:.2f}" if current_state.yield_l > 0.0 else "N/A",
        delta=f"{current_state.gross_energy_kwh:.2f} kWh gross",
        delta_color="off",
    )
    r1c3.metric(
        "Sub-Dewpoint Margin (°C)",
        f"{sub_dp:+.1f} °C",
        delta=f"Tdp {current_state.Dew_Point_Temp:.1f}°C",
        delta_color="normal" if sub_dp > 0.0 else "inverse",
    )
    r1c4.metric(
        "System Health Index (%)",
        f"{diag.health_index:.1f}%",
        delta=f"RUL {diag.rul_hours_estimate:.0f} h",
        delta_color="normal" if diag.health_index >= 75.0 else "inverse",
    )

    r2c1, r2c2, r2c3, r2c4 = st.columns(4)
    r2c1.metric(
        "Projected 24h Yield (L)",
        f"{current_state.projected_24h_yield_l:.2f} L",
        delta=f"Tank {current_state.tank_level_l:.1f}/{current_state.tank_capacity_l:.0f} L",
        delta_color="off",
    )
    r2c2.metric(
        "Net Cost (₹/L)",
        f"₹{current_state.net_cost_per_litre_inr:.2f}/L"
        if current_state.net_cost_per_litre_inr is not None
        else "N/A",
        delta=f"PV -{current_state.solar_pv_offset_kwh:.2f} kWh",
        delta_color="off",
    )
    r2c3.metric(
        "Water Quality (TDS + UV)",
        f"{current_state.tds_ppm:.0f} ppm | {'UV OK' if current_state.uv_sterilization_ok else 'UV ALERT'}",
        delta=f"{current_state.uv_intensity_mw_cm2:.1f} mW/cm²",
        delta_color="normal" if current_state.uv_sterilization_ok else "inverse",
    )
    r2c4.metric(
        "Filter Lifespan (%)",
        f"{current_state.filter_health_pct:.1f}%",
        delta=f"{current_state.effective_cfm:.0f} CFM",
        delta_color="normal" if current_state.filter_health_pct >= 50.0 else "inverse",
    )

    tab_visual, tab_trends, tab_diag, tab_econ = st.tabs(
        [
            "Visual Digital Twin (P&ID & Psychrometrics)",
            "Telemetry & Thermal Trends",
            "Diagnostics, SHAP & Optimizer",
            "Economics & Kerala Seasonal",
        ]
    )

    with tab_visual:
        st.html(_render_pipeline_strip(current_state))

        with st.container(border=True):
            st.html('<div class="section-head">Interactive P&amp;ID Process Schematic</div>')
            pid_svg = render_pid_schematic(current_state)
            pid_b64 = base64.b64encode(pid_svg.encode("utf-8")).decode("ascii")
            st.html(
                f'<img src="data:image/svg+xml;base64,{pid_b64}" '
                f'alt="AWG Process P&amp;ID Schematic" '
                f'style="width:100%;height:auto;display:block;border-radius:8px;" />'
            )

        col_psy, col_thermo = st.columns([2, 1])
        with col_psy:
            with st.container(border=True):
                psy_fig = render_psychrometric_chart(
                    ambient_temp_c=current_state.Ambient_Temp,
                    rh_pct=current_state.Relative_Humidity,
                    tevp_c=current_state.Tevp,
                    pressure_kpa=current_state.Absolute_Pressure,
                    defrost_active=current_state.defrost_active,
                )
                st.plotly_chart(psy_fig, width="stretch", theme=None)

        with col_thermo:
            with st.container(border=True):
                tank_pct = (current_state.tank_level_l / max(1e-6, current_state.tank_capacity_l)) * 100.0
                ledger_html = _render_kv_ledger(
                    "Moist-Air Enthalpy & Mass Balance",
                    [
                        ("Intake Enthalpy", f"{current_state.enthalpy_amb_kj_kg:.2f} kJ/kg"),
                        ("Coil Exit Enthalpy", f"{current_state.enthalpy_evp_kj_kg:.2f} kJ/kg"),
                        ("Humidity Drop (Δω)", f"{current_state.delta_omega_g_kg:.2f} g/kg"),
                        ("Latent Heat (Q_latent)", f"{current_state.q_latent_kw:.4f} kW"),
                        ("Effective Airflow", f"{current_state.effective_cfm:.1f} CFM ({current_state.airflow_kg_s:.4f} kg/s)"),
                        ("Storage Tank", f"{current_state.tank_level_l:.2f} / {current_state.tank_capacity_l:.1f} L"),
                    ],
                    bars=[
                        ("Storage Tank Reserve", tank_pct, "#0EA5E9"),
                        ("Intake Filter Lifespan", current_state.filter_health_pct, "#059669" if current_state.filter_health_pct >= 40.0 else "#DC2626"),
                    ],
                )
                st.html(ledger_html)

    with tab_trends:
        history_rows = st.session_state["history"]
        t_col1, t_col2 = st.columns(2)
        with t_col1:
            with st.container(border=True):
                st.plotly_chart(render_yield_history_chart(history_rows), width="stretch", theme=None)
        with t_col2:
            with st.container(border=True):
                st.plotly_chart(render_thermal_profile_chart(history_rows), width="stretch", theme=None)

        with st.container(border=True):
            st.html('<div class="section-head">Recent Telemetry Log</div>')
            if history_rows:
                log_df = pd.DataFrame(
                    [
                        {
                            "Tick": r.tick,
                            "Hour": f"{r.hour:02d}:00",
                            "Tamb (°C)": round(r.Ambient_Temp, 1),
                            "RH (%)": round(r.Relative_Humidity, 1),
                            "Tevp (°C)": round(r.Tevp, 1),
                            "Th_TEC (°C)": round(r.Th_TEC, 1),
                            "Yield (L/hr)": round(r.yield_l, 3),
                            "Tank (L)": round(r.tank_level_l, 2),
                            "Fault": r.fault_mode,
                        }
                        for r in reversed(history_rows[-12:])
                    ]
                )
                st.dataframe(log_df, width="stretch", hide_index=True)
            else:
                st.info("Click **Step Simulation** in the sidebar to populate telemetry history.")

    with tab_diag:
        d_col1, d_col2 = st.columns(2)
        with d_col1:
            with st.container(border=True):
                diag_html = _render_kv_ledger(
                    "Dual-Layer Diagnostics & RUL",
                    [
                        ("Residual Error", f"{diag.residual_error:+.4f} L"),
                        ("Z-Score", f"{diag.z_score:+.2f}"),
                        ("Anomaly Status", f"{diag.anomaly_reason}"),
                        ("Estimated RUL", f"{diag.rul_hours_estimate:.1f} hours"),
                        ("Health Index", f"{diag.health_index:.1f}%"),
                    ],
                )
                st.html(diag_html)
                st.plotly_chart(render_shap_bar_chart(pred.shap_top_features), width="stretch", theme=None)

        with d_col2:
            with st.container(border=True):
                if active_setpoint is not None:
                    opt_html = _render_kv_ledger(
                        "Prescriptive Setpoint Optimizer",
                        [
                            ("Recommended Tevp*", f"{active_setpoint.recommended_tevp:.2f} °C"),
                            ("Recommended Tcold*", f"{active_setpoint.recommended_tcold:.2f} °C"),
                            ("Baseline SEC", f"{active_setpoint.baseline_kwh_per_l:.3f} kWh/L"),
                            ("Optimized SEC", f"{active_setpoint.expected_kwh_per_l:.3f} kWh/L"),
                            ("Projected Savings", f"{active_setpoint.estimated_savings_pct:.2f}%"),
                        ],
                        bars=[
                            ("SEC Reduction Achieved", max(0.0, active_setpoint.estimated_savings_pct), "#059669"),
                        ],
                    )
                    st.html(opt_html)
                else:
                    st.html('<div class="section-head">Prescriptive Setpoint Optimizer</div>')
                    st.info(
                        "Enable **Twin Auto-Control** in the sidebar to compute optimal "
                        "(Tevp*, Tcold*) setpoints."
                    )

    with tab_econ:
        e_col1, e_col2 = st.columns([1, 2])
        with e_col1:
            with st.container(border=True):
                econ_html = _render_kv_ledger(
                    "ToU Tariff & Solar PV Offset",
                    [
                        ("Tariff Band", f"{current_state.tariff_band.replace('_', ' ').title()} (₹{current_state.tariff_rate_inr_per_kwh:.2f}/kWh)"),
                        ("Gross TEC Energy", f"{current_state.gross_energy_kwh:.3f} kWh"),
                        ("Solar PV Offset", f"{current_state.solar_pv_offset_kwh:.3f} kWh"),
                        ("Net Grid Energy", f"{current_state.net_grid_energy_kwh:.3f} kWh"),
                        ("Net Grid Cost", f"₹{current_state.net_grid_cost_inr:.2f}"),
                    ],
                )
                st.html(econ_html)
                st.plotly_chart(
                    render_energy_mix_donut(
                        net_grid_kwh=current_state.net_grid_energy_kwh,
                        solar_offset_kwh=current_state.solar_pv_offset_kwh,
                    ),
                    width="stretch",
                    theme=None,
                )

        with e_col2:
            with st.container(border=True):
                st.html('<div class="section-head">12-Month Kollam Kerala Seasonal Simulation</div>')
                seasonal_rows, summary = _get_seasonal_summary()
                st.html(
                    f'<div class="cmd-meta" style="margin-bottom:10px;">'
                    f'<span class="meta-chip">Peak Summer ({summary["peak_summer_month"]}): {summary["peak_summer_yield_l_per_day"]:.2f} L/day</span>'
                    f'<span class="meta-chip">SW Monsoon Advantage: +{summary["sw_monsoon_efficiency_advantage_pct"]:.2f}%</span>'
                    f'<span class="meta-chip">Annual Total: {summary["annual_total_yield_l"]:.1f} L/yr</span>'
                    f"</div>"
                )
                st.dataframe(pd.DataFrame(seasonal_rows), width="stretch", hide_index=True)

    # Bottom Command Footer
    st.html(
        f'<div class="cmd-footer">'
        f'<span>Mode: Software-in-the-Loop (SIL) Virtual AWG Plant · Fault: {fault_label}</span>'
        f'<span>History Buffer: {len(st.session_state["history"])} ticks · Auto-Control: {"ON" if auto_control else "OFF"}</span>'
        f"</div>"
    )


if __name__ == "__main__":
    main()
