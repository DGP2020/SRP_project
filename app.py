"""Interactive Streamlit Digital Twin & Standalone Thermodynamic Sandbox UI."""

from __future__ import annotations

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


def main() -> None:
    """Render the Hybrid SIL AWG Digital Twin & Thermodynamic Sandbox Streamlit dashboard."""
    st.set_page_config(
        page_title="Hybrid SIL AWG Digital Twin & Sandbox",
        layout="wide",
    )

    predictor = _get_predictor()
    optimizer = _get_optimizer(predictor)
    _ensure_session_initialized(predictor)

    sandbox: ThermodynamicSandbox = st.session_state["sandbox"]
    diagnostics: DiagnosticsEngine = st.session_state["diagnostics"]

    st.title("Hybrid SIL AWG Digital Twin & Thermodynamic Sandbox")
    st.caption(
        "Software-in-the-Loop (SIL) Virtual AWG Emulator — Gray-Box Psychrometrics, "
        "XGBoost + Live SHAP, Storage Mass Balance, ToU/Solar Economics & Visual P&ID"
    )

    # Sidebar Controls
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

    # Extended KPI Ribbon (Row 1 + Row 2)
    r1c1, r1c2, r1c3, r1c4 = st.columns(4)
    r1c1.metric("Live Water Yield (L/hr)", f"{current_state.yield_l:.2f} L/hr")
    r1c2.metric(
        "Specific Energy (kWh/L)",
        f"{current_state.specific_energy_kwh_per_l:.2f}" if current_state.yield_l > 0.0 else "N/A",
    )
    r1c3.metric(
        "Sub-Dewpoint Margin (°C)",
        f"{current_state.Dew_Point_Temp - current_state.Tevp:+.1f} °C",
    )
    r1c4.metric("System Health Index (%)", f"{diag.health_index:.1f}%")

    r2c1, r2c2, r2c3, r2c4 = st.columns(4)
    r2c1.metric("Projected 24h Yield (L)", f"{current_state.projected_24h_yield_l:.2f} L")
    r2c2.metric(
        "Net Cost (₹/L)",
        f"₹{current_state.net_cost_per_litre_inr:.2f}/L"
        if current_state.net_cost_per_litre_inr is not None
        else "N/A",
    )
    r2c3.metric(
        "Water Quality (TDS + UV)",
        f"{current_state.tds_ppm:.0f} ppm | {'UV OK' if current_state.uv_sterilization_ok else 'UV ALERT'}",
    )
    r2c4.metric("Filter Lifespan (%)", f"{current_state.filter_health_pct:.1f}%")

    tab_visual, tab_trends, tab_diag, tab_econ = st.tabs(
        [
            "Visual Digital Twin (P&ID & Psychrometrics)",
            "Telemetry & Thermal Trends",
            "Diagnostics, SHAP & Optimizer",
            "Economics & Kerala Seasonal",
        ]
    )

    with tab_visual:
        st.subheader("Interactive P&ID Process Schematic")
        pid_svg = render_pid_schematic(current_state)
        st.markdown(pid_svg, unsafe_allow_html=True)

        col_psy, col_thermo = st.columns([2, 1])
        with col_psy:
            psy_fig = render_psychrometric_chart(
                ambient_temp_c=current_state.Ambient_Temp,
                rh_pct=current_state.Relative_Humidity,
                tevp_c=current_state.Tevp,
                pressure_kpa=current_state.Absolute_Pressure,
                defrost_active=current_state.defrost_active,
            )
            st.plotly_chart(psy_fig, width="stretch")
        with col_thermo:
            st.subheader("Moist-Air Enthalpy & Mass Balance")
            st.write(f"- **Intake Enthalpy:** `{current_state.enthalpy_amb_kj_kg:.2f} kJ/kg`")
            st.write(f"- **Coil Exit Enthalpy:** `{current_state.enthalpy_evp_kj_kg:.2f} kJ/kg`")
            st.write(f"- **Humidity Drop (Δω):** `{current_state.delta_omega_g_kg:.2f} g/kg`")
            st.write(f"- **Latent Heat (Q_latent):** `{current_state.q_latent_kw:.4f} kW`")
            st.write(f"- **Effective Airflow:** `{current_state.effective_cfm:.1f} CFM` (`{current_state.airflow_kg_s:.4f} kg/s`)")
            st.write(f"- **Storage Tank:** `{current_state.tank_level_l:.2f} / {current_state.tank_capacity_l:.1f} L`")

    with tab_trends:
        history_rows = st.session_state["history"]
        st.plotly_chart(render_yield_history_chart(history_rows), width="stretch")
        st.plotly_chart(render_thermal_profile_chart(history_rows), width="stretch")

    with tab_diag:
        d_col1, d_col2 = st.columns(2)
        with d_col1:
            st.subheader("Dual-Layer Diagnostics & RUL")
            st.write(f"- **Residual Error:** `{diag.residual_error:+.4f} L`")
            st.write(f"- **Z-Score:** `{diag.z_score:+.2f}`")
            st.write(f"- **Anomaly Status:** `{diag.anomaly_reason}`")
            st.write(f"- **Estimated RUL:** `{diag.rul_hours_estimate:.1f} hours`")
            st.plotly_chart(render_shap_bar_chart(pred.shap_top_features), width="stretch")
        with d_col2:
            st.subheader("Prescriptive Setpoint Optimizer")
            if active_setpoint is not None:
                st.write(f"- **Recommended Tevp\\*:** `{active_setpoint.recommended_tevp:.2f} °C`")
                st.write(f"- **Recommended Tcold\\*:** `{active_setpoint.recommended_tcold:.2f} °C`")
                st.write(f"- **Baseline SEC:** `{active_setpoint.baseline_kwh_per_l:.3f} kWh/L`")
                st.write(f"- **Optimized SEC:** `{active_setpoint.expected_kwh_per_l:.3f} kWh/L`")
                st.write(f"- **Projected Savings:** `{active_setpoint.estimated_savings_pct:.2f}%`")
            else:
                st.info("Enable **Twin Auto-Control** in the sidebar to compute optimal (Tevp*, Tcold*) setpoints.")

    with tab_econ:
        e_col1, e_col2 = st.columns([1, 2])
        with e_col1:
            st.subheader("ToU Tariff & Solar PV Offset")
            st.write(f"- **Tariff Band:** `{current_state.tariff_band}` (`₹{current_state.tariff_rate_inr_per_kwh:.2f}/kWh`)")
            st.write(f"- **Gross TEC Energy:** `{current_state.gross_energy_kwh:.3f} kWh`")
            st.write(f"- **Solar PV Offset:** `{current_state.solar_pv_offset_kwh:.3f} kWh`")
            st.write(f"- **Net Grid Energy:** `{current_state.net_grid_energy_kwh:.3f} kWh`")
            st.write(f"- **Net Grid Cost:** `₹{current_state.net_grid_cost_inr:.2f}`")
        with e_col2:
            st.subheader("12-Month Kollam Kerala Seasonal Simulation")
            seasonal_rows, summary = _get_seasonal_summary()
            st.write(
                f"Peak Summer ({summary['peak_summer_month']}): `{summary['peak_summer_yield_l_per_day']:.2f} L/day` | "
                f"SW Monsoon Efficiency Advantage: `+{summary['sw_monsoon_efficiency_advantage_pct']:.2f}%` | "
                f"Annual Total: `{summary['annual_total_yield_l']:.1f} L/yr`"
            )
            st.dataframe(pd.DataFrame(seasonal_rows), width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
