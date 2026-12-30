"""Page 4: Engineering Design & Operations."""

from __future__ import annotations

import html
from typing import Any, Dict, Optional

import streamlit as st

from components.charts import (
    plot_lstm_water_production,
    plot_temporal_environment,
    plot_temporal_machine_params,
)
from components.engineering_widgets import (
    render_constraint_validation_panel,
    render_design_parameter_grid,
    render_inner_filament_section,
)
from components.map_component import refresh_environmental_and_climate_data
from components.ui_chrome import render_section_header, render_top_header
from services.engineering_service import (
    VALID_TIME_RANGES,
    get_design_parameters,
    get_filament_design_results,
    get_lstm_predictions,
    validate_design_constraints,
)
from utils.session_state import build_engineering_context


def _fmt_ctx_val(val: Any, unit: str = "", precision: int = 1) -> str:
    """Format an operating-context metric value or return an em-dash."""
    if val is None:
        return "—"
    try:
        return f"{float(val):.{precision}f}{(' ' + unit) if unit else ''}"
    except (TypeError, ValueError):
        return "—"


def _render_operating_context_bar(context: Dict[str, Any]) -> None:
    """Render a compact live operating context bar from active session state."""
    sel_loc = context.get("selected_location") or {}
    station_name = html.escape(str(sel_loc.get("name") or "Active Station"))
    w: Dict[str, Any] = context.get("weather_data") or {}
    m: Dict[str, Any] = context.get("machine_params") or {}
    target_l = context.get("target_water_litres")

    items = [
        ("Station", station_name),
        ("Ambient Temp", _fmt_ctx_val(w.get("ambient_temp_c"), "°C")),
        ("RH", _fmt_ctx_val(w.get("relative_humidity_pct"), "%", 0)),
        ("Dew Pt", _fmt_ctx_val(w.get("dew_point_c"), "°C")),
        ("Pressure", _fmt_ctx_val(w.get("pressure_mmhg"), "mmHg", 0)),
        ("Solar", _fmt_ctx_val(w.get("solar_radiation_wm2"), "W/m²", 0)),
        ("Wind", _fmt_ctx_val(w.get("wind_speed_ms"), "m/s")),
        ("Tevp", _fmt_ctx_val(m.get("Tevp"), "°C")),
        ("Thot", _fmt_ctx_val(m.get("Thot"), "°C")),
        ("Tcold", _fmt_ctx_val(m.get("Tcold"), "°C")),
        ("Th,TEC", _fmt_ctx_val(m.get("Th_TEC"), "°C")),
        ("Target", _fmt_ctx_val(target_l, "L", 1)),
    ]

    cells_html = "".join(
        f'<div style="min-width:88px; flex:1 1 auto; padding:4px 8px; border-right:1px solid #d4dbd7;">'
        f'  <div style="font-size:0.68rem; text-transform:uppercase; letter-spacing:0.05em; color:#445866; font-weight:700;">{html.escape(k)}</div>'
        f'  <div style="font-size:0.86rem; font-weight:700; color:#0d1e29; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">{v}</div>'
        f'</div>'
        for k, v in items
    )

    st.markdown(
        f'<div class="awg-panel" style="padding:10px 12px; margin-bottom:14px;">'
        f'  <div style="display:flex; flex-wrap:wrap; gap:4px 0; align-items:center;">{cells_html}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# PAGE HEADER & COLD-START TELEMETRY CHECK
# ---------------------------------------------------------------------------
render_top_header(
    "Engineering design limits, interactive inner filament sizing, and LSTM temporal intelligence"
)

if st.session_state.get("weather_status") == "NOT_FETCHED":
    with st.spinner("Connecting to Open-Meteo telemetry..."):
        refresh_environmental_and_climate_data(
            float(st.session_state.get("lat", 21.1458)),
            float(st.session_state.get("lon", 79.0882)),
        )

context = build_engineering_context()
_render_operating_context_bar(context)

# ---------------------------------------------------------------------------
# SECTION 1 — DESIGN PARAMETERS & CONSTRAINTS
# ---------------------------------------------------------------------------
render_section_header("Operating Envelope", "DESIGN PARAMETERS & CONSTRAINTS", compact=True)

design_res = get_design_parameters(context)
val_res = validate_design_constraints(
    params=context.get("machine_params"),
    filament_length=st.session_state.get("inner_filament_length"),
    context=context,
)

if not design_res.available:
    st.markdown(
        """
        <div class="awg-banner awg-banner-warn">
          <strong>ENGINEERING BACKEND INTEGRATION PENDING:</strong> Physical safety limits,
          recommended operating bands, and equation-based system constraints await teammate
          backend connection. Live environmental telemetry and machine setpoints are shown
          without fabricated limits.
        </div>
        """,
        unsafe_allow_html=True,
    )

render_design_parameter_grid(design_res)
render_constraint_validation_panel(val_res)

# ---------------------------------------------------------------------------
# SECTION 2 — INNER FILAMENT DESIGN
# ---------------------------------------------------------------------------
render_section_header("Evaporator Sizing", "INNER FILAMENT DESIGN")

filament_res = get_filament_design_results(
    length=st.session_state.get("inner_filament_length"),
    context=context,
)
render_inner_filament_section(filament_res, context)
st.markdown(
    '<div class="awg-metric-label" style="margin-top:6px;">ENGINEERING EQUATION DETAILS — SIMULATED THERMODYNAMIC &amp; GEOMETRIC MODEL</div>',
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# SECTION 3 — TEMPORAL WATER PRODUCTION ANALYSIS
# ---------------------------------------------------------------------------
render_section_header("LSTM Temporal Intelligence", "TEMPORAL WATER PRODUCTION ANALYSIS")

current_range = st.session_state.get("engineering_time_range", "Daily")
if current_range not in VALID_TIME_RANGES:
    current_range = "Daily"

time_range = st.radio(
    "Temporal Aggregation Granularity",
    options=list(VALID_TIME_RANGES),
    index=list(VALID_TIME_RANGES).index(current_range),
    horizontal=True,
    key="eng_time_range_radio",
)
st.session_state["engineering_time_range"] = time_range
context["engineering_time_range"] = time_range

lstm_res = get_lstm_predictions(time_range=time_range, context=context)

if not lstm_res.lstm_predictions_available:
    st.markdown(
        f"""
        <div class="awg-banner awg-banner-warn">
          <strong>ENGINEERING BACKEND INTEGRATION PENDING:</strong> {html.escape(lstm_res.message)}
          LSTM forecast values and MAE/RMSE/R² metrics remain pending (zero fabricated LSTM outputs).
        </div>
        """,
        unsafe_allow_html=True,
    )

if lstm_res.metrics is not None:
    m_obj = lstm_res.metrics
    m_cols = st.columns(4, gap="medium")
    metric_specs = [
        ("MAE", f"{m_obj.mae:.4f} {m_obj.target_unit}" if m_obj.mae is not None else "Pending"),
        ("RMSE", f"{m_obj.rmse:.4f} {m_obj.target_unit}" if m_obj.rmse is not None else "Pending"),
        ("R² Score", f"{m_obj.r2:.4f}" if m_obj.r2 is not None else "Pending"),
        ("Prediction Horizon", str(m_obj.prediction_horizon or "Pending")),
    ]
    for col, (label, val_txt) in zip(m_cols, metric_specs):
        with col:
            st.markdown(
                f"""
                <div class="awg-panel" style="padding:12px 14px;">
                  <div class="awg-metric-label">{html.escape(label)}</div>
                  <div style="font-size:1.25rem; font-weight:800; color:#0d1e29;">{html.escape(val_txt)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

st.plotly_chart(plot_lstm_water_production(lstm_res), use_container_width=True)

t_col1, t_col2 = st.columns(2, gap="large")
with t_col1:
    st.plotly_chart(plot_temporal_environment(lstm_res.historical_df, time_range), use_container_width=True)
with t_col2:
    st.plotly_chart(plot_temporal_machine_params(lstm_res.historical_df, time_range), use_container_width=True)

# ---------------------------------------------------------------------------
# FOOTER LINK CARD
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="awg-banner awg-banner-info" style="margin-top:16px;">
      <strong>Unified Explainability:</strong> Inspect live LSTM TimeSHAP and Engineering/LSTM SHAP
      attributions on Page 3 (Trustworthiness & Explainability).
    </div>
    """,
    unsafe_allow_html=True,
)
try:
    st.page_link("pages/3_Model_Trustworthiness.py", label="Open Unified SHAP Explainability (Page 3)")
except Exception:
    st.caption("Navigate to **Trustworthiness & Explainability** in the sidebar to view unified SHAP explainability.")
