"""Page 2: Reverse AWG Simulation & Goal-Based Optimization Engine."""

from datetime import datetime, time as dt_time, timedelta
import json
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from components.charts import (
    plot_production_trajectory,
    plot_shap_feature_importance,
    plot_shap_local_waterfall,
    plot_shap_summary_beeswarm,
    plot_timeshap_cell_heatmap,
    plot_timeshap_event_importance,
    plot_top5_environmental_radar,
    plot_top5_machine_settings,
    plot_top5_rate_and_time,
)
from components.map_component import build_india_optimization_map
from components.param_cards import render_recommended_parameter_cards
from components.ui_chrome import render_section_header, render_top_header
from models.explainability import FEATURE_HUMAN_LABELS, compute_shap_explanations
from models.model_interface import get_active_model_adapter
from models.reverse_optimizer import (
    LocationOptimizationResult,
    ReverseOptimizationReport,
    run_reverse_awg_optimization,
    simulate_production_trajectory,
)
from services.india_locations import (
    INDIAN_CANDIDATE_LOCATIONS,
    IndianCandidateLocation,
    resolve_location_koppen,
)
from services.weather_service import fetch_batch_realtime_weather
from utils.session_state import set_selected_location, update_machine_params


@st.cache_data(ttl=600, show_spinner=False)
def _fetch_all_india_weather_cached(forecast_days: int = 3) -> Dict[str, Any]:
    """Fetch live Open-Meteo current observations + hourly forecasts for 20 Indian cities."""
    coords = [(loc.lat, loc.lon) for loc in INDIAN_CANDIDATE_LOCATIONS]
    results = fetch_batch_realtime_weather(coords, forecast_days=forecast_days)
    records: List[Dict[str, Any]] = []
    errors: List[str] = []

    for loc, w_res in zip(INDIAN_CANDIDATE_LOCATIONS, results):
        koppen = resolve_location_koppen(loc)
        if w_res.success:
            w_dict: Optional[Dict[str, Any]] = {
                "ambient_temp_c": w_res.ambient_temp_c,
                "relative_humidity_pct": w_res.relative_humidity_pct,
                "wind_speed_ms": w_res.wind_speed_ms,
                "pressure_hpa": w_res.pressure_hpa,
                "pressure_mmhg": w_res.pressure_mmhg,
                "solar_radiation_wm2": w_res.solar_radiation_wm2,
                "dew_point_c": w_res.dew_point_c,
                "weather_description": w_res.weather_description,
                "observation_time": w_res.observation_time,
                "timezone": w_res.timezone,
                "fetched_at_utc": w_res.fetched_at_utc,
                "hourly_series": w_res.hourly_series,
                "data_source": "OPEN_METEO_CURRENT_AND_FORECAST",
            }
        else:
            w_dict = None
            if w_res.error:
                errors.append(f"{loc.name}: {w_res.error}")
        records.append({"loc_id": loc.location_id, "weather": w_dict, "koppen": koppen})

    return {"records": records, "errors": errors}


@st.cache_data(ttl=600, show_spinner=False)
def _compute_cached_shap(
    weather_json: str,
    params_json: str,
    model_version_tag: str,
) -> Any:
    """Compute SHAP attributions once per (location weather, machine params, model) tuple."""
    w_dict = json.loads(weather_json)
    m_dict = json.loads(params_json)
    ds_res = st.session_state.get("dataset_result")
    bg_df = (
        ds_res.clean_df[~ds_res.clean_df["is_physically_suspicious"]]
        if (ds_res and ds_res.available and ds_res.clean_df is not None)
        else None
    )
    return compute_shap_explanations(
        weather_data=w_dict,
        machine_params=m_dict,
        background_df=bg_df,
    )


def _assemble_location_records(
    cached_payload: Dict[str, Any],
) -> List[Tuple[IndianCandidateLocation, Optional[Dict[str, Any]], Dict[str, Any]]]:
    loc_by_id = {loc.location_id: loc for loc in INDIAN_CANDIDATE_LOCATIONS}
    out: List[Tuple[IndianCandidateLocation, Optional[Dict[str, Any]], Dict[str, Any]]] = []
    for entry in cached_payload.get("records", []):
        loc = loc_by_id.get(entry["loc_id"])
        if loc is not None:
            out.append((loc, entry["weather"], entry["koppen"]))
    return out


def _tier_badge_html(tier: str) -> str:
    mapping = {
        "SUITABLE": ("awg-tier-green", "Suitable"),
        "MODERATELY_SUITABLE": ("awg-tier-yellow", "Moderately Suitable"),
        "UNSUITABLE": ("awg-tier-red", "Unsuitable"),
        "MODEL_PENDING": ("awg-tier-pending", "Model Pending"),
    }
    cls_name, label = mapping.get(tier, ("awg-tier-pending", tier))
    return f'<span class="awg-tier-tag {cls_name}">{label}</span>'


def _build_top5_table(top_five: List[LocationOptimizationResult], model_connected: bool) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for res in top_five:
        w = res.weather_data or {}
        k = res.koppen or {}
        if model_connected and res.best_config and res.best_config.params:
            p = res.best_config.params
            cfg_str = f"Tevp {p['Tevp']:.1f}°C | Thot {p['Thot']:.1f}°C | Tcold {p['Tcold']:.1f}°C | Th,TEC {p['Th_TEC']:.1f}°C"
            prod_str = (
                f"{res.estimated_horizon_output_l:.2f} L ({res.estimated_hourly_rate_l_h:.3f} L/h)"
                if res.estimated_horizon_output_l is not None and res.estimated_hourly_rate_l_h is not None
                else "N/A"
            )
            time_str = res.time_estimate.formatted_duration if res.time_estimate else "N/A"
            rank_val = res.rank if res.rank is not None else "—"
        else:
            cfg_str = "MODEL INTEGRATION PENDING"
            prod_str = "MODEL INTEGRATION PENDING"
            time_str = "MODEL INTEGRATION PENDING"
            rank_val = "—"

        rows.append({
            "Rank": rank_val,
            "Location Name": f"{res.location.name}, {res.location.state}",
            "Climate Classification": f"{k.get('code', '—')} — {k.get('name', 'Unavailable')}",
            "Relative Humidity (%)": f"{w['relative_humidity_pct']:.0f}%" if w.get("relative_humidity_pct") is not None else "—",
            "Ambient Temp (°C)": f"{w['ambient_temp_c']:.1f} °C" if w.get("ambient_temp_c") is not None else "—",
            "Estimated Water Production": prod_str,
            "Estimated Production Time": time_str,
            "Required Machine Configuration": cfg_str,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# PAGE HEADER & MODEL CONNECTION CHECK
# ---------------------------------------------------------------------------
render_top_header("Goal-based reverse optimization across 20 Indian meteorological stations with LSTM & TimeSHAP attribution")

adapter = get_active_model_adapter()
model_status = adapter.get_status()

if not model_status.is_connected:
    st.markdown(
        """
        <div class="awg-banner awg-banner-warn">
          <strong>PHYSICS-BASED MODEL INTEGRATION PENDING:</strong> The teammate's physics-based ML model
          is not connected yet. Live Indian weather and Köppen-Geiger climate data are active below,
          while water production predictions, optimal setpoints, suitability rankings, production times,
          and SHAP attributions remain explicitly pending (zero fabricated values).
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# SECTION 1 — WATER REQUIREMENT INPUT
# ---------------------------------------------------------------------------
render_section_header("Water Requirement Target", "Reverse Optimization Engine", compact=True)

col_slider, col_readout = st.columns([2.2, 1.0], gap="large")
with col_slider:
    target_litres = st.slider(
        "Target Water Requirement (Litres)",
        min_value=0.0,
        max_value=20.0,
        value=float(st.session_state.get("target_water_litres", 5.0)),
        step=0.5,
        format="%.1f L",
        key="slider_target_water_litres",
    )
    st.session_state["target_water_litres"] = float(target_litres)

    ctrl1, ctrl2, ctrl3 = st.columns([1.2, 1.4, 1.0])
    with ctrl1:
        horizon_hours = st.selectbox(
            "Operating Horizon",
            options=[12, 24, 48],
            index=[12, 24, 48].index(int(st.session_state.get("reverse_eval_horizon_hours", 24))),
            format_func=lambda h: f"{h} Hours Forecast",
            key="sel_reverse_horizon",
        )
        st.session_state["reverse_eval_horizon_hours"] = int(horizon_hours)
    with ctrl2:
        domain_choice = st.selectbox(
            "Parameter Search Domain",
            options=["Validated + Extended Cooling (with Warnings)", "Strict Dataset Bounds Only"],
            index=0 if st.session_state.get("reverse_allow_extended_cooling", True) else 1,
            key="sel_reverse_domain",
        )
        allow_extended = domain_choice.startswith("Validated + Extended")
        st.session_state["reverse_allow_extended_cooling"] = allow_extended
    with ctrl3:
        st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
        find_clicked = st.button(
            "Find Optimal Configuration",
            use_container_width=True,
            key="btn_find_optimal_awg",
        )

with col_readout:
    fill_bar_pct = min(100.0, (target_litres / 20.0) * 100.0)
    st.markdown(
        f"""
        <div class="awg-hero-card">
          <div>
            <div class="awg-hero-label">Target Water Requirement</div>
            <div class="awg-hero-readout">{target_litres:.1f} L</div>
          </div>
          <div>
            <div class="awg-bar-track">
              <div class="awg-bar-fill" style="width:{fill_bar_pct:.1f}%;"></div>
            </div>
            <div style="font-size:0.86rem; color:#9eb3c2;">
              Horizon: <strong style="color:#edf2f4;">{horizon_hours} h</strong> &middot; Model: <strong style="color:#edf2f4;">{model_status.model_name}</strong>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

refresh_col, info_col = st.columns([1.0, 3.2])
with refresh_col:
    if st.button("Refresh Live Weather", use_container_width=True, key="btn_refresh_batch_weather"):
        _fetch_all_india_weather_cached.clear()
        st.rerun()

with st.spinner("Fetching live Open-Meteo telemetry across India and running model evaluation..."):
    weather_payload = _fetch_all_india_weather_cached(forecast_days=3)

if weather_payload.get("errors"):
    with st.expander(f"Weather API Partial Notices ({len(weather_payload['errors'])})", expanded=False):
        for err_msg in weather_payload["errors"]:
            st.warning(err_msg)

location_records = _assemble_location_records(weather_payload)
ds_res = st.session_state.get("dataset_result")
dataset_ranges = ds_res.parameter_ranges if (ds_res and ds_res.available) else None

report: ReverseOptimizationReport = run_reverse_awg_optimization(
    target_litres=target_litres,
    location_weather_records=location_records,
    current_machine_params=st.session_state["machine_params"],
    machine_bounds=st.session_state["machine_bounds"],
    dataset_ranges=dataset_ranges,
    horizon_hours=horizon_hours,
    allow_extended_cooling=allow_extended,
    adapter=adapter,
)
st.session_state["reverse_optimization_report"] = report

if find_clicked:
    if report.model_connected and report.all_locations:
        st.session_state["reverse_selected_location_id"] = report.all_locations[0].location.location_id
    st.toast(
        f"Evaluated {len(report.all_locations)} Indian locations ({report.evaluated_candidates_per_location} candidate states/city)."
    )

with info_col:
    ts_str = report.weather_fetched_at_utc or "Unavailable"
    st.markdown(
        f"""
        <div class="awg-banner awg-banner-info" style="margin:0;">
          <strong>Data Provenance:</strong> Current conditions from Open-Meteo <code>current</code> telemetry
          (fetched {ts_str}) &middot; Time-step integration uses Open-Meteo <code>hourly</code> forecast ({horizon_hours}h)
          &middot; Climate zones from Köppen-Geiger reference (Beck et al. 2018).
        </div>
        """,
        unsafe_allow_html=True,
    )

if report.status_label == "TARGET WATER OUTPUT NOT FEASIBLE UNDER CURRENT CONDITIONS":
    suggestions_html = "".join(f"<li>{s}</li>" for s in report.alternative_suggestions)
    st.markdown(
        f"""
        <div class="awg-banner-danger">
          <div style="font-weight:800; font-size:0.95rem; letter-spacing:0.03em;">
            TARGET WATER OUTPUT NOT FEASIBLE UNDER CURRENT CONDITIONS
          </div>
          <div style="font-size:0.85rem; margin:6px 0;">
            {report.infeasibility_explanation or ''}
          </div>
          <ul style="margin:4px 0 0 18px; font-size:0.83rem;">{suggestions_html}</ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

# Resolve currently selected location safely
loc_lookup: Dict[str, LocationOptimizationResult] = {
    res.location.location_id: res for res in report.all_locations
}
default_loc_id = (
    report.top_five[0].location.location_id
    if report.top_five
    else (report.all_locations[0].location.location_id if report.all_locations else None)
)
selected_id = st.session_state.get("reverse_selected_location_id")
if selected_id not in loc_lookup:
    selected_id = default_loc_id
    st.session_state["reverse_selected_location_id"] = selected_id

# ---------------------------------------------------------------------------
# SECTION 2 — GEOGRAPHICAL LOCATION OPTIMIZATION
# ---------------------------------------------------------------------------
render_section_header("Geographical Location Optimization", f"{len(report.all_locations)} Indian Stations")

map_col, table_col = st.columns([1.05, 1.25], gap="large")

with map_col:
    opt_map = build_india_optimization_map(
        location_results=report.all_locations,
        selected_location_id=selected_id,
        model_connected=report.model_connected,
    )
    map_event = st_folium(
        opt_map,
        height=410,
        width=None,
        returned_objects=["last_object_clicked_tooltip"],
        key="reverse_india_opt_map",
    )
    clicked_tooltip = (map_event or {}).get("last_object_clicked_tooltip")
    if clicked_tooltip:
        for cand in report.all_locations:
            if str(clicked_tooltip).startswith(f"{cand.location.name} ("):
                if cand.location.location_id != selected_id:
                    st.session_state["reverse_selected_location_id"] = cand.location.location_id
                    st.rerun()
                break

    st.markdown(
        """
        <div class="awg-panel-recessed" style="padding:12px 16px; display:flex; flex-wrap:wrap; gap:16px; font-size:0.86rem;">
          <span><strong style="color:#1b6e44;">&#9632; Suitable:</strong> Meets target in horizon</span>
          <span><strong style="color:#9a5404;">&#9632; Moderate:</strong> Partial yield</span>
          <span><strong style="color:#a81e22;">&#9632; Unsuitable:</strong> Zero / negligible yield</span>
          <span><strong style="color:#005288;">&#9635; Ring:</strong> Active station</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

with table_col:
    st.markdown("**Top 5 Candidate Locations**")
    top5_df = _build_top5_table(report.top_five, report.model_connected)
    st.dataframe(top5_df, use_container_width=True, hide_index=True, height=235)

    all_ids = [r.location.location_id for r in report.all_locations]
    def _format_loc_option(lid: str) -> str:
        r = loc_lookup[lid]
        if report.model_connected and r.rank is not None:
            rate_s = f"{r.estimated_hourly_rate_l_h:.3f} L/h" if r.estimated_hourly_rate_l_h is not None else "—"
            return f"#{r.rank} {r.location.name}, {r.location.state} ({r.koppen.get('code', '—')} | {rate_s})"
        return f"{r.location.name}, {r.location.state} ({r.koppen.get('code', '—')})"

    chosen_idx = all_ids.index(selected_id) if selected_id in all_ids else 0
    picked_id = st.selectbox(
        "Select a Location to Inspect & Configure",
        options=all_ids,
        index=chosen_idx,
        format_func=_format_loc_option,
        key="sel_inspect_location_id",
    )
    if picked_id != st.session_state.get("reverse_selected_location_id"):
        st.session_state["reverse_selected_location_id"] = picked_id
        selected_id = picked_id
        st.rerun()

selected_res = loc_lookup[selected_id]
sel_w = selected_res.weather_data or {}
sel_k = selected_res.koppen or {}

st.markdown(
    f"""
    <div class="awg-panel-cyan" style="padding:16px 20px; margin-bottom:14px;">
      <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:10px;">
        <div>
          <span style="font-size:1.15rem; font-weight:800; color:#0d1e29;">
            {selected_res.location.name}, {selected_res.location.state}
          </span>
          <span style="font-size:0.9rem; color:#445866; margin-left:10px;">
            {sel_k.get('code', '—')} &mdash; {sel_k.get('name', '')}
          </span>
        </div>
        {_tier_badge_html(selected_res.suitability_tier)}
      </div>
      <div style="font-size:0.9rem; color:#0d1e29; margin-top:10px; display:flex; flex-wrap:wrap; gap:18px; font-variant-numeric:tabular-nums;">
        <span><span style="color:#445866;">Temp</span> <strong>{sel_w.get('ambient_temp_c', '—')} °C</strong></span>
        <span><span style="color:#445866;">RH</span> <strong>{sel_w.get('relative_humidity_pct', '—')}%</strong></span>
        <span><span style="color:#445866;">Dew Pt</span> <strong>{sel_w.get('dew_point_c', '—')} °C</strong></span>
        <span><span style="color:#445866;">Pressure</span> <strong>{sel_w.get('pressure_mmhg', '—')} mmHg</strong></span>
        <span><span style="color:#445866;">Solar</span> <strong>{sel_w.get('solar_radiation_wm2', '—')} W/m²</strong></span>
        <span><span style="color:#445866;">Wind</span> <strong>{sel_w.get('wind_speed_ms', '—')} m/s</strong></span>
        <span><span style="color:#445866;">Obs</span> <strong>{sel_w.get('observation_time', '—')}</strong></span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# SECTION 3 — REQUIRED MACHINE PARAMETER CONFIGURATION
# ---------------------------------------------------------------------------
render_section_header(
    "Required Machine Parameter Configuration",
    selected_res.location.name.upper(),
)

rec_cfg = selected_res.best_config
valid_ranges = (
    rec_cfg.valid_ranges
    if rec_cfg
    else {
        k: {"min": float(st.session_state["machine_bounds"][k]["min"]), "max": float(st.session_state["machine_bounds"][k]["max"])}
        for k in ("Tevp", "Thot", "Tcold", "Th_TEC")
    }
)
ds_bounds_display = (
    rec_cfg.dataset_ranges
    if rec_cfg
    else {
        k: {
            "min": float(st.session_state["machine_bounds"][k].get("dataset_min", st.session_state["machine_bounds"][k]["min"])),
            "max": float(st.session_state["machine_bounds"][k].get("dataset_max", st.session_state["machine_bounds"][k]["max"])),
        }
        for k in ("Tevp", "Thot", "Tcold", "Th_TEC")
    }
)

render_recommended_parameter_cards(
    recommended_params=rec_cfg.params if rec_cfg else None,
    current_params=st.session_state["machine_params"],
    valid_ranges=valid_ranges,
    dataset_ranges=ds_bounds_display,
    model_connected=report.model_connected,
)

if rec_cfg and rec_cfg.extrapolation_warnings:
    for warn_msg in rec_cfg.extrapolation_warnings:
        st.warning(warn_msg)

apply_col1, apply_col2, apply_col3 = st.columns([1.4, 1.6, 1.0])
with apply_col1:
    sync_loc_to_p1 = st.checkbox(
        "Also apply selected location & live weather to Page 1",
        value=True,
        key="chk_sync_loc_p1",
    )
with apply_col2:
    can_apply = bool(report.model_connected and rec_cfg and rec_cfg.params)
    if st.button(
        "APPLY RECOMMENDED SETTINGS",
        use_container_width=True,
        disabled=not can_apply,
        key="btn_apply_recommended_settings",
    ):
        update_machine_params(rec_cfg.params, bump_knob_version=True)
        if sync_loc_to_p1 and selected_res.weather_data:
            set_selected_location(
                lat=selected_res.location.lat,
                lon=selected_res.location.lon,
                name=f"{selected_res.location.name}, {selected_res.location.state}, India",
                admin1=selected_res.location.state,
                country="India",
            )
            st.session_state["weather_data"] = selected_res.weather_data
            st.session_state["koppen_data"] = selected_res.koppen
            st.session_state["weather_status"] = "CONNECTED"
            st.session_state["weather_last_updated"] = selected_res.weather_data.get("fetched_at_utc")
        st.success(
            f"Applied recommended setpoints for {selected_res.location.name} to Page 1 machine knobs."
        )
with apply_col3:
    try:
        st.page_link("pages/1_AWG_Digital_Twin.py", label="Open Page 1 Controls", use_container_width=True)
    except Exception:
        st.caption("Use the sidebar to switch to **AWG Digital Twin**.")

# ---------------------------------------------------------------------------
# SECTION 4 — PRODUCTION TIME ESTIMATION
# ---------------------------------------------------------------------------
render_section_header("Production Time Estimation", "TIME-STEP FORECAST INTEGRATION")

if not report.model_connected:
    st.markdown(
        """
        <div class="awg-panel">
          <div class="awg-metric-label">MODEL INTEGRATION PENDING</div>
          <div style="color:#475569; font-size:0.86rem;">
            Production rate and completion time estimation require the connected physics-based ML model.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    st_col1, st_col2, st_col3 = st.columns([1.1, 1.1, 1.8])
    with st_col1:
        use_custom_start = st.checkbox("Specify Start Time", value=False, key="chk_custom_start_time")
    with st_col2:
        default_t = dt_time(datetime.now().hour, 0)
        start_time_input = st.time_input(
            "Starting Time (Local)",
            value=default_t,
            disabled=not use_custom_start,
            key="input_start_time",
        )

    start_offset = 0
    if use_custom_start and sel_w.get("hourly_series"):
        target_hr = start_time_input.hour
        for idx, h_row in enumerate(sel_w["hourly_series"][:24]):
            try:
                if datetime.fromisoformat(str(h_row["time"])).hour == target_hr:
                    start_offset = idx
                    break
            except ValueError:
                pass

    active_params = (rec_cfg.params if (rec_cfg and rec_cfg.params) else st.session_state["machine_params"])
    time_est = (
        simulate_production_trajectory(
            weather_data=selected_res.weather_data,
            machine_params=active_params,
            target_litres=target_litres,
            horizon_hours=horizon_hours,
            start_hour_offset=start_offset,
            adapter=adapter,
        )
        if start_offset > 0 or selected_res.time_estimate is None
        else selected_res.time_estimate
    )

    with st_col3:
        if time_est.available and time_est.estimated_hours is not None:
            start_dt = datetime.combine(datetime.today(), start_time_input if use_custom_start else datetime.now().time())
            comp_dt = start_dt + timedelta(hours=float(time_est.estimated_hours))
            st.markdown(
                f"""
                <div class="awg-panel" style="padding:10px 14px; margin:0;">
                  <span style="font-size:0.78rem; color:#475569;">Estimated Schedule:</span>
                  <strong style="margin-left:6px;">Start {start_dt.strftime('%d %b %H:%M')}</strong>
                  &rarr;
                  <strong style="color:#0284c7;">Expected Completion {comp_dt.strftime('%d %b %H:%M')}</strong>
                </div>
                """,
                unsafe_allow_html=True,
            )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("WATER REQUIREMENT", f"{target_litres:.1f} L")
    est_hours_lbl = (
        f"{time_est.formatted_duration} ({time_est.estimated_hours:.2f} HOURS)"
        if time_est.estimated_hours is not None
        else "NOT FEASIBLE"
    )
    k2.metric("ESTIMATED PRODUCTION TIME", est_hours_lbl)
    rate_lbl = (
        f"{time_est.effective_avg_rate_l_per_h:.3f} LITRES/HOUR"
        if time_est.effective_avg_rate_l_per_h is not None
        else "N/A"
    )
    k3.metric("EXPECTED PRODUCTION RATE", rate_lbl)
    k4.metric(
        f"{time_est.horizon_hours}H FORECAST ACCUMULATION",
        f"{time_est.horizon_cumulative_litres:.2f} L"
        if time_est.horizon_cumulative_litres is not None
        else "N/A",
    )

    if target_litres > 0 and time_est.horizon_cumulative_litres is not None:
        prog_ratio = min(1.0, max(0.0, time_est.horizon_cumulative_litres / target_litres))
        st.progress(
            prog_ratio,
            text=f"Forecast Horizon Accumulation Progress: {time_est.horizon_cumulative_litres:.2f} L / {target_litres:.1f} L ({prog_ratio * 100:.0f}%)",
        )

    if time_est.trajectory_df is not None and not time_est.trajectory_df.empty:
        st.plotly_chart(
            plot_production_trajectory(
                trajectory_df=time_est.trajectory_df,
                target_litres=target_litres,
                estimated_hours=time_est.estimated_hours,
                location_name=selected_res.location.name,
            ),
            use_container_width=True,
        )

    st.caption(f"Method: `{time_est.calculation_method}` — {time_est.disclaimer}")

# ---------------------------------------------------------------------------
# SECTION 5 — LOCATION COMPARISON DASHBOARD (TOP 5)
# ---------------------------------------------------------------------------
render_section_header("Location Comparison", "TOP 5 RANKED LOCATIONS")

if not report.model_connected:
    st.info("Location comparison visualizations will populate once the physics-based ML model is connected.")
elif report.top_five:
    c_left, c_right = st.columns([1.25, 1.0], gap="large")
    with c_left:
        st.plotly_chart(
            plot_top5_rate_and_time(report.top_five, target_litres),
            use_container_width=True,
        )
        st.plotly_chart(
            plot_top5_machine_settings(report.top_five),
            use_container_width=True,
        )
    with c_right:
        st.plotly_chart(
            plot_top5_environmental_radar(report.top_five),
            use_container_width=True,
        )

        rank_rows = []
        for r in report.top_five:
            sb = r.score_breakdown
            rank_rows.append({
                "Rank": f"#{r.rank}",
                "Location": r.location.name,
                "Climate": r.koppen.get("code", "—"),
                "Score": r.composite_score,
                "Target (40)": sb.get("target_achievement"),
                "Time (30)": sb.get("production_time"),
                "Physics (15)": sb.get("physical_feasibility"),
                "Env (15)": sb.get("environmental_suitability"),
            })
        st.markdown("**Multi-Criteria Ranking Breakdown (0–100)**")
        st.dataframe(pd.DataFrame(rank_rows), use_container_width=True, hide_index=True)

    st.markdown("**Inspect Any Top-5 Location**")
    btn_cols = st.columns(len(report.top_five))
    for bcol, r in zip(btn_cols, report.top_five):
        with bcol:
            if st.button(
                f"#{r.rank} {r.location.name}",
                use_container_width=True,
                key=f"btn_inspect_top5_{r.location.location_id}",
            ):
                st.session_state["reverse_selected_location_id"] = r.location.location_id
                st.rerun()

# ---------------------------------------------------------------------------
# SECTION 6 — EXPLAINABLE AI (TIMESHAP)
# ---------------------------------------------------------------------------
render_section_header("Explainable AI (TimeSHAP)", f"TEMPORAL & FEATURE ATTRIBUTION — {selected_res.location.name.upper()}")

if not report.model_connected:
    st.markdown(
        """
        <div class="awg-panel">
          <div class="awg-metric-label">PHYSICS-BASED MODEL INTEGRATION PENDING</div>
          <div style="color:#475569; font-size:0.86rem;">
            TimeSHAP temporal and feature attributions are disabled until the physics-based LSTM
            model is connected. No attribution values are fabricated.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
elif selected_res.weather_data and rec_cfg and rec_cfg.params:
    with st.spinner("Computing TimeSHAP temporal & feature attributions..."):
        shap_res = _compute_cached_shap(
            weather_json=json.dumps(selected_res.weather_data, sort_keys=True),
            params_json=json.dumps(rec_cfg.params, sort_keys=True),
            model_version_tag=f"{model_status.model_name}:{model_status.model_version}",
        )

    if not shap_res.available:
        st.markdown(
            f"""
            <div class="awg-panel">
              <div class="awg-metric-label">{shap_res.status_label}</div>
              <div style="color:#475569; font-size:0.86rem;">{shap_res.message}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        ex1, ex2, ex3 = st.columns(3, gap="medium")
        with ex1:
            st.markdown("**Why This Location Is Suitable**")
            for line in shap_res.location_suitability_reasons:
                st.markdown(f"- {line}")
            for line in selected_res.suitability_reasons:
                st.markdown(f"- {line}")
        with ex2:
            st.markdown("**Why Recommended Settings Are Preferable**")
            for line in shap_res.config_preference_reasons:
                st.markdown(f"- {line}")
        with ex3:
            st.markdown("**Limiting Factors**")
            for line in shap_res.limiting_factor_reasons:
                st.markdown(f"- {line}")
            for line in selected_res.limiting_factors:
                st.markdown(f"- {line}")

        sub_env, sub_mach = st.columns(2, gap="large")
        with sub_env:
            if shap_res.env_importance_df is not None and not shap_res.env_importance_df.empty:
                st.markdown("**Most Influential Environmental Parameters**")
                st.dataframe(
                    shap_res.env_importance_df[["label", "feature_value", "mean_abs_shap", "local_shap"]].rename(
                        columns={
                            "label": "Environmental Driver",
                            "feature_value": "Current Value",
                            "mean_abs_shap": "Mean |TimeSHAP| (L/h)",
                            "local_shap": "Local TimeSHAP (L/h)",
                        }
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
        with sub_mach:
            if shap_res.machine_importance_df is not None and not shap_res.machine_importance_df.empty:
                st.markdown("**Most Influential Machine Parameters**")
                st.dataframe(
                    shap_res.machine_importance_df[["label", "feature_value", "mean_abs_shap", "local_shap"]].rename(
                        columns={
                            "label": "Machine Parameter",
                            "feature_value": "Setpoint (°C)",
                            "mean_abs_shap": "Mean |TimeSHAP| (L/h)",
                            "local_shap": "Local TimeSHAP (L/h)",
                        }
                    ),
                    use_container_width=True,
                    hide_index=True,
                )

        if getattr(shap_res, "temporal_reasons", None):
            st.markdown("**Temporal Attribution Insights (TimeSHAP)**")
            for t_line in shap_res.temporal_reasons:
                st.markdown(f"- {t_line}")

        ts_ev = getattr(shap_res, "event_importance_df", None)
        ts_cell = getattr(shap_res, "cell_importance_df", None)
        if (ts_ev is not None and not ts_ev.empty) or (ts_cell is not None and not ts_cell.empty):
            t1, t2 = st.columns(2)
            with t1:
                if ts_ev is not None and not ts_ev.empty:
                    st.plotly_chart(plot_timeshap_event_importance(ts_ev), use_container_width=True)
            with t2:
                if ts_cell is not None and not ts_cell.empty:
                    st.plotly_chart(plot_timeshap_cell_heatmap(ts_cell, FEATURE_HUMAN_LABELS), use_container_width=True)

        sh1, sh2 = st.columns(2)
        with sh1:
            st.plotly_chart(plot_shap_feature_importance(shap_res.global_importance_df), use_container_width=True)
        with sh2:
            st.plotly_chart(plot_shap_local_waterfall(shap_res.global_importance_df), use_container_width=True)

        with st.expander("Global TimeSHAP Summary Distribution", expanded=False):
            st.plotly_chart(
                plot_shap_summary_beeswarm(
                    shap_res.summary_shap_matrix,
                    shap_res.summary_feature_df,
                    FEATURE_HUMAN_LABELS,
                ),
                use_container_width=True,
            )
