"""Page 1: AWG Digital Twin — Location Selection, Rotary Knobs, Telemetry, and Animated Output."""

import streamlit as st

from components.charts import (
    plot_dataset_scatter,
    plot_dataset_timeseries,
    plot_machine_param_distributions,
)
from components.machine_knobs import render_machine_knob_panel
from components.map_component import (
    refresh_environmental_and_climate_data,
    render_location_selector_and_map,
)
from components.ui_chrome import render_section_header, render_top_header
from components.water_animation import render_water_production_visualizer
from components.weather_cards import render_telemetry_cards
from models.prediction_service import run_ml_prediction
from physics.thermodynamics import calculate_awg_thermodynamics
from utils.session_state import update_machine_params


render_top_header("Live Indian meteorological telemetry, four-axis thermal control deck, and condensation simulation")

if st.session_state.get("weather_status") == "NOT_FETCHED":
    with st.spinner("Connecting to Open-Meteo telemetry..."):
        refresh_environmental_and_climate_data(
            float(st.session_state["lat"]),
            float(st.session_state["lon"]),
        )

# ---------------------------------------------------------------------------
# TOP SPLIT: SECTION A (LEFT - MAP & LOCATION) | SECTION B (RIGHT - 4 KNOBS)
# ---------------------------------------------------------------------------
left_col, right_col = st.columns([1.25, 1.0], gap="large")

with left_col:
    render_section_header("Station & India Map", "Open-Meteo + Köppen-Geiger", compact=True)
    render_location_selector_and_map(map_height=390)

    koppen = st.session_state.get("koppen_data") or {}
    weather = st.session_state.get("weather_data") or {}
    climate_title = (
        f"{koppen.get('code', '')} — {koppen.get('name', '')}"
        if koppen.get("available")
        else koppen.get("name", "Climate classification unavailable")
    )
    st.markdown(
        f"""
        <div class="awg-station-bar">
          <div>
            <div class="awg-station-bar-title">
              {weather.get('weather_description', 'Awaiting fetch')} &middot;
              <span style="color:{'#1b6e44' if koppen.get('available') else '#9a5404'};">{climate_title}</span>
            </div>
            {f'<div class="awg-station-bar-detail">{koppen.get("description", "")}</div>' if koppen.get("available") else ''}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with right_col:
    render_section_header("Thermal Control Deck", "4-Axis Rotary Potentiometers", compact=True)
    bounds = st.session_state["machine_bounds"]
    machine_params = render_machine_knob_panel(
        st.session_state["machine_params"],
        bounds,
    )

    _, reset_col = st.columns([1.6, 1.0])
    with reset_col:
        if st.button("Reset Defaults", use_container_width=True, key="btn_reset_knobs"):
            update_machine_params(
                {k: float(bounds[k]["default"]) for k in ("Tevp", "Thot", "Tcold", "Th_TEC")},
                bump_knob_version=True,
            )
            st.rerun()

# ---------------------------------------------------------------------------
# COMPUTE REAL-TIME THERMODYNAMIC STATE & ML PREDICTION (IF CONNECTED)
# ---------------------------------------------------------------------------
weather_data = st.session_state.get("weather_data")
koppen_data = st.session_state.get("koppen_data")
specs = st.session_state.get("thermo_specs", {})

model_status, ml_out = run_ml_prediction(weather_data, machine_params)
st.session_state["ml_prediction"] = ml_out

thermo_res = calculate_awg_thermodynamics(
    ambient_temp_c=(weather_data or {}).get("ambient_temp_c"),
    relative_humidity_pct=(weather_data or {}).get("relative_humidity_pct"),
    pressure_mmhg=(weather_data or {}).get("pressure_mmhg"),
    tevp_c=machine_params["Tevp"],
    thot_c=machine_params["Thot"],
    tcold_c=machine_params["Tcold"],
    th_tec_c=machine_params["Th_TEC"],
    dew_point_c=(weather_data or {}).get("dew_point_c"),
    air_mass_flow_kg_s=specs.get("air_mass_flow_kg_s"),
    volumetric_airflow_m3_h=specs.get("volumetric_airflow_m3_h"),
    cooling_capacity_kw=specs.get("cooling_capacity_kw"),
    system_efficiency=specs.get("system_efficiency"),
    operation_hours=float(specs.get("operation_hours", 1.0)),
)
st.session_state["thermo_result"] = thermo_res

if model_status.is_connected and ml_out.success and ml_out.predicted_water_litres is not None:
    op_hrs = max(float(specs.get("operation_hours", 1.0)), 1e-6)
    output_semantics = getattr(model_status, "output_semantics", "unknown")
    interval_h = getattr(model_status, "measurement_interval_hours", None)
    if output_semantics == "rate_l_per_h":
        display_rate = float(ml_out.predicted_water_litres)
        display_output = round(display_rate * op_hrs, 4)
    elif output_semantics == "per_interval_l" and interval_h and interval_h > 0:
        display_rate = round(float(ml_out.predicted_water_litres) / float(interval_h), 4)
        display_output = round(display_rate * op_hrs, 4)
    else:
        display_output = float(ml_out.predicted_water_litres)
        display_rate = display_output / op_hrs
    prod_status = "ML ACTIVE" if display_output > 0 else "ZERO YIELD"
else:
    display_output = None
    display_rate = None
    prod_status = "MODEL PENDING"

st.session_state["current_water_output"] = display_output

if thermo_res.frost_risk:
    op_cond = "FROST RISK (< 0 °C)"
elif thermo_res.condensation_possible:
    op_cond = "CONDENSING"
elif weather_data:
    op_cond = "ABOVE DEW POINT"
else:
    op_cond = "NO TELEMETRY"

# ---------------------------------------------------------------------------
# ENVIRONMENTAL TELEMETRY & WATER PRODUCTION VISUALIZATION
# ---------------------------------------------------------------------------
render_section_header("Atmospheric & Machine Telemetry", "8-Channel Sensor Array")
render_telemetry_cards(weather_data, koppen_data, machine_params)

render_section_header("Condensation & Cistern Simulation", "Real-Time Cutaway Console")

if not model_status.is_connected:
    st.markdown(
        """
        <div class="awg-banner awg-banner-warn">
          <strong>PHYSICS-BASED MODEL INTEGRATION PENDING:</strong> Connect the teammate's physics-based
          ML model to activate water production simulation. No predicted output is fabricated while disconnected.
        </div>
        """,
        unsafe_allow_html=True,
    )
elif display_output == 0.0 and weather_data and not thermo_res.condensation_possible:
    dp_val = weather_data.get("dew_point_c")
    dp_hint = f"{dp_val:.1f} °C" if dp_val is not None else "the ambient dew point"
    st.markdown(
        f"""
        <div class="awg-banner awg-banner-warn">
          <strong>NO CONDENSATION AT CURRENT SETPOINT:</strong> Evaporator temperature
          <code>Tevp = {machine_params['Tevp']:.1f} °C</code> is at or above dew point
          (<code>{dp_hint}</code>). Lower <code>Tevp</code> below <code>{dp_hint}</code> to initiate water condensation.
        </div>
        """,
        unsafe_allow_html=True,
    )

render_water_production_visualizer(
    predicted_litres=display_output,
    production_rate_l_h=display_rate,
    operating_condition=op_cond,
    production_status=prod_status,
    model_connected=model_status.is_connected,
    condensation_possible=thermo_res.condensation_possible,
    extractable_moisture_g_kg=thermo_res.psychrometrics.get("extractable_moisture_g_kg"),
    tevp_c=machine_params["Tevp"],
    dew_point_c=(weather_data or {}).get("dew_point_c"),
)

# ---------------------------------------------------------------------------
# HISTORICAL REFERENCE DATASET (AWG_Dataset_clean.csv)
# ---------------------------------------------------------------------------
with st.expander("Historical Dataset Analytics (AWG_Dataset_clean.csv)", expanded=False):
    ds = st.session_state.get("dataset_result")
    if ds is None or not ds.available or ds.clean_df is None:
        st.info(ds.status_message if ds else "AWG_Dataset_clean.csv not loaded.")
    else:
        m1, m2, m3 = st.columns(3)
        m1.metric("Total Records", f"{ds.total_records:,}")
        m2.metric("Valid Records", f"{ds.valid_records:,}")
        m3.metric("Flagged Outliers", f"{ds.total_records - ds.valid_records:,}")

        tab_charts, tab_audit = st.tabs(["Historical Charts", "Cleaning Audit"])
        clean_df = ds.clean_df[~ds.clean_df["is_physically_suspicious"]]

        with tab_charts:
            st.plotly_chart(plot_dataset_timeseries(clean_df), use_container_width=True)
            sc1, sc2 = st.columns(2)
            with sc1:
                st.plotly_chart(
                    plot_dataset_scatter(clean_df, "relative_humidity", "Relative Humidity (%)", "#0284c7"),
                    use_container_width=True,
                )
            with sc2:
                st.plotly_chart(
                    plot_dataset_scatter(clean_df, "ambient_temp", "Ambient Temperature (°C)", "#ea580c"),
                    use_container_width=True,
                )
            sc3, sc4 = st.columns(2)
            with sc3:
                st.plotly_chart(
                    plot_dataset_scatter(clean_df, "solar_radiation", "Solar Radiation (W/m²)", "#d97706"),
                    use_container_width=True,
                )
            with sc4:
                st.plotly_chart(plot_machine_param_distributions(clean_df), use_container_width=True)

        with tab_audit:
            st.dataframe(ds.cleaning_log, use_container_width=True)
            c_miss, c_out = st.columns(2)
            with c_miss:
                st.dataframe(ds.missing_summary, use_container_width=True)
            with c_out:
                st.dataframe(ds.outlier_summary, use_container_width=True)
