"""Page 3: Model Trustworthiness, Physical Law Verification & Thermodynamic Validation."""

import html
import json
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st

from components.charts import (
    plot_sensitivity_sweep,
    plot_shap_feature_importance,
    plot_shap_impact_ranking,
    plot_shap_local_waterfall,
    plot_shap_summary_beeswarm,
    plot_timeshap_cell_heatmap,
    plot_timeshap_event_importance,
    plot_two_sided_comparison_bar,
)
from components.map_component import refresh_environmental_and_climate_data
from components.ui_chrome import render_section_header, render_top_header
from models.explainability import FEATURE_HUMAN_LABELS, compute_shap_explanations
from models.model_interface import get_active_model_adapter
from models.prediction_service import assemble_feature_dict, run_ml_prediction
from physics.thermodynamics import calculate_awg_thermodynamics
from services.engineering_service import get_shap_explanations
from utils.session_state import build_engineering_context
from utils.trustworthiness import (
    HARDWARE_REFERENCE_PRESETS,
    TRUSTWORTHINESS_DISCLAIMER,
    build_domain_audit_rows,
    compute_sensitivity_sweep,
    evaluate_trustworthiness,
    run_physical_law_checks,
    scale_ml_output_for_duration,
)


_PSYCHRO_DISPLAY_LABELS: Dict[str, tuple[str, str]] = {
    "ambient_temp_c": ("Ambient Temperature", "°C"),
    "dew_point_calc_c": ("Dew Point (Calculated, Magnus)", "°C"),
    "dew_point_reported_c": ("Dew Point (Reported, Open-Meteo)", "°C"),
    "dew_point_margin_c": ("Subcooling Margin (Td − Tevp)", "°C"),
    "pressure_pa": ("Atmospheric Pressure", "Pa"),
    "sat_vapor_pressure_amb_kpa": ("Saturation Vapor Pressure (Ambient)", "kPa"),
    "actual_vapor_pressure_kpa": ("Actual Vapor Pressure (Ambient)", "kPa"),
    "sat_vapor_pressure_evap_kpa": ("Saturation Vapor Pressure (Coil)", "kPa"),
    "humidity_ratio_in_g_kg": ("Inlet Humidity Ratio (ω_in)", "g/kg"),
    "humidity_ratio_evap_sat_g_kg": ("Coil Saturation Ratio (ω_sat)", "g/kg"),
    "extractable_moisture_g_kg": ("Extractable Moisture (Δω)", "g/kg"),
    "moist_air_density_kg_m3": ("Moist Air Density (ρ)", "kg/m³"),
    "enthalpy_in_kj_kg": ("Inlet Specific Enthalpy (h_in)", "kJ/kg"),
    "enthalpy_out_kj_kg": ("Outlet Specific Enthalpy (h_out)", "kJ/kg"),
    "enthalpy_drop_kj_kg": ("Specific Enthalpy Drop (Δh)", "kJ/kg"),
    "sensible_heat_ratio": ("Sensible Heat Ratio (SHR)", "—"),
    "tec_temp_lift_c": ("TEC Temperature Lift (Th,TEC − Tcold)", "°C"),
    "condenser_ambient_diff_c": ("Condenser Gradient (Thot − Ta)", "°C"),
    "dry_air_mass_flow_kg_s": ("Dry-Air Mass Flow Rate (ṁ_da)", "kg/s"),
    "flow_source": ("Mass Flow Derivation", "—"),
    "system_efficiency": ("Collection Efficiency (η)", "—"),
    "operation_hours": ("Evaluation Window", "h"),
}

_ENERGY_DISPLAY_LABELS: Dict[str, tuple[str, str]] = {
    "sensible_cooling_kj_kg": ("Sensible Cooling Load", "kJ/kg"),
    "latent_cooling_kj_kg": ("Latent Condensation Load", "kJ/kg"),
    "total_cooling_kj_kg": ("Total Specific Cooling (Δh)", "kJ/kg"),
    "thermal_cooling_load_kw": ("Thermal Cooling Power (Q̇)", "kW"),
    "specific_energy_kwh_per_l": ("Specific Thermal Energy", "kWh/L"),
}


def _init_p3_widget_state(specs: Dict[str, Any]) -> None:
    """Seed Page 3 hardware input widget keys once from session_state['thermo_specs']."""
    mapping = {
        "p3_vol_flow": float(specs.get("volumetric_airflow_m3_h") or 0.0),
        "p3_mass_flow": float(specs.get("air_mass_flow_kg_s") or 0.0),
        "p3_cool_kw": float(specs.get("cooling_capacity_kw") or 0.0),
        "p3_eff_val": float(specs.get("system_efficiency") or 0.0),
        "p3_op_hours": float(specs.get("operation_hours") or 1.0),
    }
    for key, default_val in mapping.items():
        if key not in st.session_state:
            st.session_state[key] = default_val


def _apply_hardware_preset(preset_key: str) -> None:
    """Callback updating both thermo_specs and widget keys before the next rerun."""
    preset = HARDWARE_REFERENCE_PRESETS[preset_key]
    st.session_state["thermo_specs"] = {
        "volumetric_airflow_m3_h": preset["volumetric_airflow_m3_h"],
        "air_mass_flow_kg_s": preset["air_mass_flow_kg_s"],
        "cooling_capacity_kw": preset["cooling_capacity_kw"],
        "system_efficiency": preset["system_efficiency"],
        "operation_hours": float(preset["operation_hours"]),
    }
    st.session_state["p3_vol_flow"] = float(preset["volumetric_airflow_m3_h"] or 0.0)
    st.session_state["p3_mass_flow"] = float(preset["air_mass_flow_kg_s"] or 0.0)
    st.session_state["p3_cool_kw"] = float(preset["cooling_capacity_kw"] or 0.0)
    st.session_state["p3_eff_val"] = float(preset["system_efficiency"] or 0.0)
    st.session_state["p3_op_hours"] = float(preset["operation_hours"])


@st.cache_data(ttl=300, show_spinner=False)
def _compute_cached_sweeps(
    weather_json: str,
    params_json: str,
    specs_json: str,
    bounds_json: str,
    model_tag: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute Tevp and RH sensitivity sweeps once per active state tuple."""
    w_dict = json.loads(weather_json)
    m_dict = json.loads(params_json)
    s_dict = json.loads(specs_json)
    b_dict = json.loads(bounds_json)
    active_adapter = get_active_model_adapter()
    t_df = compute_sensitivity_sweep("Tevp", w_dict, m_dict, s_dict, b_dict, adapter=active_adapter)
    r_df = compute_sensitivity_sweep("RH", w_dict, m_dict, s_dict, b_dict, adapter=active_adapter)
    return t_df, r_df


@st.cache_data(ttl=600, show_spinner=False)
def _compute_cached_shap(
    weather_json: str,
    params_json: str,
    model_version_tag: str,
) -> Any:
    """Compute SHAP attributions once per (weather, machine params, model) tuple."""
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


def _agreement_style(status: str) -> tuple[str, str, str]:
    """Return (badge_class, bar_fill_class, short_label) for an agreement status."""
    mapping = {
        "HIGH AGREEMENT": ("awg-tier-green", "awg-bar-fill-ok", "High Agreement"),
        "MODERATE AGREEMENT": ("awg-tier-yellow", "awg-bar-fill-warn", "Moderate Agreement"),
        "LOW AGREEMENT": ("awg-tier-red", "awg-bar-fill-danger", "Low Agreement"),
    }
    return mapping.get(status, ("awg-tier-pending", "awg-bar-fill-pending", "Insufficient Data"))


def _law_card_style(status: str) -> tuple[str, str]:
    """Return (left_bar_hex, badge_class) for a physical law status."""
    mapping = {
        "PASS": ("#1b6e44", "awg-tier-green"),
        "WARN": ("#9a5404", "awg-tier-yellow"),
        "FAIL": ("#a81e22", "awg-tier-red"),
    }
    return mapping.get(status, ("#445866", "awg-tier-pending"))


def _build_batch_summary_df(
    scenarios: List[Dict[str, Any]],
    high_pct: float,
    mod_pct: float,
    zero_tol: float,
) -> pd.DataFrame:
    """Summarize per-scenario numerical agreement for the batch comparison table."""
    rows: List[Dict[str, Any]] = []
    for item in scenarios:
        t_val = item.get("thermo_val")
        m_val = item.get("ml_val")
        if t_val is not None and m_val is not None:
            diff = abs(float(m_val) - float(t_val))
            if abs(float(t_val)) <= 1e-6:
                dev_str = "0.0%" if diff <= zero_tol else "N/A (0 Thermo)"
                status = "HIGH" if diff <= zero_tol else ("MODERATE" if diff <= 0.25 else "LOW")
            else:
                pct = (diff / abs(float(t_val))) * 100.0
                dev_str = f"{pct:.1f}%"
                status = "HIGH" if pct <= high_pct else ("MODERATE" if pct <= mod_pct else "LOW")
        else:
            diff = None
            dev_str = "—"
            status = "PENDING"

        rows.append({
            "Condition": item.get("condition", "—"),
            "Thermo (L)": f"{t_val:.4f}" if t_val is not None else "—",
            "ML (L)": f"{m_val:.4f}" if m_val is not None else "—",
            "Diff (L)": f"{diff:.4f}" if diff is not None else "—",
            "Deviation": dev_str,
            "Status": status,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# PAGE HEADER & COLD-START TELEMETRY CHECK
# ---------------------------------------------------------------------------
render_top_header(
    "First-principles SI psychrometric validation, physical law verification, and ML trustworthiness diagnostics"
)

if st.session_state.get("weather_status") == "NOT_FETCHED":
    with st.spinner("Connecting to Open-Meteo telemetry..."):
        refresh_environmental_and_climate_data(
            float(st.session_state["lat"]),
            float(st.session_state["lon"]),
        )

adapter = get_active_model_adapter()
model_status = adapter.get_status()

tab_val, tab_shap = st.tabs(
    ["Thermodynamic & Physics Validation", "Model Interpretability — TimeSHAP & SHAP Analysis"]
)

with tab_val:
    if not model_status.is_connected:
        st.markdown(
            """
            <div class="awg-banner awg-banner-warn">
              <strong>PHYSICS-BASED MODEL INTEGRATION PENDING:</strong> The trained ML model is not connected yet.
              SI psychrometric calculations remain active below, while ML predictions, sensitivity sweeps,
              and physical law checks remain explicitly pending (zero fabricated values).
            </div>
            """,
            unsafe_allow_html=True,
        )

    weather_data = st.session_state.get("weather_data")
    koppen_data = st.session_state.get("koppen_data") or {}
    machine_params = st.session_state["machine_params"]
    machine_bounds = st.session_state["machine_bounds"]
    specs = st.session_state["thermo_specs"]
    thresholds = st.session_state["agreement_thresholds"]
    _init_p3_widget_state(specs)

    # ---------------------------------------------------------------------------
    # SECTION 1 — VALIDATION CONSOLE & TRUSTWORTHINESS VERDICT
    # ---------------------------------------------------------------------------
    render_section_header("Validation Console", "SI Psychrometrics vs. LSTM", compact=True)

    console_left, console_right = st.columns([2.1, 1.0], gap="large")

    with console_left:
        sel_loc = st.session_state.get("selected_location") or {}
        loc_label = sel_loc.get("name", "Active Station")
        w = weather_data or {}
        k_code = koppen_data.get("code", "—")
        k_name = koppen_data.get("name", "Climate unavailable")

        st.markdown(
            f"""
            <div class="awg-panel-cyan" style="padding:14px 18px; margin-bottom:10px;">
              <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:8px;">
                <div>
                  <span style="font-size:1.05rem; font-weight:800; color:#0d1e29;">{loc_label}</span>
                  <span style="font-size:0.86rem; color:#445866; margin-left:8px;">{k_code} &mdash; {k_name}</span>
                </div>
                <span style="font-size:0.84rem; font-weight:700; color:#005288; font-variant-numeric:tabular-nums;">
                  Tevp {machine_params['Tevp']:.1f}°C · Thot {machine_params['Thot']:.1f}°C · Tcold {machine_params['Tcold']:.1f}°C · Th,TEC {machine_params['Th_TEC']:.1f}°C
                </span>
              </div>
              <div style="font-size:0.88rem; color:#0d1e29; margin-top:8px; display:flex; flex-wrap:wrap; gap:16px; font-variant-numeric:tabular-nums;">
                <span><span style="color:#445866;">Temp</span> <strong>{w.get('ambient_temp_c', '—')} °C</strong></span>
                <span><span style="color:#445866;">RH</span> <strong>{w.get('relative_humidity_pct', '—')}%</strong></span>
                <span><span style="color:#445866;">Dew Pt</span> <strong>{w.get('dew_point_c', '—')} °C</strong></span>
                <span><span style="color:#445866;">Pressure</span> <strong>{w.get('pressure_mmhg', '—')} mmHg</strong></span>
                <span><span style="color:#445866;">Solar</span> <strong>{w.get('solar_radiation_wm2', '—')} W/m²</strong></span>
                <span><span style="color:#445866;">Wind</span> <strong>{w.get('wind_speed_ms', '—')} m/s</strong></span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        nav1, nav2, nav3 = st.columns([1.0, 1.0, 1.0], gap="small")
        with nav1:
            if st.button("Refresh Live Weather", use_container_width=True, key="p3_btn_refresh_weather"):
                refresh_environmental_and_climate_data(
                    float(st.session_state["lat"]),
                    float(st.session_state["lon"]),
                )
                st.rerun()
        with nav2:
            try:
                st.page_link("pages/1_AWG_Digital_Twin.py", label="Adjust Knobs (Page 1)", use_container_width=True)
            except Exception:
                st.caption("Switch via sidebar: AWG Digital Twin")
        with nav3:
            try:
                st.page_link("pages/2_Regional_Intelligence.py", label="Regional Optimizer (Page 2)", use_container_width=True)
            except Exception:
                st.caption("Switch via sidebar: Reverse AWG Optimization")

        st.markdown("**Hardware Reference Presets** *(user-selected; never silently assumed)*")
        preset_cols = st.columns(4, gap="small")
        for pcol, (pkey, pmeta) in zip(preset_cols, HARDWARE_REFERENCE_PRESETS.items()):
            with pcol:
                st.button(
                    f"{pmeta['label']}",
                    help=pmeta["subtitle"],
                    use_container_width=True,
                    key=f"p3_preset_{pkey}",
                    on_click=_apply_hardware_preset,
                    args=(pkey,),
                )

        sp1, sp2, sp3, sp4, sp5 = st.columns(5, gap="small")
        with sp1:
            vol_flow = st.number_input("Airflow (m³/h)", min_value=0.0, max_value=20000.0, step=10.0, key="p3_vol_flow")
        with sp2:
            mass_flow = st.number_input("Mass Flow (kg/s)", min_value=0.0, max_value=50.0, step=0.05, key="p3_mass_flow")
        with sp3:
            cool_kw = st.number_input("Cooling Cap (kW)", min_value=0.0, max_value=500.0, step=0.1, key="p3_cool_kw")
        with sp4:
            eff_val = st.number_input("Efficiency (0-1)", min_value=0.0, max_value=1.0, step=0.05, key="p3_eff_val")
        with sp5:
            op_hours = st.number_input("Duration (h)", min_value=0.1, max_value=24.0, step=0.5, key="p3_op_hours")

        st.session_state["thermo_specs"] = {
            "volumetric_airflow_m3_h": vol_flow if vol_flow > 0 else None,
            "air_mass_flow_kg_s": mass_flow if mass_flow > 0 else None,
            "cooling_capacity_kw": cool_kw if cool_kw > 0 else None,
            "system_efficiency": eff_val if eff_val > 0 else None,
            "operation_hours": float(op_hours),
        }
        specs = st.session_state["thermo_specs"]

        with st.expander("Agreement Thresholds", expanded=False):
            th1, th2, th3 = st.columns(3)
            with th1:
                high_pct = st.number_input("High Agreement (%)", 1.0, 50.0, float(thresholds["high_pct"]), 1.0)
            with th2:
                mod_pct = st.number_input("Moderate Agreement (%)", 5.0, 100.0, float(thresholds["moderate_pct"]), 1.0)
            with th3:
                zero_tol = st.number_input("Zero Tolerance (L)", 0.005, 1.0, float(thresholds["zero_abs_tol"]), 0.01)
            st.session_state["agreement_thresholds"] = {
                "high_pct": float(high_pct),
                "moderate_pct": float(max(high_pct, mod_pct)),
                "zero_abs_tol": float(zero_tol),
            }
            thresholds = st.session_state["agreement_thresholds"]

    # Compute Thermodynamic Engine, ML Prediction, Diagnostics, Sweeps & Physical Laws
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

    model_status, ml_out = run_ml_prediction(weather_data, machine_params, adapter=adapter)
    ml_period_l, ml_rate_l_h = scale_ml_output_for_duration(
        raw_ml_output=ml_out.predicted_water_litres if ml_out.success else None,
        output_semantics=getattr(model_status, "output_semantics", "unknown"),
        measurement_interval_hours=getattr(model_status, "measurement_interval_hours", None),
        operation_hours=float(specs.get("operation_hours", 1.0)),
    )

    features_dict, missing_ml_feats = assemble_feature_dict(weather_data, machine_params)
    diag = (
        adapter.get_prediction_diagnostics(features_dict)
        if (model_status.is_connected and not missing_ml_feats)
        else None
    )

    ds_res = st.session_state.get("dataset_result")
    ds_ranges = ds_res.parameter_ranges if (ds_res and ds_res.available) else None

    assessment = evaluate_trustworthiness(
        ml_output_l=ml_period_l,
        thermo_output_l=thermo_res.water_output_litres,
        thermo_status=thermo_res.status,
        thermo_missing_params=thermo_res.missing_parameters,
        weather_data=weather_data,
        machine_params=machine_params,
        dataset_ranges=ds_ranges,
        high_threshold_pct=thresholds["high_pct"],
        moderate_threshold_pct=thresholds["moderate_pct"],
        zero_abs_tol_l=thresholds["zero_abs_tol"],
    )

    if weather_data:
        tevp_sweep_df, rh_sweep_df = _compute_cached_sweeps(
            weather_json=json.dumps(weather_data, sort_keys=True, default=str),
            params_json=json.dumps(machine_params, sort_keys=True),
            specs_json=json.dumps(specs, sort_keys=True),
            bounds_json=json.dumps(machine_bounds, sort_keys=True),
            model_tag=f"{model_status.is_connected}:{model_status.model_name}:{model_status.model_version}",
        )
    else:
        tevp_sweep_df, rh_sweep_df = pd.DataFrame(), pd.DataFrame()

    law_checks = run_physical_law_checks(
        weather_data=weather_data,
        machine_params=machine_params,
        thermo_specs=specs,
        machine_bounds=machine_bounds,
        adapter=adapter,
        zero_abs_tol_l=thresholds["zero_abs_tol"],
        tevp_sweep_df=tevp_sweep_df,
        rh_sweep_df=rh_sweep_df,
    )
    domain_rows = build_domain_audit_rows(
        weather_data=weather_data,
        machine_params=machine_params,
        dataset_ranges=ds_ranges,
        model_bounds=model_status.validated_feature_bounds or adapter.get_validated_bounds(),
        model_ood_features=diag.ood_features if diag else None,
    )

    n_laws_passed = sum(1 for c in law_checks if c.status == "PASS")
    n_laws_total = len(law_checks)
    n_ood = sum(1 for r in domain_rows if r["Status"] in ("Model OOD", "Dataset OOD"))

    with console_right:
        badge_cls, fill_cls, badge_lbl = _agreement_style(assessment.agreement_status)
        score_val = assessment.compatibility_score
        score_str = f"{score_val:.1f} / 100" if score_val is not None else "Pending"
        bar_pct = min(100.0, max(0.0, float(score_val))) if score_val is not None else 0.0
        domain_summary = "All In-Range" if n_ood == 0 else f"{n_ood} Out-of-Range"

        st.markdown(
            f"""
            <div class="awg-hero-card">
              <div>
                <div style="display:flex; justify-content:space-between; align-items:center; gap:8px;">
                  <span class="awg-hero-label">Compatibility Score</span>
                  <span class="awg-tier-tag {badge_cls}">{badge_lbl}</span>
                </div>
                <div class="awg-hero-readout">{score_str}</div>
              </div>
              <div>
                <div class="awg-bar-track">
                  <div class="{fill_cls}" style="width:{bar_pct:.1f}%;"></div>
                </div>
                <div style="font-size:0.86rem; color:#9eb3c2; font-variant-numeric:tabular-nums;">
                  Physics Laws: <strong style="color:#edf2f4;">{n_laws_passed} / {n_laws_total} Passed</strong>
                  &middot; Domain: <strong style="color:#edf2f4;">{domain_summary}</strong>
                </div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ---------------------------------------------------------------------------
    # SECTION 2 — DUAL-ENGINE OUTPUT COMPARISON & AGREEMENT METRICS
    # ---------------------------------------------------------------------------
    op_hrs = float(specs.get("operation_hours", 1.0))
    render_section_header("Dual-Engine Output Comparison", f"{op_hrs:.1f}h Evaluation Window")

    left_panel, right_panel = st.columns(2, gap="medium")

    with left_panel:
        t_out_str = (
            f"{thermo_res.water_output_litres:.4f} L"
            if thermo_res.water_output_litres is not None
            else "Incomplete Specs"
        )
        t_rate_str = (
            f"{thermo_res.water_rate_l_per_h:.4f} L/h"
            if thermo_res.water_rate_l_per_h is not None
            else "—"
        )
        psy = thermo_res.psychrometrics
        eb = thermo_res.energy_balance
        missing_html = (
            f'<div class="awg-compare-item" style="grid-column: 1 / -1;">'
            f'<div class="awg-compare-item-k">Missing Hardware Specs</div>'
            f'<div class="awg-compare-item-v" style="color:#9a5404;">{", ".join(thermo_res.missing_parameters)}</div>'
            f"</div>"
            if thermo_res.missing_parameters
            else ""
        )
        dp_margin = psy.get("dew_point_margin_c")
        dp_margin_str = f"{dp_margin:+.2f} °C" if dp_margin is not None else "—"
        spec_energy = eb.get("specific_energy_kwh_per_l")
        spec_energy_str = f"{spec_energy:.3f} kWh/L" if spec_energy is not None else "—"

        st.markdown(
            f"""
            <div class="awg-panel-amber">
              <div class="awg-compare-eyebrow" style="color:#b84a14;">Thermodynamic Engine (SI)</div>
              <div class="awg-compare-val" style="color:#0d1e29;">{t_out_str}</div>
              <div style="font-size:0.9rem; color:#445866;">{thermo_res.status_label} &middot; Rate: <strong>{t_rate_str}</strong></div>
              <div class="awg-compare-list">
                <div>
                  <div class="awg-compare-item-k">Condensation State</div>
                  <div class="awg-compare-item-v">{'Condensing' if thermo_res.condensation_possible else 'None (Tevp ≥ Td)'}</div>
                </div>
                <div>
                  <div class="awg-compare-item-k">Subcooling Margin</div>
                  <div class="awg-compare-item-v">{dp_margin_str}</div>
                </div>
                <div>
                  <div class="awg-compare-item-k">Extractable Moisture</div>
                  <div class="awg-compare-item-v">{psy.get('extractable_moisture_g_kg', '—')} g/kg</div>
                </div>
                <div>
                  <div class="awg-compare-item-k">Enthalpy Drop</div>
                  <div class="awg-compare-item-v">{psy.get('enthalpy_drop_kj_kg', '—')} kJ/kg</div>
                </div>
                <div>
                  <div class="awg-compare-item-k">Thermal Cooling Load</div>
                  <div class="awg-compare-item-v">{eb.get('thermal_cooling_load_kw', '—')} kW</div>
                </div>
                <div>
                  <div class="awg-compare-item-k">Specific Energy</div>
                  <div class="awg-compare-item-v">{spec_energy_str}</div>
                </div>
                {missing_html}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right_panel:
        ml_out_str = f"{ml_period_l:.4f} L" if ml_period_l is not None else "Not Connected"
        ml_rate_str = f"{ml_rate_l_h:.4f} L/h" if ml_rate_l_h is not None else "—"

        if diag is not None:
            y_phys_str = f"{diag.physics_baseline_l_per_h:.4f} L/h" if diag.physics_baseline_l_per_h is not None else "—"
            if diag.is_ood and diag.applied_residual_l_per_h == 0.0:
                res_str = f"0.0000 L/h (clamped from {diag.raw_residual_l_per_h:+.4f})"
            elif diag.applied_residual_l_per_h is not None:
                res_str = f"{diag.applied_residual_l_per_h:+.4f} L/h (in-domain)"
            else:
                res_str = "—"
            band_str = (
                f"[{diag.interval_low_l_per_h:.3f}, {diag.interval_high_l_per_h:.3f}] L/h"
                if diag.interval_low_l_per_h is not None and diag.interval_high_l_per_h is not None
                else "—"
            )
            cap_str = f"{diag.psychro_cap_l_per_h:.4f} L/h" if diag.psychro_cap_l_per_h is not None else "—"
            mode_str = diag.model_mode
        else:
            y_phys_str = "—"
            res_str = "—"
            band_str = "—"
            cap_str = "—"
            mode_str = "Pending"

        st.markdown(
            f"""
            <div class="awg-panel-cyan">
              <div class="awg-compare-eyebrow" style="color:#005288;">LSTM Machine Learning Model</div>
              <div class="awg-compare-val" style="color:#0d1e29;">{ml_out_str}</div>
              <div style="font-size:0.9rem; color:#445866;">{model_status.status_badge} &middot; Rate: <strong>{ml_rate_str}</strong></div>
              <div class="awg-compare-list">
                <div>
                  <div class="awg-compare-item-k">Physics Baseline (y_phys)</div>
                  <div class="awg-compare-item-v">{y_phys_str}</div>
                </div>
                <div>
                  <div class="awg-compare-item-k">Learned Residual (Δ_lstm)</div>
                  <div class="awg-compare-item-v">{res_str}</div>
                </div>
                <div>
                  <div class="awg-compare-item-k">90% Conformal Band</div>
                  <div class="awg-compare-item-v">{band_str}</div>
                </div>
                <div>
                  <div class="awg-compare-item-k">Psychrometric Cap</div>
                  <div class="awg-compare-item-v">{cap_str}</div>
                </div>
                <div>
                  <div class="awg-compare-item-k">Active Adapter</div>
                  <div class="awg-compare-item-v">{model_status.model_name}</div>
                </div>
                <div>
                  <div class="awg-compare-item-k">Model Mode</div>
                  <div class="awg-compare-item-v"><code>{mode_str}</code></div>
                </div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # 4-Tile Stepped Instrument Row (matching Page 1 sensor array)
    diff_l_str = f"{assessment.absolute_difference_l:.4f} L" if assessment.absolute_difference_l is not None else "N/A"
    diff_rate_str = (
        f"{abs(ml_rate_l_h - thermo_res.water_rate_l_per_h):.4f} L/h rate delta"
        if (ml_rate_l_h is not None and thermo_res.water_rate_l_per_h is not None)
        else f"Over {op_hrs:.1f}h window"
    )
    pct_str = f"{assessment.percentage_deviation:.2f}%" if assessment.percentage_deviation is not None else "N/A"
    score_tile_str = f"{assessment.compatibility_score:.1f} / 100" if assessment.compatibility_score is not None else "N/A"
    thresh_sub = f"High ≤ {thresholds['high_pct']:.0f}% · Mod ≤ {thresholds['moderate_pct']:.0f}%"

    st.markdown(
        f"""
        <div class="awg-telemetry-grid" style="margin-top:12px;">
          <div class="awg-tile awg-tile-featured">
            <div class="awg-tile-label">Agreement Verdict</div>
            <div class="awg-tile-value" style="font-size:clamp(1.3rem, 1.8vw, 1.75rem);">{assessment.agreement_status}</div>
            <div class="awg-tile-sub">{thresh_sub}</div>
          </div>
          <div class="awg-tile" style="--tile-bar: #005288;">
            <div class="awg-tile-label">Compatibility Score</div>
            <div class="awg-tile-value">{score_tile_str}</div>
            <div class="awg-tile-sub">0–100 physical consistency index</div>
          </div>
          <div class="awg-tile awg-tile-toned" style="--tile-bar: #b84a14;">
            <div class="awg-tile-label">Absolute Difference</div>
            <div class="awg-tile-value">{diff_l_str}</div>
            <div class="awg-tile-sub">{diff_rate_str}</div>
          </div>
          <div class="awg-tile" style="--tile-bar: #006d77;">
            <div class="awg-tile-label">Percentage Deviation</div>
            <div class="awg-tile-value">{pct_str}</div>
            <div class="awg-tile-sub">Zero tol ±{thresholds['zero_abs_tol']:.2f} L</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    all_warnings = list(dict.fromkeys(thermo_res.warnings + assessment.warnings))
    if all_warnings:
        bullets_html = "".join(f"<li>{msg}</li>" for msg in all_warnings)
        banner_cls = "awg-banner-danger" if assessment.agreement_status == "LOW AGREEMENT" else "awg-banner awg-banner-warn"
        st.markdown(
            f"""
            <div class="{banner_cls}">
              <strong>Diagnostic Notices ({len(all_warnings)})</strong>
              <ul style="margin:6px 0 0 18px; font-size:0.88rem;">{bullets_html}</ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ---------------------------------------------------------------------------
    # SECTION 3 — BEHAVIORAL VALIDATION & SCENARIO COMPARISON
    # ---------------------------------------------------------------------------
    render_section_header("Behavioral Validation & Scenario Comparison", "Live Sweeps + Multi-Condition Batch")

    tab_sweeps, tab_batch = st.tabs(["Physical Sensitivity Sweeps (Tevp & RH)", "Multi-Condition Comparison"])

    with tab_sweeps:
        if not weather_data:
            st.info("Fetch live weather telemetry above to generate Tevp and Relative Humidity sensitivity sweeps.")
        else:
            if thermo_res.missing_parameters:
                st.markdown(
                    """
                    <div class="awg-banner awg-banner-info">
                      <strong>Tip:</strong> Select a Hardware Reference Preset (or enter airflow & efficiency) above
                      to overlay the orange Thermodynamic Engine curve alongside the ML Model curve.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            sw_left, sw_right = st.columns(2, gap="medium")
            with sw_left:
                st.plotly_chart(
                    plot_sensitivity_sweep(
                        sweep_df=tevp_sweep_df,
                        x_col="Tevp",
                        x_label="Evaporator Temperature Tevp (°C)",
                        title="Yield Rate vs. Evaporator Temperature (Tevp)",
                        active_x=machine_params["Tevp"],
                        dew_point_c=weather_data.get("dew_point_c"),
                    ),
                    use_container_width=True,
                )
            with sw_right:
                st.plotly_chart(
                    plot_sensitivity_sweep(
                        sweep_df=rh_sweep_df,
                        x_col="RH",
                        x_label="Relative Humidity (%)",
                        title="Yield Rate vs. Relative Humidity (RH)",
                        active_x=weather_data.get("relative_humidity_pct"),
                        dew_point_c=None,
                    ),
                    use_container_width=True,
                )

    with tab_batch:
        active_cond_label = (
            f"{str(sel_loc.get('name', 'Active')).split(',')[0]} "
            f"(Tevp {machine_params['Tevp']:.1f}°C, {op_hrs:.1f}h)"
        )

        b1, b2, b3, b4 = st.columns(4, gap="small")
        with b1:
            if st.button("Add Active Condition", use_container_width=True, key="btn_add_scenario"):
                st.session_state["comparison_scenarios"].append({
                    "condition": active_cond_label,
                    "thermo_val": thermo_res.water_output_litres,
                    "ml_val": ml_period_l,
                })
        with b2:
            if st.button("Benchmark 5 Tevp Steps", use_container_width=True, key="btn_bench_tevp"):
                dp_val = (weather_data or {}).get("dew_point_c")
                base_tevp = float(dp_val) if dp_val is not None else float(machine_params["Tevp"])
                step_temps = [round(base_tevp - d, 1) for d in (12.0, 8.0, 4.0, 1.0, -2.0)]
                batch_rows: List[Dict[str, Any]] = []
                for tv in step_temps:
                    t_step = calculate_awg_thermodynamics(
                        ambient_temp_c=(weather_data or {}).get("ambient_temp_c"),
                        relative_humidity_pct=(weather_data or {}).get("relative_humidity_pct"),
                        pressure_mmhg=(weather_data or {}).get("pressure_mmhg"),
                        tevp_c=tv,
                        thot_c=machine_params["Thot"],
                        tcold_c=machine_params["Tcold"],
                        th_tec_c=machine_params["Th_TEC"],
                        dew_point_c=dp_val,
                        air_mass_flow_kg_s=specs.get("air_mass_flow_kg_s"),
                        volumetric_airflow_m3_h=specs.get("volumetric_airflow_m3_h"),
                        cooling_capacity_kw=specs.get("cooling_capacity_kw"),
                        system_efficiency=specs.get("system_efficiency"),
                        operation_hours=op_hrs,
                    )
                    step_params = {**machine_params, "Tevp": tv}
                    _, step_ml = run_ml_prediction(weather_data, step_params, adapter=adapter)
                    step_ml_l, _ = scale_ml_output_for_duration(
                        step_ml.predicted_water_litres if step_ml.success else None,
                        getattr(model_status, "output_semantics", "unknown"),
                        getattr(model_status, "measurement_interval_hours", None),
                        op_hrs,
                    )
                    batch_rows.append({
                        "condition": f"Tevp {tv:.1f}°C ({op_hrs:.1f}h)",
                        "thermo_val": t_step.water_output_litres,
                        "ml_val": step_ml_l,
                    })
                st.session_state["comparison_scenarios"] = batch_rows
        with b3:
            p2_report = st.session_state.get("reverse_optimization_report")
            has_p2 = bool(p2_report and getattr(p2_report, "top_five", None))
            if st.button("Import Page 2 Top-5", use_container_width=True, disabled=not has_p2, key="btn_import_p2"):
                imported: List[Dict[str, Any]] = []
                for res in p2_report.top_five:
                    p_cfg = res.best_config.params if (res.best_config and res.best_config.params) else machine_params
                    rw = res.weather_data or {}
                    t_loc = calculate_awg_thermodynamics(
                        ambient_temp_c=rw.get("ambient_temp_c"),
                        relative_humidity_pct=rw.get("relative_humidity_pct"),
                        pressure_mmhg=rw.get("pressure_mmhg"),
                        tevp_c=p_cfg["Tevp"],
                        thot_c=p_cfg["Thot"],
                        tcold_c=p_cfg["Tcold"],
                        th_tec_c=p_cfg["Th_TEC"],
                        dew_point_c=rw.get("dew_point_c"),
                        air_mass_flow_kg_s=specs.get("air_mass_flow_kg_s"),
                        volumetric_airflow_m3_h=specs.get("volumetric_airflow_m3_h"),
                        cooling_capacity_kw=specs.get("cooling_capacity_kw"),
                        system_efficiency=specs.get("system_efficiency"),
                        operation_hours=op_hrs,
                    )
                    _, loc_ml = run_ml_prediction(rw, p_cfg, adapter=adapter)
                    loc_ml_l, _ = scale_ml_output_for_duration(
                        loc_ml.predicted_water_litres if loc_ml.success else None,
                        getattr(model_status, "output_semantics", "unknown"),
                        getattr(model_status, "measurement_interval_hours", None),
                        op_hrs,
                    )
                    imported.append({
                        "condition": f"#{res.rank} {res.location.name}",
                        "thermo_val": t_loc.water_output_litres,
                        "ml_val": loc_ml_l,
                    })
                st.session_state["comparison_scenarios"] = imported
        with b4:
            if st.button("Clear Batch", use_container_width=True, key="btn_clear_scenarios"):
                st.session_state["comparison_scenarios"] = []

        scenarios_to_plot = list(st.session_state.get("comparison_scenarios", []))
        if not scenarios_to_plot:
            scenarios_to_plot = [{
                "condition": active_cond_label,
                "thermo_val": thermo_res.water_output_litres,
                "ml_val": ml_period_l,
            }]

        has_any_numeric = any(
            s["thermo_val"] is not None or s["ml_val"] is not None for s in scenarios_to_plot
        )
        if has_any_numeric:
            st.plotly_chart(
                plot_two_sided_comparison_bar(scenarios_to_plot, y_axis_title=f"Water Output (L over {op_hrs:.1f}h)"),
                use_container_width=True,
            )
            st.dataframe(
                _build_batch_summary_df(
                    scenarios_to_plot,
                    thresholds["high_pct"],
                    thresholds["moderate_pct"],
                    thresholds["zero_abs_tol"],
                ),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("Supply hardware specs above or connect the ML model to plot numeric water output comparison.")

    # ---------------------------------------------------------------------------
    # SECTION 4 — PHYSICAL LAW VERIFICATION & OPERATING DOMAIN AUDIT
    # ---------------------------------------------------------------------------
    render_section_header("Physical Law Verification & Domain Audit", "5 Invariants · 10 Feature Bounds")

    law_col, domain_col = st.columns([1.0, 1.35], gap="large")

    with law_col:
        st.markdown("**Physical Law Verification Scorecard**")
        for check in law_checks:
            bar_hex, tag_cls = _law_card_style(check.status)
            st.markdown(
                f"""
                <div class="awg-law-card" style="--law-bar:{bar_hex};">
                  <div class="awg-law-head">
                    <span class="awg-law-title">{check.title}</span>
                    <span class="awg-tier-tag {tag_cls}">{check.status}</span>
                  </div>
                  <div class="awg-law-summary">{check.summary}</div>
                  <div class="awg-law-detail">{check.detail}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with domain_col:
        st.markdown("**Operating Domain & OOD Boundary Audit (10 Features)**")
        domain_df = pd.DataFrame(domain_rows)
        st.dataframe(domain_df, use_container_width=True, hide_index=True, height=390)

    # ---------------------------------------------------------------------------
    # SECTION 5 — CALIBRATION PROVENANCE & PSYCHROMETRIC BREAKDOWN
    # ---------------------------------------------------------------------------
    render_section_header("Calibration Provenance & Psychrometric Breakdown", "Audit Reference")

    with st.expander("Model Calibration & Surrogate Fidelity Metadata", expanded=False):
        trust_meta = adapter.get_trust_metadata()
        if not trust_meta:
            st.info("No calibration metadata exposed by the active model adapter.")
        else:
            mae_v = trust_meta.get("mae")
            rmse_v = trust_meta.get("rmse")
            r2_v = trust_meta.get("r2")
            q90_v = trust_meta.get("conformal_q90")
            seq_tag = f"LSTM (T={trust_meta['seq_len']})" if trust_meta.get("seq_len") is not None else "LSTM"
            st.markdown(
                f"""
                <div class="awg-telemetry-grid">
                  <div class="awg-tile awg-tile-featured">
                    <div class="awg-tile-label">Model Mode</div>
                    <div class="awg-tile-value" style="font-size:1.35rem;">{trust_meta.get('model_mode', '—')}</div>
                    <div class="awg-tile-sub">{seq_tag} · Source: {trust_meta.get('training_source', '—')}</div>
                  </div>
                  <div class="awg-tile" style="--tile-bar: #005288;">
                    <div class="awg-tile-label">90% Conformal q90</div>
                    <div class="awg-tile-value">{f'{float(q90_v):.2f} L/h' if q90_v is not None else '—'}</div>
                    <div class="awg-tile-sub">Calibrated on {trust_meta.get('n_cal', '—'):,} rows</div>
                  </div>
                  <div class="awg-tile awg-tile-toned" style="--tile-bar: #b84a14;">
                    <div class="awg-tile-label">Offline MAE / RMSE</div>
                    <div class="awg-tile-value">{f'{float(mae_v):.3f} / {float(rmse_v):.3f}' if (mae_v is not None and rmse_v is not None) else '—'}</div>
                    <div class="awg-tile-sub">Test split: {trust_meta.get('n_test', '—'):,} rows</div>
                  </div>
                  <div class="awg-tile" style="--tile-bar: #9a5404;">
                    <div class="awg-tile-label">Dataset Splits</div>
                    <div class="awg-tile-value">{trust_meta.get('retained_rows', '—'):,}</div>
                    <div class="awg-tile-sub">Dropped: {trust_meta.get('dropped_rows', '—')} · R²: {f'{float(r2_v):.3f}' if r2_v is not None else '—'}</div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            fidelity_note = trust_meta.get("surrogate_fidelity_note", "")
            st.markdown(
                f"""
                <div class="awg-banner awg-banner-info">
                  <strong>Surrogate Fidelity Note:</strong> {fidelity_note or 'Offline residual metrics reflect fit to the training target.'}
                  Negative R² on synthetic/residual test splits indicates that total variance is dominated by the
                  first-principles physics baseline while the learned LSTM residual supplies bounded in-domain temporal corrections.
                </div>
                """,
                unsafe_allow_html=True,
            )

    with st.expander("Psychrometric State, Energy Balance & Governing SI Equations", expanded=False):
        psy_rows = []
        for key, val in thermo_res.psychrometrics.items():
            lbl, unit = _PSYCHRO_DISPLAY_LABELS.get(key, (key, "—"))
            psy_rows.append({"Property": lbl, "Value": val if val is not None else "—", "Unit": unit})

        eb_rows = []
        for key, val in thermo_res.energy_balance.items():
            lbl, unit = _ENERGY_DISPLAY_LABELS.get(key, (key, "—"))
            eb_rows.append({"Quantity": lbl, "Value": val if val is not None else "—", "Unit": unit})

        p_col, e_col = st.columns([1.3, 1.0], gap="large")
        with p_col:
            st.markdown("**Psychrometric Properties**")
            st.dataframe(pd.DataFrame(psy_rows), use_container_width=True, hide_index=True)
        with e_col:
            st.markdown("**Energy Balance & Cooling Split**")
            st.dataframe(pd.DataFrame(eb_rows), use_container_width=True, hide_index=True)
            sens_kj = float(thermo_res.energy_balance.get("sensible_cooling_kj_kg") or 0.0)
            lat_kj = float(thermo_res.energy_balance.get("latent_cooling_kj_kg") or 0.0)
            tot_kj = sens_kj + lat_kj
            if tot_kj > 1e-6:
                sens_pct = (sens_kj / tot_kj) * 100.0
                lat_pct = 100.0 - sens_pct
                st.markdown(
                    f"""
                    <div style="margin-top:8px;">
                      <div style="display:flex; justify-content:space-between; font-size:0.84rem; color:#445866;">
                        <span><strong style="color:#b84a14;">Sensible</strong> {sens_pct:.1f}% ({sens_kj:.1f} kJ/kg)</span>
                        <span><strong style="color:#005288;">Latent</strong> {lat_pct:.1f}% ({lat_kj:.1f} kJ/kg)</span>
                      </div>
                      <div class="awg-energy-split-track">
                        <div class="awg-energy-split-sensible" style="width:{sens_pct:.1f}%;"></div>
                        <div class="awg-energy-split-latent" style="width:{lat_pct:.1f}%;"></div>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        if thermo_res.assumptions:
            st.markdown("**Active Engine Assumptions**")
            for asm in thermo_res.assumptions:
                if asm:
                    st.markdown(f"- {asm}")

        st.markdown("**Governing SI Psychrometric Equations**")
        st.latex(r"\omega = 0.621945 \cdot \frac{e}{P - e}, \quad h = c_{p,a} T + \omega (h_{fg,0} + c_{p,v} T)")
        st.latex(r"\dot{m}_w = \dot{m}_{da} \cdot \max(0, \omega_{\text{in}} - \omega_{\text{sat}}(T_{\text{evp}})) \cdot \eta, \quad \dot{Q} = \dot{m}_{da} \cdot (h_{\text{in}} - h_{\text{out}})")

    st.markdown(
        f"""
        <div class="awg-banner awg-banner-info">
          {TRUSTWORTHINESS_DISCLAIMER}
        </div>
        """,
        unsafe_allow_html=True,
    )


with tab_shap:
    render_section_header("Explainable AI", "MODEL INTERPRETABILITY — TIMESHAP & SHAP ANALYSIS", compact=True)

    shap_source = st.radio(
        "Explainability Source",
        options=[
            "Active LSTM Physics-Residual Model (Live TimeSHAP)",
            "Engineering / LSTM Backend (Teammate)",
        ],
        horizontal=True,
        key="p3_shap_source_radio",
    )

    if shap_source == "Active LSTM Physics-Residual Model (Live TimeSHAP)":
        if not model_status.is_connected:
            st.markdown(
                """
                <div class="awg-banner awg-banner-warn">
                  <strong>PHYSICS-BASED MODEL INTEGRATION PENDING:</strong> Connect the trained
                  LSTM physics-residual model to compute live global and local TimeSHAP attributions.
                  No TimeSHAP values are fabricated.
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            target_weather = st.session_state.get("weather_data")
            target_params = st.session_state.get("machine_params")
            context_label = "Active Digital Twin State"

            rev_report = st.session_state.get("reverse_optimization_report")
            rev_selected_id = st.session_state.get("reverse_selected_location_id")
            rev_loc_res = None
            if rev_report is not None and getattr(rev_report, "results", None):
                by_id = {
                    r.location.location_id: r
                    for r in rev_report.results
                    if getattr(r, "weather_data", None) and getattr(r, "recommended", None)
                }
                if rev_selected_id in by_id:
                    rev_loc_res = by_id[rev_selected_id]
                elif by_id:
                    rev_loc_res = next(iter(by_id.values()))

            if rev_loc_res is not None:
                state_choice = st.radio(
                    "Operating Point to Explain",
                    options=[
                        "Active Digital Twin State",
                        f"Page 2 Selected Location ({rev_loc_res.location.name})",
                    ],
                    horizontal=True,
                    key="p3_shap_operating_point_radio",
                )
                if state_choice != "Active Digital Twin State":
                    target_weather = rev_loc_res.weather_data
                    target_params = rev_loc_res.recommended.params
                    context_label = rev_loc_res.location.name

            if not target_weather or not target_params:
                st.info("Weather telemetry and machine parameters are required to compute TimeSHAP explanations.")
            else:
                with st.spinner(f"Computing TimeSHAP temporal & feature attributions for {context_label}..."):
                    shap_res = _compute_cached_shap(
                        weather_json=json.dumps(target_weather, sort_keys=True),
                        params_json=json.dumps(target_params, sort_keys=True),
                        model_version_tag=f"{model_status.model_name}:{model_status.model_version}",
                    )

                if not shap_res.available:
                    st.markdown(
                        f"""
                        <div class="awg-panel">
                          <div class="awg-metric-label">{html.escape(str(shap_res.status_label))}</div>
                          <div style="color:#475569; font-size:0.86rem;">{html.escape(str(shap_res.message))}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    ex1, ex2, ex3 = st.columns(3, gap="medium")
                    with ex1:
                        st.markdown("**Environmental Drivers**")
                        for line in shap_res.location_suitability_reasons:
                            st.markdown(f"- {line}")
                    with ex2:
                        st.markdown("**Setpoint Drivers**")
                        for line in shap_res.config_preference_reasons:
                            st.markdown(f"- {line}")
                    with ex3:
                        st.markdown("**Limiting Factors**")
                        for line in shap_res.limiting_factor_reasons:
                            st.markdown(f"- {line}")

                    if getattr(shap_res, "temporal_reasons", None):
                        st.markdown("**Temporal Attribution Insights (TimeSHAP)**")
                        for t_line in shap_res.temporal_reasons:
                            st.markdown(f"- {t_line}")

                    ts_ev = getattr(shap_res, "event_importance_df", None)
                    ts_cell = getattr(shap_res, "cell_importance_df", None)
                    if (ts_ev is not None and not ts_ev.empty) or (ts_cell is not None and not ts_cell.empty):
                        t1, t2 = st.columns(2, gap="large")
                        with t1:
                            if ts_ev is not None and not ts_ev.empty:
                                st.plotly_chart(
                                    plot_timeshap_event_importance(ts_ev),
                                    use_container_width=True,
                                )
                        with t2:
                            if ts_cell is not None and not ts_cell.empty:
                                st.plotly_chart(
                                    plot_timeshap_cell_heatmap(ts_cell, FEATURE_HUMAN_LABELS),
                                    use_container_width=True,
                                )

                    sh1, sh2 = st.columns(2, gap="large")
                    with sh1:
                        st.plotly_chart(
                            plot_shap_feature_importance(shap_res.global_importance_df),
                            use_container_width=True,
                        )
                    with sh2:
                        st.plotly_chart(
                            plot_shap_local_waterfall(shap_res.global_importance_df),
                            use_container_width=True,
                        )

                    st.plotly_chart(
                        plot_shap_impact_ranking(shap_res.global_importance_df),
                        use_container_width=True,
                    )

                    sub_env, sub_mach = st.columns(2, gap="large")
                    with sub_env:
                        if shap_res.env_importance_df is not None and not shap_res.env_importance_df.empty:
                            st.markdown("**Environmental Feature Contributions**")
                            st.dataframe(
                                shap_res.env_importance_df[
                                    ["label", "feature_value", "mean_abs_shap", "local_shap"]
                                ].rename(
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
                            st.markdown("**Machine Setpoint Contributions**")
                            st.dataframe(
                                shap_res.machine_importance_df[
                                    ["label", "feature_value", "mean_abs_shap", "local_shap"]
                                ].rename(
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

                    with st.expander("Global TimeSHAP Summary Distribution (Beeswarm)", expanded=False):
                        st.plotly_chart(
                            plot_shap_summary_beeswarm(
                                shap_res.summary_shap_matrix,
                                shap_res.summary_feature_df,
                                FEATURE_HUMAN_LABELS,
                            ),
                            use_container_width=True,
                        )
    else:
        eng_shap = get_shap_explanations(build_engineering_context())
        if not eng_shap.available:
            st.markdown(
                f"""
                <div class="awg-banner awg-banner-warn">
                  <strong>{html.escape(str(eng_shap.status_label))}:</strong>
                  {html.escape(str(eng_shap.message))}
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            if eng_shap.narratives:
                st.markdown("**Backend SHAP Narrative Drivers**")
                for note in eng_shap.narratives:
                    st.markdown(f"- {note}")

            if eng_shap.global_importance_df is not None and not eng_shap.global_importance_df.empty:
                st.plotly_chart(
                    plot_shap_feature_importance(eng_shap.global_importance_df),
                    use_container_width=True,
                )

            if eng_shap.local_explanation_df is not None and not eng_shap.local_explanation_df.empty:
                st.plotly_chart(
                    plot_shap_impact_ranking(eng_shap.local_explanation_df),
                    use_container_width=True,
                )
                st.dataframe(eng_shap.local_explanation_df, use_container_width=True, hide_index=True)

            if eng_shap.summary_shap_matrix is not None and eng_shap.summary_feature_df is not None:
                st.plotly_chart(
                    plot_shap_summary_beeswarm(
                        eng_shap.summary_shap_matrix,
                        eng_shap.summary_feature_df,
                        FEATURE_HUMAN_LABELS,
                    ),
                    use_container_width=True,
                )
