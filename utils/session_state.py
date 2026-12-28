"""Centralized Streamlit session state initialization and persistence helpers."""

from typing import Any, Dict, Optional
import streamlit as st

from utils.config import DEFAULT_LOCATION, MACHINE_PARAMETERS, DEFAULT_AGREEMENT_THRESHOLDS


def init_session_state() -> None:
    """Initialize all persistent cross-page session state keys safely."""
    defaults: Dict[str, Any] = {
        # Location state
        "selected_location": dict(DEFAULT_LOCATION),
        "lat": float(DEFAULT_LOCATION["lat"]),
        "lon": float(DEFAULT_LOCATION["lon"]),
        "search_query": "",
        "search_results": [],

        # Environmental / API state
        "weather_data": None,
        "weather_status": "NOT_FETCHED",  # NOT_FETCHED | CONNECTED | ERROR
        "weather_error": None,
        "weather_last_updated": None,

        # Koppen climate state
        "koppen_data": None,

        # Four machine knob values (initial defaults before dataset refinement)
        "machine_params": {
            "Tevp": float(MACHINE_PARAMETERS["Tevp"]["default"]),
            "Thot": float(MACHINE_PARAMETERS["Thot"]["default"]),
            "Tcold": float(MACHINE_PARAMETERS["Tcold"]["default"]),
            "Th_TEC": float(MACHINE_PARAMETERS["Th_TEC"]["default"]),
        },
        "knob_sync_version": 0,
        "machine_bounds_initialized": False,
        "machine_bounds": {
            k: {
                "min": float(v["min"]),
                "max": float(v["max"]),
                "default": float(v["default"]),
                "step": float(v["step"]),
                "source": "default_engineering_bounds",
            }
            for k, v in MACHINE_PARAMETERS.items()
        },

        # Predictions & thermodynamic state
        "ml_prediction": None,
        "thermo_result": None,
        "current_water_output": None,
        "recommended_config": None,

        # Optional user-supplied thermodynamic equipment specs (not fabricated!)
        "thermo_specs": {
            "air_mass_flow_kg_s": None,
            "volumetric_airflow_m3_h": None,
            "cooling_capacity_kw": None,
            "system_efficiency": None,
            "operation_hours": 1.0,
        },

        # Comparison settings
        "agreement_thresholds": dict(DEFAULT_AGREEMENT_THRESHOLDS),
        "comparison_scenarios": [],

        # Page 2 reverse AWG optimization state
        "target_water_litres": 5.0,
        "reverse_eval_horizon_hours": 24,
        "reverse_allow_extended_cooling": True,
        "reverse_selected_location_id": None,
        "reverse_optimization_report": None,
        "reverse_start_time": None,

        # Page 4 Engineering Design & Operations state (additive)
        "inner_filament_material": "copper_c11000",
        "inner_filament_length": None,
        "filament_design_result": None,
        "engineering_backend_status": "PENDING",
        "engineering_time_range": "Daily",
        "engineering_design_applied": False,
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def set_selected_location(
    lat: float,
    lon: float,
    name: Optional[str] = None,
    admin1: Optional[str] = None,
    country: Optional[str] = None,
) -> None:
    """Update the selected coordinates and location metadata in session state."""
    st.session_state["lat"] = round(float(lat), 5)
    st.session_state["lon"] = round(float(lon), 5)
    st.session_state["selected_location"] = {
        "name": name or f"Custom Point ({lat:.4f}°, {lon:.4f}°)",
        "lat": round(float(lat), 5),
        "lon": round(float(lon), 5),
        "admin1": admin1 or "",
        "country": country or "",
    }


def update_machine_params(
    params: Dict[str, float],
    bump_knob_version: bool = False,
) -> None:
    """Safely update machine parameter values in session state."""
    current = st.session_state.get("machine_params", {})
    bounds = st.session_state.get("machine_bounds", {})
    updated = dict(current)
    for key in ("Tevp", "Thot", "Tcold", "Th_TEC"):
        if key in params and params[key] is not None:
            val = float(params[key])
            if key in bounds:
                val = max(bounds[key]["min"], min(bounds[key]["max"], val))
            updated[key] = round(val, 2)
    st.session_state["machine_params"] = updated
    if bump_knob_version:
        st.session_state["knob_sync_version"] = int(st.session_state.get("knob_sync_version", 0)) + 1


def build_engineering_context(state: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Build a read-only engineering context dictionary from session_state or a provided dict."""
    source = st.session_state if state is None else state
    return {
        "selected_location": source.get("selected_location"),
        "lat": source.get("lat"),
        "lon": source.get("lon"),
        "weather_data": source.get("weather_data"),
        "koppen_data": source.get("koppen_data"),
        "machine_params": source.get("machine_params"),
        "target_water_litres": source.get("target_water_litres"),
        "recommended_config": source.get("recommended_config"),
        "ml_prediction": source.get("ml_prediction"),
        "thermo_result": source.get("thermo_result"),
        "current_water_output": source.get("current_water_output"),
        "inner_filament_material": source.get("inner_filament_material", "copper_c11000"),
        "inner_filament_length": source.get("inner_filament_length"),
        "filament_design_result": source.get("filament_design_result"),
        "engineering_backend_status": source.get("engineering_backend_status", "PENDING"),
        "engineering_time_range": source.get("engineering_time_range", "Daily"),
        "engineering_design_applied": source.get("engineering_design_applied", False),
        "dataset_result": source.get("dataset_result"),
    }


def update_filament_length_state(
    length: Optional[float],
    material_id: Optional[str] = None,
    design_result: Optional[Any] = None,
    state: Optional[Dict[str, Any]] = None,
) -> None:
    """Persist inner filament length, material, and design result without altering other keys."""
    target = st.session_state if state is None else state
    target["inner_filament_length"] = float(length) if length is not None else None
    if material_id is not None:
        target["inner_filament_material"] = str(material_id)
    if design_result is not None:
        target["filament_design_result"] = design_result
