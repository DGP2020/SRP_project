"""Shared architectural instrument masthead, section headers, and CSS loader."""

import streamlit as st

from models.model_interface import get_active_model_adapter
from utils.config import APP_TITLE, ASSETS_DIR


def inject_global_styles() -> None:
    """Inject custom light-theme architectural CSS into the active Streamlit page."""
    css_path = ASSETS_DIR / "styles.css"
    if css_path.exists():
        css = css_path.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def render_top_header(subtitle: str = "Real-time psychrometric condensation console and regional yield simulator") -> None:
    """Render the full-width architectural instrument masthead."""
    weather_status = st.session_state.get("weather_status", "NOT_FETCHED")
    if weather_status == "CONNECTED":
        weather_val = "Live Open-Meteo"
        weather_bar = "#38a3d1"
    elif weather_status == "ERROR":
        weather_val = "Feed Error"
        weather_bar = "#d94f52"
    else:
        weather_val = "Standby"
        weather_bar = "#d4942a"

    model_status = get_active_model_adapter().get_status()
    if model_status.is_connected:
        model_val = model_status.model_name
        model_bar = "#2ea068"
    else:
        model_val = "Not Integrated"
        model_bar = "#d4942a"

    sel_loc = st.session_state.get("selected_location") or {}
    loc_name = str(sel_loc.get("name", "India")).split(",")[0]
    lat = st.session_state.get("lat")
    lon = st.session_state.get("lon")
    coord_str = f"{loc_name} ({float(lat):.2f}°N, {float(lon):.2f}°E)" if (lat is not None and lon is not None) else loc_name

    st.markdown(
        f"""
        <header class="awg-masthead">
          <div>
            <h1 class="awg-masthead-title">{APP_TITLE}</h1>
            <div class="awg-masthead-sub">{subtitle}</div>
          </div>
          <div class="awg-masthead-status-grid">
            <div class="awg-status-cell" style="--cell-bar: #2ea068;">
              <div class="awg-status-cell-label">Active Station</div>
              <div class="awg-status-cell-val">{coord_str}</div>
            </div>
            <div class="awg-status-cell" style="--cell-bar: {weather_bar};">
              <div class="awg-status-cell-label">Telemetry Feed</div>
              <div class="awg-status-cell-val">{weather_val}</div>
            </div>
            <div class="awg-status-cell" style="--cell-bar: {model_bar};">
              <div class="awg-status-cell-label">ML Yield Engine</div>
              <div class="awg-status-cell-val">{model_val}</div>
            </div>
          </div>
        </header>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(title: str, tag: str = "", compact: bool = False) -> None:
    """Render a bold Cabinet Grotesk section header with a solid 4px ink baseline."""
    cls = "awg-section-header compact" if compact else "awg-section-header"
    meta_html = f'<span class="awg-section-meta">{tag}</span>' if tag else ""
    st.markdown(
        f"""
        <div class="{cls}">
          <h2>{title}</h2>
          {meta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )
