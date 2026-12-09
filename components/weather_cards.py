"""Telemetry Instrument Matrix for Environmental, Climate, and Machine Data."""

from typing import Any, Dict, Optional
import streamlit as st


def render_telemetry_cards(
    weather_data: Optional[Dict[str, Any]],
    koppen_data: Optional[Dict[str, Any]],
    machine_params: Dict[str, float],
) -> None:
    """Render the 8 core telemetry and machine readouts as a dense stepped instrument bay."""
    w = weather_data or {}
    k = koppen_data or {}

    ta = f"{w['ambient_temp_c']:.1f} °C" if w.get("ambient_temp_c") is not None else "—"
    rh = f"{w['relative_humidity_pct']:.1f}%" if w.get("relative_humidity_pct") is not None else "—"
    rad = f"{w['solar_radiation_wm2']:.0f} W/m²" if w.get("solar_radiation_wm2") is not None else "—"
    wind = f"{w['wind_speed_ms']:.2f} m/s" if w.get("wind_speed_ms") is not None else "—"
    press = f"{w['pressure_mmhg']:.1f} mmHg" if w.get("pressure_mmhg") is not None else "—"
    press_sub = f"{w['pressure_hpa']:.1f} hPa surface" if w.get("pressure_hpa") is not None else "Awaiting telemetry"
    dp = f"{w['dew_point_c']:.1f} °C" if w.get("dew_point_c") is not None else "—"

    if w.get("dew_point_c") is not None:
        margin = float(w["dew_point_c"]) - float(machine_params["Tevp"])
        dp_sub = (
            f"Tevp is {margin:.1f} °C below dew point"
            if margin > 0
            else f"Tevp is {abs(margin):.1f} °C above dew point"
        )
    else:
        dp_sub = "Condensation threshold"

    if k.get("available"):
        koppen_val = f"{k.get('code', '')}"
        koppen_sub = f"{k.get('name', '')}"
    else:
        koppen_val = "Unavailable"
        koppen_sub = "Climate classification unavailable"

    mach_val = f"{machine_params['Tevp']:.1f}° / {machine_params['Tcold']:.1f}°"
    mach_sub = f"Thot {machine_params['Thot']:.1f} °C · Th,TEC {machine_params['Th_TEC']:.1f} °C"

    obs_time = w.get("observation_time") or "Awaiting fetch"
    w_desc = w.get("weather_description") or "No live data"

    html = f"""
    <div class="awg-telemetry-grid">
      <div class="awg-tile awg-tile-featured">
        <div class="awg-tile-label">Relative Humidity</div>
        <div class="awg-tile-value">{rh}</div>
        <div class="awg-tile-sub">Observed {obs_time}</div>
      </div>
      <div class="awg-tile" style="--tile-bar: #b84a14;">
        <div class="awg-tile-label">Ambient Temperature</div>
        <div class="awg-tile-value">{ta}</div>
        <div class="awg-tile-sub">{w_desc}</div>
      </div>
      <div class="awg-tile awg-tile-toned" style="--tile-bar: #006d77;">
        <div class="awg-tile-label">Dew Point Temperature</div>
        <div class="awg-tile-value">{dp}</div>
        <div class="awg-tile-sub">{dp_sub}</div>
      </div>
      <div class="awg-tile" style="--tile-bar: #9a5404;">
        <div class="awg-tile-label">Solar Irradiance</div>
        <div class="awg-tile-value">{rad}</div>
        <div class="awg-tile-sub">Instantaneous shortwave</div>
      </div>
    </div>

    <div class="awg-telemetry-grid">
      <div class="awg-tile awg-tile-toned" style="--tile-bar: #005288;">
        <div class="awg-tile-label">Active Evaporator / Cold Side</div>
        <div class="awg-tile-value">{mach_val}</div>
        <div class="awg-tile-sub">{mach_sub}</div>
      </div>
      <div class="awg-tile" style="--tile-bar: #0d1e29;">
        <div class="awg-tile-label">Barometric Pressure</div>
        <div class="awg-tile-value">{press}</div>
        <div class="awg-tile-sub">{press_sub}</div>
      </div>
      <div class="awg-tile awg-tile-toned" style="--tile-bar: #005288;">
        <div class="awg-tile-label">Wind Velocity</div>
        <div class="awg-tile-value">{wind}</div>
        <div class="awg-tile-sub">10 m intake airflow</div>
      </div>
      <div class="awg-tile" style="--tile-bar: {'#1b6e44' if k.get('available') else '#9a5404'};">
        <div class="awg-tile-label">Köppen Climate Zone</div>
        <div class="awg-tile-value">{koppen_val}</div>
        <div class="awg-tile-sub">{koppen_sub}</div>
      </div>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)
