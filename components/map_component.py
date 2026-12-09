"""Interactive Folium Map Component for Location Selection & Regional Visualization."""

from typing import Any, Dict, List, Optional
import folium
import streamlit as st
from streamlit_folium import st_folium

from services.geocoding_service import reverse_geocode_location, search_locations
from services.koppen_service import lookup_koppen_climate
from services.weather_service import fetch_realtime_weather
from utils.config import INDIA_MAP_CENTER, INDIA_MAP_ZOOM
from utils.session_state import set_selected_location


def refresh_environmental_and_climate_data(lat: float, lon: float) -> None:
    """Fetch live Open-Meteo weather telemetry and lookup geospatial Köppen climate."""
    koppen_res = lookup_koppen_climate(lat, lon)
    st.session_state["koppen_data"] = {
        "available": koppen_res.available,
        "code": koppen_res.code,
        "name": koppen_res.name,
        "group": koppen_res.group,
        "description": koppen_res.description,
        "source": koppen_res.source,
    }

    weather_res = fetch_realtime_weather(lat, lon)
    if weather_res.success:
        st.session_state["weather_data"] = {
            "ambient_temp_c": weather_res.ambient_temp_c,
            "relative_humidity_pct": weather_res.relative_humidity_pct,
            "wind_speed_ms": weather_res.wind_speed_ms,
            "pressure_hpa": weather_res.pressure_hpa,
            "pressure_mmhg": weather_res.pressure_mmhg,
            "solar_radiation_wm2": weather_res.solar_radiation_wm2,
            "dew_point_c": weather_res.dew_point_c,
            "weather_description": weather_res.weather_description,
            "observation_time": weather_res.observation_time,
            "timezone": weather_res.timezone,
            "fetched_at_utc": weather_res.fetched_at_utc,
            "hourly_series": weather_res.hourly_series,
        }
        st.session_state["weather_status"] = "CONNECTED"
        st.session_state["weather_error"] = None
        st.session_state["weather_last_updated"] = weather_res.fetched_at_utc
    else:
        st.session_state["weather_status"] = "ERROR"
        st.session_state["weather_error"] = weather_res.error


def build_india_folium_map(
    lat: float,
    lon: float,
    location_name: str,
    zoom: int = INDIA_MAP_ZOOM,
    weather_data: Optional[Dict[str, Any]] = None,
    koppen_data: Optional[Dict[str, Any]] = None,
    show_regional_halo: bool = False,
) -> folium.Map:
    """Create a light-themed Folium map centered on India or the selected marker."""
    m = folium.Map(
        location=[lat, lon] if zoom > 6 else INDIA_MAP_CENTER,
        zoom_start=zoom,
        tiles=None,
        control_scale=True,
    )
    folium.TileLayer(
        tiles="https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png",
        attr="&copy; OpenStreetMap contributors &copy; CARTO",
        name="Light Map",
        control=True,
    ).add_to(m)
    folium.TileLayer(
        tiles="OpenStreetMap",
        name="OpenStreetMap",
        control=True,
    ).add_to(m)
    folium.LayerControl(position="topright").add_to(m)

    popup_lines = [f"<b>{location_name}</b>", f"Lat: {lat:.4f}°, Lon: {lon:.4f}°"]
    if weather_data:
        popup_lines.append(
            f"Ta: {weather_data.get('ambient_temp_c', '—')} °C | RH: {weather_data.get('relative_humidity_pct', '—')}%"
        )
        popup_lines.append(
            f"Dew Pt: {weather_data.get('dew_point_c', '—')} °C | Solar: {weather_data.get('solar_radiation_wm2', '—')} W/m²"
        )
    if koppen_data:
        popup_lines.append(f"Climate: {koppen_data.get('code', 'Unavailable')} — {koppen_data.get('name', '')}")

    folium.Marker(
        location=[lat, lon],
        tooltip=location_name,
        popup=folium.Popup("<br/>".join(popup_lines), max_width=280),
        icon=folium.Icon(color="blue", icon="tint", prefix="fa"),
    ).add_to(m)

    if show_regional_halo:
        rh = (weather_data or {}).get("relative_humidity_pct")
        halo_color = "#16a34a" if (rh is not None and rh >= 65) else ("#0284c7" if (rh is not None and rh >= 40) else "#d97706")
        folium.Circle(
            location=[lat, lon],
            radius=65000,
            color=halo_color,
            fill=True,
            fill_color=halo_color,
            fill_opacity=0.14,
            weight=2,
            tooltip=f"Regional Evaluation Zone ({location_name})",
        ).add_to(m)

    return m


def build_india_optimization_map(
    location_results: List[Any],
    selected_location_id: Optional[str] = None,
    model_connected: bool = True,
) -> folium.Map:
    """
    Create an interactive India optimization map displaying candidate locations
    with Green (Suitable), Yellow (Moderately Suitable), Red (Unsuitable), or
    Gray (Model Integration Pending) markers.
    """
    m = folium.Map(
        location=INDIA_MAP_CENTER,
        zoom_start=INDIA_MAP_ZOOM,
        tiles=None,
        control_scale=True,
    )
    folium.TileLayer(
        tiles="https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png",
        attr="&copy; OpenStreetMap contributors &copy; CARTO",
        name="Light Engineering Map",
        control=True,
    ).add_to(m)
    folium.TileLayer(
        tiles="OpenStreetMap",
        name="OpenStreetMap",
        control=True,
    ).add_to(m)
    folium.LayerControl(position="topright").add_to(m)

    tier_styles = {
        "SUITABLE": ("#16a34a", "#14532d", "Suitable"),
        "MODERATELY_SUITABLE": ("#eab308", "#854d0e", "Moderately Suitable"),
        "UNSUITABLE": ("#dc2626", "#7f1d1d", "Unsuitable"),
        "MODEL_PENDING": ("#64748b", "#334155", "Model Integration Pending"),
    }

    for item in location_results:
        loc = item.location
        w = item.weather_data or {}
        koppen = item.koppen or {}
        tier = item.suitability_tier if model_connected else "MODEL_PENDING"
        fill_hex, stroke_hex, tier_label = tier_styles.get(
            tier, ("#64748b", "#334155", "Pending")
        )
        is_selected = selected_location_id == loc.location_id

        if is_selected:
            folium.CircleMarker(
                location=[loc.lat, loc.lon],
                radius=15,
                color="#0284c7",
                weight=3,
                fill=True,
                fill_color="#38bdf8",
                fill_opacity=0.22,
            ).add_to(m)

        ta = f"{w['ambient_temp_c']:.1f} °C" if w.get("ambient_temp_c") is not None else "—"
        rh = f"{w['relative_humidity_pct']:.0f}%" if w.get("relative_humidity_pct") is not None else "—"
        dp = f"{w['dew_point_c']:.1f} °C" if w.get("dew_point_c") is not None else "—"
        k_code = koppen.get("code", "—")

        if model_connected and item.estimated_hourly_rate_l_h is not None:
            rate_str = f"{item.estimated_hourly_rate_l_h:.3f} L/h"
            dur_str = item.time_estimate.formatted_duration if item.time_estimate else "N/A"
            rank_str = f"#{item.rank}" if item.rank is not None else "—"
            p = (item.best_config.params if item.best_config else None) or {}
            cfg_str = (
                f"Tevp {p.get('Tevp', '—')}°C | Thot {p.get('Thot', '—')}°C | "
                f"Tcold {p.get('Tcold', '—')}°C | Th,TEC {p.get('Th_TEC', '—')}°C"
            )
            model_html = (
                f"<b>Rank:</b> {rank_str} ({tier_label})<br/>"
                f"<b>Avg Rate:</b> {rate_str}<br/>"
                f"<b>Est. Time:</b> {dur_str}<br/>"
                f"<b>Config:</b> {cfg_str}"
            )
        else:
            model_html = "<b>Status:</b> MODEL INTEGRATION PENDING"

        popup_html = (
            f"<div style='font-family:Inter,sans-serif; font-size:12px; line-height:1.45;'>"
            f"<div style='font-weight:700; font-size:13px; color:#0f172a;'>{loc.name}, {loc.state}</div>"
            f"<div style='color:#475569; margin-bottom:4px;'>Climate: {k_code} — {koppen.get('name', '')}</div>"
            f"<b>Live Weather:</b> Ta {ta} | RH {rh} | DewPt {dp}<br/>"
            f"{model_html}"
            f"</div>"
        )

        tooltip_txt = f"{loc.name} ({loc.state}) — {tier_label}"
        folium.CircleMarker(
            location=[loc.lat, loc.lon],
            radius=9 if is_selected else 7.5,
            color="#ffffff" if is_selected else stroke_hex,
            weight=2.5 if is_selected else 1.8,
            fill=True,
            fill_color=fill_hex,
            fill_opacity=0.92,
            tooltip=tooltip_txt,
            popup=folium.Popup(popup_html, max_width=310),
        ).add_to(m)

    return m


def render_location_selector_and_map(map_height: int = 385) -> None:
    """
    Render location search box, 'Fetch Environmental Data' button, and interactive Folium map.
    """
    search_col, btn_col = st.columns([3.2, 1.3])
    with search_col:
        query = st.text_input(
            "Search Indian Location",
            value=st.session_state.get("search_query", ""),
            placeholder="Search city or coordinates (e.g., Chennai, Mumbai, Jaipur, Bengaluru)",
            label_visibility="collapsed",
            key="loc_search_input",
        )
    with btn_col:
        search_clicked = st.button("Search", use_container_width=True, key="btn_search_loc")

    if search_clicked and query.strip():
        st.session_state["search_query"] = query.strip()
        with st.spinner("Searching locations..."):
            results, err = search_locations(query.strip(), count=8, india_only=True)
            if err:
                st.error(err)
            elif not results:
                results, err = search_locations(query.strip(), count=6, india_only=False)
                if err:
                    st.error(err)
                elif not results:
                    st.warning(f"No matching locations found for '{query.strip()}'.")
            st.session_state["search_results"] = results

    results = st.session_state.get("search_results", [])
    if results:
        options = {r.display_name: r for r in results}
        selected_label = st.selectbox(
            "Matching locations",
            options=list(options.keys()),
            key="loc_candidate_select",
        )
        apply_col, clear_col = st.columns([2, 1])
        with apply_col:
            if st.button("Select & Fetch Weather", use_container_width=True, key="btn_apply_search"):
                chosen = options[selected_label]
                set_selected_location(
                    lat=chosen.lat,
                    lon=chosen.lon,
                    name=chosen.display_name,
                    admin1=chosen.admin1,
                    country=chosen.country,
                )
                with st.spinner("Fetching environmental telemetry..."):
                    refresh_environmental_and_climate_data(chosen.lat, chosen.lon)
                st.rerun()
        with clear_col:
            if st.button("Clear", use_container_width=True, key="btn_clear_search"):
                st.session_state["search_results"] = []
                st.rerun()

    lat = float(st.session_state["lat"])
    lon = float(st.session_state["lon"])
    loc = st.session_state["selected_location"]

    info_col, fetch_col = st.columns([2.2, 1.4])
    with info_col:
        st.markdown(
            f"""
            <div style="background:#ffffff; border:1px solid #dde5ef; border-radius:8px;
                        padding:8px 12px; font-size:0.82rem; color:#0f172a;">
              <strong>{loc.get('name', 'Custom')}</strong>
              &nbsp;&middot;&nbsp;
              <span style="font-family:'JetBrains Mono',monospace; color:#0284c7;">
                {lat:.4f}°, {lon:.4f}°
              </span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with fetch_col:
        if st.button("Fetch Environmental Data", use_container_width=True, key="btn_fetch_env"):
            with st.spinner("Fetching Open-Meteo telemetry..."):
                refresh_environmental_and_climate_data(lat, lon)

    fmap = build_india_folium_map(
        lat=lat,
        lon=lon,
        location_name=loc.get("name", "Selected Location"),
        zoom=INDIA_MAP_ZOOM,
        weather_data=st.session_state.get("weather_data"),
        koppen_data=st.session_state.get("koppen_data"),
    )

    map_state = st_folium(
        fmap,
        height=map_height,
        width=None,
        returned_objects=["last_clicked"],
        key="india_interactive_map",
    )

    if map_state and map_state.get("last_clicked"):
        clicked = map_state["last_clicked"]
        c_lat = round(float(clicked["lat"]), 5)
        c_lon = round(float(clicked["lng"]), 5)
        if abs(c_lat - lat) > 1e-4 or abs(c_lon - lon) > 1e-4:
            with st.spinner("Updating location & weather..."):
                geo = reverse_geocode_location(c_lat, c_lon)
                set_selected_location(
                    lat=c_lat,
                    lon=c_lon,
                    name=geo.display_name,
                    admin1=geo.admin1,
                    country=geo.country,
                )
                refresh_environmental_and_climate_data(c_lat, c_lon)
            st.rerun()

    if st.session_state.get("weather_status") == "ERROR" and st.session_state.get("weather_error"):
        st.error(st.session_state["weather_error"])
