"""Interactive Plotly psychrometric chart, inline SVG P&ID schematic, and telemetry charts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import plotly.graph_objects as go

from src.physics import calc_dew_point, calc_humidity_ratio


def _get_field(state: Any, key: str, default: Any = None) -> Any:
    """Read an attribute or mapping key uniformly from SandboxTickPayload or dict."""
    if isinstance(state, Mapping):
        return state.get(key, default)
    return getattr(state, key, default)


def render_psychrometric_chart(
    ambient_temp_c: float,
    rh_pct: float,
    tevp_c: float,
    pressure_kpa: float = 101.325,
    defrost_active: bool = False,
) -> go.Figure:
    """Render live Plotly Psychrometric Chart (T_db 0-50 C vs omega g/kg) with condensation window."""
    t_grid = [float(t) for t in range(0, 51)]
    fig = go.Figure()

    rh_levels: tuple[tuple[float, str, str, str], ...] = (
        (100.0, "100% RH (Saturation)", "#38bdf8", "solid"),
        (80.0, "80% RH", "#60a5fa", "dot"),
        (60.0, "60% RH", "#93c5fd", "dot"),
        (40.0, "40% RH", "#cbd5e1", "dash"),
        (20.0, "20% RH", "#94a3b8", "dash"),
    )

    for rh_level, label, color, dash in rh_levels:
        omega_curve = [
            calc_humidity_ratio(t, rh_level, pressure_kpa) * 1000.0 for t in t_grid
        ]
        fig.add_trace(
            go.Scatter(
                x=t_grid,
                y=omega_curve,
                mode="lines",
                name=label,
                line={"color": color, "width": 2.4 if rh_level == 100.0 else 1.2, "dash": dash},
                hovertemplate=f"{label}<br>Tdb: %{{x:.1f}} °C<br>ω: %{{y:.2f}} g/kg<extra></extra>",
            )
        )

    rh_clamped = min(100.0, max(1.0, float(rh_pct)))
    dew_point = calc_dew_point(ambient_temp_c, rh_clamped)
    omega_amb_g = calc_humidity_ratio(ambient_temp_c, rh_clamped, pressure_kpa) * 1000.0
    omega_evp_g = calc_humidity_ratio(tevp_c, 100.0, pressure_kpa) * 1000.0

    condensation_open = (not defrost_active) and (tevp_c < dew_point) and (omega_amb_g > omega_evp_g)
    if condensation_open:
        sat_t_pts = [
            tevp_c + (dew_point - tevp_c) * (i / 10.0) for i in range(11)
        ]
        sat_w_pts = [
            calc_humidity_ratio(t, 100.0, pressure_kpa) * 1000.0 for t in sat_t_pts
        ]
        poly_x = sat_t_pts + [ambient_temp_c, ambient_temp_c, tevp_c]
        poly_y = sat_w_pts + [omega_amb_g, omega_evp_g, omega_evp_g]
    else:
        poly_x = []
        poly_y = []

    fig.add_trace(
        go.Scatter(
            x=poly_x,
            y=poly_y,
            fill="toself",
            fillcolor="rgba(16, 185, 129, 0.22)",
            line={"color": "rgba(16, 185, 129, 0.65)", "width": 1.2},
            mode="lines",
            name="Condensation Window",
            hoverinfo="skip",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=[ambient_temp_c],
            y=[omega_amb_g],
            mode="markers+text",
            name="Ambient Intake State",
            text=[f"Ambient ({ambient_temp_c:.1f}°C, {rh_clamped:.0f}%)"],
            textposition="top left",
            marker={"color": "#f59e0b", "size": 12, "symbol": "circle", "line": {"color": "#ffffff", "width": 1.5}},
            hovertemplate="Ambient Intake<br>Tdb: %{x:.1f} °C<br>ω: %{y:.2f} g/kg<extra></extra>",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=[tevp_c],
            y=[omega_evp_g],
            mode="markers+text",
            name="Evaporator Coil Point",
            text=[f"Coil ({tevp_c:.1f}°C)"],
            textposition="bottom right",
            marker={"color": "#06b6d4", "size": 12, "symbol": "diamond", "line": {"color": "#ffffff", "width": 1.5}},
            hovertemplate="Evaporator Coil<br>Tevp: %{x:.1f} °C<br>ω_sat: %{y:.2f} g/kg<extra></extra>",
        )
    )

    if defrost_active:
        status_note = f"FROST GUARD ACTIVE (Tevp={tevp_c:.1f}°C <= 0.5°C) — Δω Collapsed"
        note_color = "#38bdf8"
    elif not condensation_open:
        status_note = f"NO CONDENSATION (Tevp={tevp_c:.1f}°C >= Tdp={dew_point:.1f}°C)"
        note_color = "#ef4444"
    else:
        delta_w = omega_amb_g - omega_evp_g
        status_note = f"ACTIVE CONDENSATION: Δω = {delta_w:.2f} g/kg | Tdp = {dew_point:.1f}°C"
        note_color = "#10b981"

    fig.add_annotation(
        x=0.02,
        y=0.97,
        xref="paper",
        yref="paper",
        text=status_note,
        showarrow=False,
        font={"size": 12, "color": note_color},
        bgcolor="rgba(15, 23, 42, 0.85)",
        bordercolor=note_color,
        borderwidth=1,
        borderpad=5,
    )

    fig.update_layout(
        title="Live Psychrometric Chart & Condensation Window",
        xaxis_title="Dry-Bulb Temperature Tdb (°C)",
        yaxis_title="Humidity Ratio ω (g_water / kg_dry_air)",
        xaxis={"range": [0, 50], "gridcolor": "rgba(148,163,184,0.18)"},
        yaxis={"range": [0, 45], "gridcolor": "rgba(148,163,184,0.18)"},
        template="plotly_dark",
        height=420,
        margin={"l": 50, "r": 25, "t": 50, "b": 45},
        legend={"orientation": "h", "yanchor": "bottom", "y": -0.32, "xanchor": "center", "x": 0.5},
    )
    return fig


def render_pid_schematic(state: Any) -> str:
    """Render a zero-JS inline SVG P&ID process schematic for the AWG Digital Twin."""
    t_amb = float(_get_field(state, "Ambient_Temp", 29.0))
    rh = float(_get_field(state, "Relative_Humidity", 75.0))
    t_dp = float(_get_field(state, "Dew_Point_Temp", 24.0))
    pm25 = float(_get_field(state, "PM2_5", 22.0))
    tevp = float(_get_field(state, "Tevp", 12.0))
    tcold = float(_get_field(state, "Tcold", 9.5))
    thot = float(_get_field(state, "Thot", 58.0))
    th_tec = float(_get_field(state, "Th_TEC", 48.0))
    eff_cfm = float(_get_field(state, "effective_cfm", 115.0))
    nom_cfm = float(_get_field(state, "nominal_cfm", 115.0))
    yield_l = float(_get_field(state, "yield_l", 0.45))
    tank_l = float(_get_field(state, "tank_level_l", 2.0))
    tank_cap = max(1e-6, float(_get_field(state, "tank_capacity_l", 20.0)))
    tds_ppm = float(_get_field(state, "tds_ppm", 58.0))
    uv_mw = float(_get_field(state, "uv_intensity_mw_cm2", 42.0))
    uv_ok = bool(_get_field(state, "uv_sterilization_ok", True))
    filter_pct = float(_get_field(state, "filter_health_pct", 100.0))
    defrost_active = bool(_get_field(state, "defrost_active", False))
    condensation_active = bool(_get_field(state, "condensation_active", True))
    fault_mode = str(_get_field(state, "fault_mode", "normal"))
    q_latent_kw = float(_get_field(state, "q_latent_kw", 0.0))

    fill_ratio = min(1.0, max(0.0, tank_l / tank_cap))
    max_bar_h = 110.0
    fill_h = max_bar_h * fill_ratio
    tank_bottom_y = 355.0
    fill_y = tank_bottom_y - fill_h

    intake_color = "#ef4444" if t_amb >= 35.0 else ("#f59e0b" if t_amb >= 26.0 else "#eab308")
    exhaust_color = "#38bdf8" if tevp <= 10.0 else "#22d3ee"
    heatsink_color = "#dc2626" if th_tec > 75.0 else ("#f97316" if th_tec > 65.0 else "#fb923c")
    filter_color = "#ef4444" if (fault_mode == "filter_clogging" or filter_pct < 40.0) else "#22c55e"
    uv_color = "#22c55e" if uv_ok else "#ef4444"
    coil_color = "#38bdf8" if defrost_active else ("#10b981" if condensation_active else "#94a3b8")

    if defrost_active:
        status_badge = "DEFROST GUARD ACTIVE"
        badge_fill = "#0369a1"
    elif th_tec > 75.0:
        status_badge = "THERMAL RUNAWAY ALERT"
        badge_fill = "#b91c1c"
    elif fault_mode == "filter_clogging":
        status_badge = "FILTER CLOGGING FAULT"
        badge_fill = "#b45309"
    elif not uv_ok:
        status_badge = "UV-C STERILIZATION ALERT"
        badge_fill = "#b91c1c"
    elif not condensation_active:
        status_badge = "DRY COIL (Tevp >= Tdp)"
        badge_fill = "#475569"
    else:
        status_badge = "CONDENSING NOMINAL"
        badge_fill = "#047857"

    uv_label = "UV-C OK" if uv_ok else "UV-C FAULT"

    return f"""<svg viewBox="0 0 1120 420" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="AWG Process P&amp;ID Schematic">
  <defs>
    <marker id="arrow-warm" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="{intake_color}" />
    </marker>
    <marker id="arrow-cool" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="{exhaust_color}" />
    </marker>
    <marker id="arrow-water" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#38bdf8" />
    </marker>
  </defs>

  <rect x="0" y="0" width="1120" height="420" rx="14" fill="#0f172a" stroke="#334155" stroke-width="2" />

  <text x="24" y="34" fill="#f8fafc" font-family="system-ui, sans-serif" font-size="18" font-weight="700">AWG Thermodynamic Process P&amp;ID (SIL Sandbox)</text>
  <rect x="780" y="14" width="316" height="28" rx="6" fill="{badge_fill}" />
  <text x="938" y="33" text-anchor="middle" fill="#ffffff" font-family="system-ui, sans-serif" font-size="13" font-weight="700">{status_badge}</text>

  <!-- Warm/Humid Intake Airflow -->
  <line x1="28" y1="125" x2="92" y2="125" stroke="{intake_color}" stroke-width="5" marker-end="url(#arrow-warm)" />
  <text x="24" y="96" fill="#e2e8f0" font-family="system-ui, sans-serif" font-size="12" font-weight="600">Air Intake</text>
  <text x="24" y="112" fill="{intake_color}" font-family="monospace" font-size="11">{t_amb:.1f}C | {rh:.0f}% RH</text>

  <!-- Stage 1: PM2.5 Intake Filter -->
  <rect x="98" y="75" width="150" height="100" rx="10" fill="#1e293b" stroke="{filter_color}" stroke-width="2.5" />
  <text x="173" y="98" text-anchor="middle" fill="#f8fafc" font-family="system-ui, sans-serif" font-size="13" font-weight="700">PM2.5 Filter</text>
  <text x="173" y="120" text-anchor="middle" fill="#cbd5e1" font-family="monospace" font-size="11">PM2.5: {pm25:.1f} ug/m3</text>
  <text x="173" y="138" text-anchor="middle" fill="{filter_color}" font-family="monospace" font-size="12" font-weight="700">Health: {filter_pct:.1f}%</text>
  <text x="173" y="156" text-anchor="middle" fill="#94a3b8" font-family="monospace" font-size="11">{eff_cfm:.1f}/{nom_cfm:.0f} CFM</text>

  <line x1="248" y1="125" x2="320" y2="125" stroke="{intake_color}" stroke-width="5" marker-end="url(#arrow-warm)" />

  <!-- Stage 2: TEC Cold Plate / Evaporator -->
  <rect x="326" y="68" width="210" height="114" rx="10" fill="#1e293b" stroke="{coil_color}" stroke-width="2.5" />
  <text x="431" y="92" text-anchor="middle" fill="#f8fafc" font-family="system-ui, sans-serif" font-size="13" font-weight="700">TEC Cold Plate</text>
  <text x="431" y="114" text-anchor="middle" fill="#38bdf8" font-family="monospace" font-size="12" font-weight="700">Tevp: {tevp:.1f} C | Tcold: {tcold:.1f} C</text>
  <text x="431" y="134" text-anchor="middle" fill="#cbd5e1" font-family="monospace" font-size="11">Dew Point: {t_dp:.1f} C</text>
  <text x="431" y="154" text-anchor="middle" fill="{coil_color}" font-family="monospace" font-size="12" font-weight="700">Yield: {yield_l:.3f} L/hr</text>
  <text x="431" y="172" text-anchor="middle" fill="#94a3b8" font-family="monospace" font-size="10">Q_latent: {q_latent_kw:.3f} kW</text>

  <!-- Chilled/Dry Exhaust Air -->
  <line x1="536" y1="125" x2="620" y2="125" stroke="{exhaust_color}" stroke-width="5" marker-end="url(#arrow-cool)" />
  <text x="546" y="106" fill="{exhaust_color}" font-family="system-ui, sans-serif" font-size="12" font-weight="600">Exhaust Air</text>
  <text x="546" y="146" fill="#94a3b8" font-family="monospace" font-size="11">Chilled/Dry ({eff_cfm:.0f} CFM)</text>

  <!-- Stage 3: Hot-Side Heatsink -->
  <rect x="630" y="68" width="210" height="114" rx="10" fill="#1e293b" stroke="{heatsink_color}" stroke-width="2.5" />
  <text x="735" y="92" text-anchor="middle" fill="#f8fafc" font-family="system-ui, sans-serif" font-size="13" font-weight="700">Hot-Side Heatsink</text>
  <text x="735" y="116" text-anchor="middle" fill="{heatsink_color}" font-family="monospace" font-size="12" font-weight="700">Th_TEC: {th_tec:.1f} C</text>
  <text x="735" y="136" text-anchor="middle" fill="#cbd5e1" font-family="monospace" font-size="11">Thot: {thot:.1f} C</text>
  <text x="735" y="156" text-anchor="middle" fill="#94a3b8" font-family="monospace" font-size="11">Limit: 75.0 C | Fault: {fault_mode}</text>

  <!-- Heat Rejection Link -->
  <line x1="536" y1="158" x2="624" y2="158" stroke="{heatsink_color}" stroke-width="2.5" stroke-dasharray="5,4" />

  <!-- Condensate Drain Line -> Sediment/Carbon + UV-C -> Storage Tank -->
  <line x1="431" y1="182" x2="431" y2="236" stroke="#38bdf8" stroke-width="4" marker-end="url(#arrow-water)" />
  <line x1="431" y1="295" x2="544" y2="295" stroke="#38bdf8" stroke-width="4" marker-end="url(#arrow-water)" />

  <!-- Stage 4: Sediment/Carbon Filter + UV-C -->
  <rect x="296" y="242" width="235" height="110" rx="10" fill="#1e293b" stroke="{uv_color}" stroke-width="2.5" />
  <text x="413" y="266" text-anchor="middle" fill="#f8fafc" font-family="system-ui, sans-serif" font-size="13" font-weight="700">Sediment / Carbon + UV-C</text>
  <text x="413" y="290" text-anchor="middle" fill="#cbd5e1" font-family="monospace" font-size="12">TDS: {tds_ppm:.1f} ppm (45-85)</text>
  <text x="413" y="312" text-anchor="middle" fill="{uv_color}" font-family="monospace" font-size="12" font-weight="700">{uv_label}: {uv_mw:.1f} mW/cm2</text>
  <text x="413" y="334" text-anchor="middle" fill="#94a3b8" font-family="monospace" font-size="11">Post-Mineralization Stage</text>

  <!-- Line into Tank -->
  <line x1="531" y1="295" x2="652" y2="295" stroke="#38bdf8" stroke-width="4" marker-end="url(#arrow-water)" />

  <!-- Stage 5: Storage Tank with Dynamic Fill Bar -->
  <rect x="658" y="228" width="250" height="150" rx="10" fill="#1e293b" stroke="#38bdf8" stroke-width="2.5" />
  <text x="752" y="252" text-anchor="middle" fill="#f8fafc" font-family="system-ui, sans-serif" font-size="13" font-weight="700">Storage Tank</text>
  <text x="752" y="276" text-anchor="middle" fill="#38bdf8" font-family="monospace" font-size="14" font-weight="700">{tank_l:.2f} / {tank_cap:.1f} L</text>
  <text x="752" y="300" text-anchor="middle" fill="#cbd5e1" font-family="monospace" font-size="12">Fill: {fill_ratio * 100.0:.1f}%</text>

  <!-- Tank Gauge Frame + Dynamic Bar -->
  <rect x="852" y="245" width="34" height="110" rx="4" fill="#0f172a" stroke="#64748b" stroke-width="1.5" />
  <rect id="tank-fill-bar" x="854" y="{fill_y:.2f}" width="30" height="{fill_h:.2f}" rx="2" fill="#0ea5e9" />
</svg>"""


def render_yield_history_chart(history: Sequence[Any]) -> go.Figure:
    """Render time-series water yield and tank level chart across sandbox ticks."""
    fig = go.Figure()
    if not history:
        fig.update_layout(
            title="Water Yield & Storage Trajectory (Step simulation to populate)",
            template="plotly_dark",
            height=340,
        )
        return fig

    ticks = [_get_field(row, "tick", idx + 1) for idx, row in enumerate(history)]
    yields = [float(_get_field(row, "yield_l", 0.0)) for row in history]
    tanks = [float(_get_field(row, "tank_level_l", 0.0)) for row in history]

    fig.add_trace(
        go.Scatter(
            x=ticks,
            y=yields,
            mode="lines+markers",
            name="Water Yield (L/hr)",
            line={"color": "#10b981", "width": 2.4},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=ticks,
            y=tanks,
            mode="lines",
            name="Tank Level (L)",
            yaxis="y2",
            line={"color": "#38bdf8", "width": 2.0, "dash": "dot"},
        )
    )
    fig.update_layout(
        title="Water Yield & Storage Trajectory",
        xaxis_title="Simulation Tick",
        yaxis={"title": "Yield (L/hr)"},
        yaxis2={"title": "Tank Level (L)", "overlaying": "y", "side": "right", "range": [0, 21]},
        template="plotly_dark",
        height=340,
        margin={"l": 50, "r": 50, "t": 45, "b": 40},
    )
    return fig


def render_thermal_profile_chart(history: Sequence[Any]) -> go.Figure:
    """Render thermal trajectory (Tamb, Tdp, Tevp, Th_TEC) with 75 C runaway limit."""
    fig = go.Figure()
    if not history:
        fig.update_layout(
            title="Thermal Profile (Step simulation to populate)",
            template="plotly_dark",
            height=340,
        )
        return fig

    ticks = [_get_field(row, "tick", idx + 1) for idx, row in enumerate(history)]
    for key, name, color in (
        ("Ambient_Temp", "Ambient Temp (°C)", "#f59e0b"),
        ("Dew_Point_Temp", "Dew Point (°C)", "#a78bfa"),
        ("Tevp", "Evaporator Tevp (°C)", "#38bdf8"),
        ("Th_TEC", "Heatsink Th_TEC (°C)", "#ef4444"),
    ):
        fig.add_trace(
            go.Scatter(
                x=ticks,
                y=[float(_get_field(row, key, 0.0)) for row in history],
                mode="lines",
                name=name,
                line={"color": color, "width": 2.0},
            )
        )

    fig.add_hline(y=75.0, line_dash="dash", line_color="#dc2626", annotation_text="75°C Runaway Limit")
    fig.update_layout(
        title="Thermal Profile & Safety Envelope",
        xaxis_title="Simulation Tick",
        yaxis_title="Temperature (°C)",
        template="plotly_dark",
        height=340,
        margin={"l": 50, "r": 25, "t": 45, "b": 40},
    )
    return fig


def render_shap_bar_chart(shap_top_features: Mapping[str, float]) -> go.Figure:
    """Render horizontal bar chart of top-5 SHAP feature attributions."""
    fig = go.Figure()
    if not shap_top_features:
        fig.update_layout(
            title="Live SHAP Attribution (No features yet)",
            template="plotly_dark",
            height=300,
        )
        return fig

    sorted_items = sorted(shap_top_features.items(), key=lambda item: abs(item[1]))
    features = [item[0] for item in sorted_items]
    values = [float(item[1]) for item in sorted_items]
    colors = ["#10b981" if val >= 0 else "#ef4444" for val in values]

    fig.add_trace(
        go.Bar(
            x=values,
            y=features,
            orientation="h",
            marker_color=colors,
        )
    )
    fig.update_layout(
        title="Top-5 SHAP Prediction Drivers",
        xaxis_title="SHAP Value (L)",
        template="plotly_dark",
        height=300,
        margin={"l": 120, "r": 20, "t": 45, "b": 40},
    )
    return fig
