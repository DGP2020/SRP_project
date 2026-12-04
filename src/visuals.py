"""Interactive Plotly psychrometric chart, inline SVG P&ID schematic, and telemetry charts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import plotly.graph_objects as go

from src.physics import calc_dew_point, calc_humidity_ratio

_FONT_FAMILY = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif"
_INK = "#0F213B"
_MUTED = "#64748B"
_GRID = "#E2E8F0"
_PLOT_BG = "#F8FAFC"
_PAPER_BG = "#FFFFFF"


def _get_field(state: Any, key: str, default: Any = None) -> Any:
    """Read an attribute or mapping key uniformly from SandboxTickPayload or dict."""
    if isinstance(state, Mapping):
        return state.get(key, default)
    return getattr(state, key, default)


def _base_light_layout(
    title: str,
    height: int = 340,
    margin: dict[str, int] | None = None,
) -> dict[str, Any]:
    return {
        "title": {
            "text": title,
            "font": {"family": _FONT_FAMILY, "size": 15, "color": _INK},
            "x": 0.0,
            "xanchor": "left",
        },
        "font": {"family": _FONT_FAMILY, "size": 12, "color": _INK},
        "paper_bgcolor": _PAPER_BG,
        "plot_bgcolor": _PLOT_BG,
        "height": height,
        "margin": margin or {"l": 48, "r": 24, "t": 44, "b": 44},
        "hoverlabel": {
            "bgcolor": _INK,
            "font": {"family": _FONT_FAMILY, "size": 12, "color": "#FFFFFF"},
            "bordercolor": _INK,
        },
    }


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
        (100.0, "100% RH (Saturation)", "#0F3557", "solid"),
        (80.0, "80% RH", "#2563EB", "dot"),
        (60.0, "60% RH", "#60A5FA", "dot"),
        (40.0, "40% RH", "#94A3B8", "dash"),
        (20.0, "20% RH", "#CBD5E1", "dash"),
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
                line={"color": color, "width": 2.4 if rh_level == 100.0 else 1.25, "dash": dash},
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
            fillcolor="rgba(5, 150, 105, 0.16)",
            line={"color": "rgba(5, 150, 105, 0.7)", "width": 1.3},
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
            textfont={"size": 11, "color": _INK},
            marker={
                "color": "#D97706",
                "size": 11,
                "symbol": "circle",
                "line": {"color": "#FFFFFF", "width": 2},
            },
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
            textfont={"size": 11, "color": _INK},
            marker={
                "color": "#0F3557",
                "size": 11,
                "symbol": "diamond",
                "line": {"color": "#FFFFFF", "width": 2},
            },
            hovertemplate="Evaporator Coil<br>Tevp: %{x:.1f} °C<br>ω_sat: %{y:.2f} g/kg<extra></extra>",
        )
    )

    if defrost_active:
        status_note = f"FROST GUARD ACTIVE (Tevp={tevp_c:.1f}°C <= 0.5°C) — Δω Collapsed"
        note_color = "#0369A1"
        note_bg = "#E0F2FE"
    elif not condensation_open:
        status_note = f"NO CONDENSATION (Tevp={tevp_c:.1f}°C >= Tdp={dew_point:.1f}°C)"
        note_color = "#B91C1C"
        note_bg = "#FEE2E2"
    else:
        delta_w = omega_amb_g - omega_evp_g
        status_note = f"ACTIVE CONDENSATION: Δω = {delta_w:.2f} g/kg | Tdp = {dew_point:.1f}°C"
        note_color = "#047857"
        note_bg = "#DCFCE7"

    fig.add_annotation(
        x=0.02,
        y=0.96,
        xref="paper",
        yref="paper",
        text=status_note,
        showarrow=False,
        font={"size": 11.5, "color": note_color, "family": _FONT_FAMILY},
        bgcolor=note_bg,
        bordercolor=note_color,
        borderwidth=1,
        borderpad=6,
    )

    layout = _base_light_layout(
        title="Live Psychrometric Chart & Condensation Window",
        height=420,
        margin={"l": 56, "r": 165, "t": 48, "b": 56},
    )
    layout.update(
        xaxis={
            "title": {"text": "Dry-Bulb Temperature Tdb (°C)", "standoff": 10},
            "range": [0, 50],
            "gridcolor": _GRID,
            "zeroline": False,
            "linecolor": "#CBD5E1",
        },
        yaxis={
            "title": "Humidity Ratio ω (g/kg dry air)",
            "range": [0, 45],
            "gridcolor": _GRID,
            "zeroline": False,
            "linecolor": "#CBD5E1",
        },
        legend={
            "orientation": "v",
            "x": 1.02,
            "y": 1.0,
            "xanchor": "left",
            "yanchor": "top",
            "bgcolor": "rgba(255,255,255,0)",
            "font": {"size": 11, "color": _MUTED},
        },
    )
    fig.update_layout(**layout)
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
    tank_bottom_y = 358.0
    fill_y = tank_bottom_y - fill_h

    intake_color = "#F87171" if t_amb >= 35.0 else ("#F59E0B" if t_amb >= 26.0 else "#FBBF24")
    exhaust_color = "#38BDF8" if tevp <= 10.0 else "#60A5FA"
    heatsink_color = "#EF4444" if th_tec > 75.0 else ("#F97316" if th_tec > 65.0 else "#FB923C")
    filter_color = "#EF4444" if (fault_mode == "filter_clogging" or filter_pct < 40.0) else "#34D399"
    uv_color = "#34D399" if uv_ok else "#EF4444"
    coil_color = "#38BDF8" if defrost_active else ("#34D399" if condensation_active else "#94A3B8")

    if defrost_active:
        status_badge = "DEFROST GUARD ACTIVE"
        badge_fill = "#0284C7"
    elif th_tec > 75.0:
        status_badge = "THERMAL RUNAWAY ALERT"
        badge_fill = "#DC2626"
    elif fault_mode == "filter_clogging":
        status_badge = "FILTER CLOGGING FAULT"
        badge_fill = "#D97706"
    elif not uv_ok:
        status_badge = "UV-C STERILIZATION ALERT"
        badge_fill = "#DC2626"
    elif not condensation_active:
        status_badge = "DRY COIL (Tevp >= Tdp)"
        badge_fill = "#475569"
    else:
        status_badge = "CONDENSING NOMINAL"
        badge_fill = "#059669"

    uv_label = "UV-C OK" if uv_ok else "UV-C FAULT"
    fault_label = fault_mode.replace("_", " ").title()

    # Keep SVG free of blank lines so both st.html and Markdown renderers preserve the full DOM.
    parts = [
        '<svg viewBox="0 0 1120 420" width="100%" style="display:block;max-width:100%;height:auto;" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="AWG Process P&amp;ID Schematic">',
        "  <defs>",
        '    <marker id="arrow-warm" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">',
        f'      <path d="M 0 1 L 10 5 L 0 9 z" fill="{intake_color}" />',
        "    </marker>",
        '    <marker id="arrow-cool" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">',
        f'      <path d="M 0 1 L 10 5 L 0 9 z" fill="{exhaust_color}" />',
        "    </marker>",
        '    <marker id="arrow-water" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">',
        '      <path d="M 0 1 L 10 5 L 0 9 z" fill="#38BDF8" />',
        "    </marker>",
        "  </defs>",
        '  <rect x="0" y="0" width="1120" height="420" rx="10" fill="#0B1B32" stroke="#1E3A5F" stroke-width="1.5" />',
        '  <rect x="0" y="0" width="1120" height="52" rx="10" fill="#0F2442" />',
        '  <line x1="0" y1="52" x2="1120" y2="52" stroke="#1E3A5F" stroke-width="1" />',
        '  <text x="24" y="32" fill="#F8FAFC" font-family="Inter, system-ui, sans-serif" font-size="15" font-weight="600">AWG Thermodynamic Process P&amp;ID (SIL Sandbox)</text>',
        f'  <rect x="826" y="13" width="270" height="26" rx="13" fill="{badge_fill}" />',
        f'  <text x="961" y="30" text-anchor="middle" fill="#FFFFFF" font-family="Inter, system-ui, sans-serif" font-size="11.5" font-weight="700" letter-spacing="0.4">{status_badge}</text>',
        # Air intake line
        f'  <line x1="26" y1="130" x2="108" y2="130" stroke="{intake_color}" stroke-width="4" marker-end="url(#arrow-warm)" />',
        '  <text x="26" y="102" fill="#CBD5E1" font-family="Inter, system-ui, sans-serif" font-size="11.5" font-weight="600">Air Intake</text>',
        f'  <text x="26" y="118" fill="{intake_color}" font-family="Inter, system-ui, sans-serif" font-size="11.5" font-weight="600">{t_amb:.1f}°C · {rh:.0f}% RH</text>',
        # Stage 1: PM2.5 Filter
        f'  <rect x="116" y="76" width="176" height="108" rx="8" fill="#13294B" stroke="{filter_color}" stroke-width="2" />',
        '  <text x="204" y="100" text-anchor="middle" fill="#F8FAFC" font-family="Inter, system-ui, sans-serif" font-size="13" font-weight="700">PM2.5 Filter</text>',
        f'  <text x="204" y="122" text-anchor="middle" fill="#CBD5E1" font-family="Inter, system-ui, sans-serif" font-size="11.5">PM2.5: {pm25:.1f} µg/m³</text>',
        f'  <text x="204" y="142" text-anchor="middle" fill="{filter_color}" font-family="Inter, system-ui, sans-serif" font-size="12.5" font-weight="700">Health: {filter_pct:.1f}%</text>',
        f'  <text x="204" y="162" text-anchor="middle" fill="#94A3B8" font-family="Inter, system-ui, sans-serif" font-size="11">{eff_cfm:.1f} / {nom_cfm:.0f} CFM</text>',
        f'  <line x1="292" y1="130" x2="356" y2="130" stroke="{intake_color}" stroke-width="4" marker-end="url(#arrow-warm)" />',
        # Stage 2: TEC Cold Plate
        f'  <rect x="364" y="70" width="224" height="120" rx="8" fill="#13294B" stroke="{coil_color}" stroke-width="2" />',
        '  <text x="476" y="94" text-anchor="middle" fill="#F8FAFC" font-family="Inter, system-ui, sans-serif" font-size="13" font-weight="700">TEC Cold Plate</text>',
        f'  <text x="476" y="116" text-anchor="middle" fill="#38BDF8" font-family="Inter, system-ui, sans-serif" font-size="12" font-weight="700">Tevp {tevp:.1f}°C  |  Tcold {tcold:.1f}°C</text>',
        f'  <text x="476" y="136" text-anchor="middle" fill="#CBD5E1" font-family="Inter, system-ui, sans-serif" font-size="11.5">Dew Point: {t_dp:.1f}°C</text>',
        f'  <text x="476" y="156" text-anchor="middle" fill="{coil_color}" font-family="Inter, system-ui, sans-serif" font-size="12.5" font-weight="700">Yield: {yield_l:.3f} L/hr</text>',
        f'  <text x="476" y="175" text-anchor="middle" fill="#94A3B8" font-family="Inter, system-ui, sans-serif" font-size="11">Latent Heat: {q_latent_kw:.3f} kW</text>',
        # Chilled Exhaust Air
        f'  <line x1="588" y1="114" x2="674" y2="114" stroke="{exhaust_color}" stroke-width="4" marker-end="url(#arrow-cool)" />',
        f'  <text x="631" y="98" text-anchor="middle" fill="{exhaust_color}" font-family="Inter, system-ui, sans-serif" font-size="11.5" font-weight="600">Exhaust Air</text>',
        f'  <text x="631" y="134" text-anchor="middle" fill="#94A3B8" font-family="Inter, system-ui, sans-serif" font-size="10.5">{eff_cfm:.0f} CFM Dry</text>',
        # Heat Rejection Dashed Link
        f'  <line x1="588" y1="162" x2="676" y2="162" stroke="{heatsink_color}" stroke-width="2.5" stroke-dasharray="5,4" />',
        '  <text x="631" y="178" text-anchor="middle" fill="#94A3B8" font-family="Inter, system-ui, sans-serif" font-size="10">Heat Reject</text>',
        # Stage 3: Hot-Side Heatsink
        f'  <rect x="682" y="70" width="224" height="120" rx="8" fill="#13294B" stroke="{heatsink_color}" stroke-width="2" />',
        '  <text x="794" y="94" text-anchor="middle" fill="#F8FAFC" font-family="Inter, system-ui, sans-serif" font-size="13" font-weight="700">Hot-Side Heatsink</text>',
        f'  <text x="794" y="118" text-anchor="middle" fill="{heatsink_color}" font-family="Inter, system-ui, sans-serif" font-size="13" font-weight="700">Th_TEC: {th_tec:.1f}°C</text>',
        f'  <text x="794" y="139" text-anchor="middle" fill="#CBD5E1" font-family="Inter, system-ui, sans-serif" font-size="11.5">Thot: {thot:.1f}°C  ·  Limit: 75.0°C</text>',
        f'  <text x="794" y="162" text-anchor="middle" fill="#94A3B8" font-family="Inter, system-ui, sans-serif" font-size="11">Fault Mode: {fault_label}</text>',
        # Condensate vertical pipe
        '  <line x1="476" y1="190" x2="476" y2="240" stroke="#38BDF8" stroke-width="3.5" marker-end="url(#arrow-water)" />',
        '  <text x="488" y="220" fill="#7DD3FC" font-family="Inter, system-ui, sans-serif" font-size="10.5" font-weight="600">Condensate</text>',
        # Stage 4: Sediment/Carbon + UV-C
        f'  <rect x="348" y="248" width="256" height="114" rx="8" fill="#13294B" stroke="{uv_color}" stroke-width="2" />',
        '  <text x="476" y="274" text-anchor="middle" fill="#F8FAFC" font-family="Inter, system-ui, sans-serif" font-size="13" font-weight="700">Sediment / Carbon + UV-C</text>',
        f'  <text x="476" y="297" text-anchor="middle" fill="#CBD5E1" font-family="Inter, system-ui, sans-serif" font-size="12">TDS: {tds_ppm:.1f} ppm (45–85 potable)</text>',
        f'  <text x="476" y="319" text-anchor="middle" fill="{uv_color}" font-family="Inter, system-ui, sans-serif" font-size="12" font-weight="700">{uv_label}: {uv_mw:.1f} mW/cm²</text>',
        '  <text x="476" y="341" text-anchor="middle" fill="#94A3B8" font-family="Inter, system-ui, sans-serif" font-size="11">Post-Mineralization &amp; Sterilization</text>',
        # Line to Tank
        '  <line x1="604" y1="305" x2="674" y2="305" stroke="#38BDF8" stroke-width="3.5" marker-end="url(#arrow-water)" />',
        # Stage 5: Storage Tank
        '  <rect x="682" y="232" width="268" height="148" rx="8" fill="#13294B" stroke="#38BDF8" stroke-width="2" />',
        '  <text x="782" y="258" text-anchor="middle" fill="#F8FAFC" font-family="Inter, system-ui, sans-serif" font-size="13" font-weight="700">Storage Tank</text>',
        f'  <text x="782" y="286" text-anchor="middle" fill="#38BDF8" font-family="Inter, system-ui, sans-serif" font-size="16" font-weight="700">{tank_l:.2f} / {tank_cap:.1f} L</text>',
        f'  <text x="782" y="310" text-anchor="middle" fill="#CBD5E1" font-family="Inter, system-ui, sans-serif" font-size="12">Fill Level: {fill_ratio * 100.0:.1f}%</text>',
        '  <text x="782" y="334" text-anchor="middle" fill="#94A3B8" font-family="Inter, system-ui, sans-serif" font-size="11">Mass-Balanced Potable Reserve</text>',
        # Tank Gauge Frame + Dynamic Bar
        '  <rect x="892" y="248" width="36" height="110" rx="5" fill="#0B1B32" stroke="#475569" stroke-width="1.5" />',
        f'  <rect id="tank-fill-bar" x="894" y="{fill_y:.2f}" width="32" height="{fill_h:.2f}" rx="3" fill="#0EA5E9" />',
        # Legend strip at bottom-left
        '  <rect x="26" y="248" width="266" height="114" rx="8" fill="#0F2442" stroke="#1E3A5F" stroke-width="1" />',
        '  <text x="42" y="272" fill="#94A3B8" font-family="Inter, system-ui, sans-serif" font-size="11" font-weight="700">FLOW LEGEND</text>',
        f'  <line x1="42" y1="292" x2="72" y2="292" stroke="{intake_color}" stroke-width="3.5" />',
        '  <text x="82" y="296" fill="#E2E8F0" font-family="Inter, system-ui, sans-serif" font-size="11.5">Warm / Humid Intake Air</text>',
        f'  <line x1="42" y1="316" x2="72" y2="316" stroke="{exhaust_color}" stroke-width="3.5" />',
        '  <text x="82" y="320" fill="#E2E8F0" font-family="Inter, system-ui, sans-serif" font-size="11.5">Chilled / Dry Exhaust Air</text>',
        '  <line x1="42" y1="340" x2="72" y2="340" stroke="#38BDF8" stroke-width="3.5" />',
        '  <text x="82" y="344" fill="#E2E8F0" font-family="Inter, system-ui, sans-serif" font-size="11.5">Potable Condensate Stream</text>',
        "</svg>",
    ]
    return "\n".join(parts)


def render_yield_history_chart(history: Sequence[Any]) -> go.Figure:
    """Render time-series water yield and tank level chart across sandbox ticks."""
    fig = go.Figure()
    if not history:
        fig.update_layout(
            **_base_light_layout("Water Yield & Storage Trajectory (Step simulation to populate)", height=330)
        )
        return fig

    ticks = [_get_field(row, "tick", idx + 1) for idx, row in enumerate(history)]
    yields = [float(_get_field(row, "yield_l", 0.0)) for row in history]
    tanks = [float(_get_field(row, "tank_level_l", 0.0)) for row in history]

    fig.add_trace(
        go.Bar(
            x=ticks,
            y=yields,
            name="Water Yield (L/hr)",
            marker_color="#0F3557",
            opacity=0.85,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=ticks,
            y=tanks,
            mode="lines+markers",
            name="Tank Level (L)",
            yaxis="y2",
            line={"color": "#0EA5E9", "width": 2.4},
            marker={"size": 6, "color": "#0EA5E9"},
        )
    )
    layout = _base_light_layout(
        title="Water Yield & Storage Trajectory",
        height=340,
        margin={"l": 50, "r": 54, "t": 44, "b": 46},
    )
    layout.update(
        xaxis={"title": "Simulation Tick", "gridcolor": _GRID, "linecolor": "#CBD5E1"},
        yaxis={"title": "Yield (L/hr)", "gridcolor": _GRID, "rangemode": "tozero"},
        yaxis2={
            "title": "Tank Level (L)",
            "overlaying": "y",
            "side": "right",
            "range": [0, 21],
            "showgrid": False,
        },
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1.0},
    )
    fig.update_layout(**layout)
    return fig


def render_thermal_profile_chart(history: Sequence[Any]) -> go.Figure:
    """Render thermal trajectory (Tamb, Tdp, Tevp, Th_TEC) with 75 C runaway limit."""
    fig = go.Figure()
    if not history:
        fig.update_layout(
            **_base_light_layout("Thermal Profile (Step simulation to populate)", height=330)
        )
        return fig

    ticks = [_get_field(row, "tick", idx + 1) for idx, row in enumerate(history)]
    for key, name, color in (
        ("Ambient_Temp", "Ambient Temp (°C)", "#D97706"),
        ("Dew_Point_Temp", "Dew Point (°C)", "#2563EB"),
        ("Tevp", "Evaporator Tevp (°C)", "#0EA5E9"),
        ("Th_TEC", "Heatsink Th_TEC (°C)", "#DC2626"),
    ):
        fig.add_trace(
            go.Scatter(
                x=ticks,
                y=[float(_get_field(row, key, 0.0)) for row in history],
                mode="lines+markers",
                name=name,
                line={"color": color, "width": 2.2},
                marker={"size": 5},
            )
        )

    fig.add_hline(
        y=75.0,
        line_dash="dash",
        line_color="#DC2626",
        annotation_text="75°C Runaway Limit",
        annotation_font_color="#B91C1C",
    )
    layout = _base_light_layout(
        title="Thermal Profile & Safety Envelope",
        height=340,
        margin={"l": 50, "r": 24, "t": 44, "b": 46},
    )
    layout.update(
        xaxis={"title": "Simulation Tick", "gridcolor": _GRID, "linecolor": "#CBD5E1"},
        yaxis={"title": "Temperature (°C)", "gridcolor": _GRID},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1.0},
    )
    fig.update_layout(**layout)
    return fig


def render_shap_bar_chart(shap_top_features: Mapping[str, float]) -> go.Figure:
    """Render horizontal bar chart of top-5 SHAP feature attributions."""
    fig = go.Figure()
    if not shap_top_features:
        fig.update_layout(
            **_base_light_layout("Live SHAP Attribution (No features yet)", height=300)
        )
        return fig

    sorted_items = sorted(shap_top_features.items(), key=lambda item: abs(item[1]))
    features = [item[0] for item in sorted_items]
    values = [float(item[1]) for item in sorted_items]
    colors = ["#059669" if val >= 0 else "#DC2626" for val in values]

    fig.add_trace(
        go.Bar(
            x=values,
            y=features,
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.3f}" for v in values],
            textposition="outside",
        )
    )
    layout = _base_light_layout(
        title="Top-5 SHAP Prediction Drivers",
        height=310,
        margin={"l": 130, "r": 40, "t": 44, "b": 40},
    )
    layout.update(
        xaxis={"title": "SHAP Value (L)", "gridcolor": _GRID, "zeroline": True, "zerolinecolor": "#94A3B8"},
        yaxis={"gridcolor": "rgba(0,0,0,0)"},
    )
    fig.update_layout(**layout)
    return fig


def render_energy_mix_donut(net_grid_kwh: float, solar_offset_kwh: float) -> go.Figure:
    """Render donut chart splitting gross TEC energy into Solar PV offset vs Net Grid draw."""
    grid_val = max(0.0, float(net_grid_kwh))
    solar_val = max(0.0, float(solar_offset_kwh))
    total = grid_val + solar_val

    fig = go.Figure(
        data=[
            go.Pie(
                labels=["Net Grid Draw", "Solar PV Offset"],
                values=[grid_val, solar_val] if total > 0 else [1.0, 0.0],
                hole=0.64,
                marker={"colors": ["#0F3557", "#059669"]},
                textinfo="percent",
                textfont={"size": 12, "color": "#FFFFFF"},
                hovertemplate="%{label}<br>%{value:.3f} kWh (%{percent})<extra></extra>",
            )
        ]
    )
    layout = _base_light_layout(
        title="Energy Source Split (kWh)",
        height=260,
        margin={"l": 16, "r": 16, "t": 40, "b": 16},
    )
    layout.update(
        showlegend=True,
        legend={"orientation": "h", "yanchor": "top", "y": -0.05, "xanchor": "center", "x": 0.5},
        annotations=[
            {
                "text": f"<b>{total:.2f}</b><br>kWh",
                "x": 0.5,
                "y": 0.5,
                "font": {"size": 14, "color": _INK, "family": _FONT_FAMILY},
                "showarrow": False,
            }
        ],
    )
    fig.update_layout(**layout)
    return fig
