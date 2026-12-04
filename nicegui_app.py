"""React-like NiceGUI Digital Twin & Standalone Thermodynamic Sandbox UI."""

from __future__ import annotations

import os
from typing import Any

from fastapi import FastAPI
from nicegui import ui

from src.api import create_app as create_api_app
from src.nicegui_state import (
    FAULT_LABELS,
    SCENARIO_LABELS,
    DigitalTwinSession,
    get_seasonal_summary,
)
from src.sandbox import SandboxTickPayload
from src.visuals import (
    render_energy_mix_donut,
    render_pid_schematic,
    render_psychrometric_chart,
    render_shap_bar_chart,
    render_thermal_profile_chart,
    render_yield_history_chart,
)

_DASHBOARD_HEAD_HTML = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
:root {
  --bg-canvas: #F3F6FA;
  --bg-surface: #FFFFFF;
  --bg-subtle: #F8FAFC;
  --ink-primary: #0F213B;
  --ink-secondary: #475569;
  --ink-muted: #64748B;
  --accent-navy: #0F3557;
  --accent-cyan: #0284C7;
  --status-ok-bg: #DCFCE7;
  --status-ok-fg: #166534;
  --status-warn-bg: #FEF3C7;
  --status-warn-fg: #92400E;
  --status-info-bg: #E0F2FE;
  --status-info-fg: #075985;
  --status-crit-bg: #FEE2E2;
  --status-crit-fg: #991B1B;
  --ring-soft: rgba(15, 33, 59, 0.08);
}

body.body--dark {
  --bg-canvas: #0B1220;
  --bg-surface: #111C2E;
  --bg-subtle: #17253B;
  --ink-primary: #F1F5F9;
  --ink-secondary: #CBD5E1;
  --ink-muted: #94A3B8;
  --accent-navy: #38BDF8;
  --accent-cyan: #38BDF8;
  --status-ok-bg: rgba(16, 185, 129, 0.16);
  --status-ok-fg: #6EE7B7;
  --status-warn-bg: rgba(245, 158, 11, 0.16);
  --status-warn-fg: #FCD34D;
  --status-info-bg: rgba(14, 165, 233, 0.18);
  --status-info-fg: #7DD3FC;
  --status-crit-bg: rgba(239, 68, 68, 0.18);
  --status-crit-fg: #FCA5A5;
  --ring-soft: rgba(148, 163, 184, 0.14);
}

html, body {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
  background-color: var(--bg-canvas) !important;
  color: var(--ink-primary);
}

.tabular-nums {
  font-variant-numeric: tabular-nums;
}

.awg-surface {
  background-color: var(--bg-surface);
  border-radius: 12px;
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04), 0 0 0 1px var(--ring-soft);
  transition: box-shadow 160ms ease, transform 160ms ease;
}

.awg-kpi-card {
  background-color: var(--bg-surface);
  border-radius: 12px;
  padding: 14px 16px;
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04), 0 0 0 1px var(--ring-soft);
  transition: transform 150ms ease, box-shadow 150ms ease;
}

.awg-kpi-card:hover {
  transform: translateY(-1px);
  box-shadow: 0 4px 12px rgba(15, 23, 42, 0.06), 0 0 0 1px var(--ring-soft);
}

.awg-subtle-tile {
  background-color: var(--bg-subtle);
  border-radius: 10px;
  padding: 10px 10px;
}

.awg-chip {
  background-color: var(--bg-subtle);
  color: var(--ink-primary);
  border-radius: 8px;
  padding: 5px 10px;
  font-size: 12px;
  font-weight: 600;
  white-space: nowrap;
}

.awg-status-ok { background: var(--status-ok-bg); color: var(--status-ok-fg); }
.awg-status-warn { background: var(--status-warn-bg); color: var(--status-warn-fg); }
.awg-status-info { background: var(--status-info-bg); color: var(--status-info-fg); }
.awg-status-crit { background: var(--status-crit-bg); color: var(--status-crit-fg); }

.awg-kv-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  padding: 7px 0;
  font-size: 13px;
}

.awg-kv-label { color: var(--ink-secondary); font-weight: 500; white-space: nowrap; }
.awg-kv-value { color: var(--ink-primary); font-weight: 700; font-variant-numeric: tabular-nums; white-space: nowrap; }

.live-dot {
  width: 8px;
  height: 8px;
  border-radius: 9999px;
  background-color: #10B981;
  display: inline-block;
  animation: awg-pulse 1.5s infinite;
}

@keyframes awg-pulse {
  0%, 100% { opacity: 1; transform: scale(1); }
  50% { opacity: 0.4; transform: scale(0.85); }
}

@media (prefers-reduced-motion: reduce) {
  .live-dot { animation: none; }
  .awg-kpi-card, .awg-surface { transition: none; }
}

.pid-svg-wrap svg {
  width: 100%;
  height: auto;
  display: block;
  border-radius: 10px;
}

.q-drawer {
  background-color: var(--bg-surface) !important;
}
</style>
"""


def _build_pipeline_html(state: SandboxTickPayload) -> str:
    """Render the 5-stage horizontal AWG process strip."""
    filter_bg = "#DC2626" if state.filter_health_pct < 40.0 or state.fault_mode == "filter_clogging" else "#0F3557"
    coil_bg = "#0284C7" if state.defrost_active else ("#059669" if state.condensation_active else "#64748B")
    heat_bg = "#DC2626" if state.Th_TEC > 75.0 else ("#D97706" if state.Th_TEC > 65.0 else "#0F3557")
    uv_bg = "#059669" if state.uv_sterilization_ok else "#DC2626"
    fill_pct = min(100.0, max(0.0, (state.tank_level_l / max(1e-6, state.tank_capacity_l)) * 100.0))

    stages = [
        ("IN", "#0F3557", "Ambient Intake", f"{state.Ambient_Temp:.1f}°C · {state.Relative_Humidity:.0f}%", f"Dew Point {state.Dew_Point_Temp:.1f}°C"),
        ("F1", filter_bg, "PM2.5 Intake Filter", f"{state.filter_health_pct:.1f}% Health", f"{state.effective_cfm:.0f} CFM · {state.PM2_5:.0f} µg/m³"),
        ("EC", coil_bg, "TEC Evaporator", f"{state.yield_l:.2f} L/hr", f"Tevp {state.Tevp:.1f}°C · Δω {state.delta_omega_g_kg:.1f} g/kg"),
        ("HS", heat_bg, "Hot-Side Heatsink", f"{state.Th_TEC:.1f}°C", f"Thot {state.Thot:.1f}°C · Limit 75°C"),
        ("TK", uv_bg, "UV-C & Storage Tank", f"{state.tank_level_l:.2f} / {state.tank_capacity_l:.0f} L", f"{fill_pct:.1f}% Full · {state.tds_ppm:.0f} ppm"),
    ]
    cards = "".join(
        f'<div class="awg-subtle-tile text-center">'
        f'<div style="width:28px;height:28px;border-radius:999px;background:{bg};color:#fff;'
        f'display:inline-flex;align-items:center;justify-content:center;font-size:11px;font-weight:700;margin-bottom:6px;">{code}</div>'
        f'<div style="font-size:11.5px;font-weight:600;color:var(--ink-secondary);">{name}</div>'
        f'<div class="tabular-nums" style="font-size:14px;font-weight:700;color:var(--ink-primary);margin-top:2px;">{val}</div>'
        f'<div class="tabular-nums" style="font-size:11px;color:var(--ink-muted);margin-top:1px;">{sub}</div>'
        f"</div>"
        for code, bg, name, val, sub in stages
    )
    return (
        '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(165px,1fr));gap:10px;">'
        f"{cards}</div>"
    )


def _build_kv_html(rows: list[tuple[str, str]]) -> str:
    """Render clean borderless key-value rows."""
    return "".join(
        f'<div class="awg-kv-row">'
        f'<span class="awg-kv-label">{label}</span>'
        f'<span class="awg-kv-value">{value}</span>'
        f"</div>"
        for label, value in rows
    )


def _apply_plotly_theme(fig: Any, dark: bool, *, extra_top: int = 0, left_margin: int | None = None, right_margin: int | None = None) -> Any:
    """Adapt Plotly figure surfaces and text for Light/Dark mode and clean margins."""
    paper_bg = "#111C2E" if dark else "#FFFFFF"
    plot_bg = "#17253B" if dark else "#F8FAFC"
    ink = "#F1F5F9" if dark else "#0F213B"
    grid = "rgba(148, 163, 184, 0.16)" if dark else "#E2E8F0"

    margin = dict(fig.layout.margin.to_plotly_json()) if fig.layout.margin else {}
    if extra_top:
        margin["t"] = max(margin.get("t", 44), extra_top)
    if left_margin is not None:
        margin["l"] = max(margin.get("l", 48), left_margin)
    if right_margin is not None:
        margin["r"] = max(margin.get("r", 24), right_margin)

    fig.update_layout(
        paper_bgcolor=paper_bg,
        plot_bgcolor=plot_bg,
        font={"color": ink},
        title={"font": {"color": ink}},
        margin=margin if margin else None,
    )
    fig.update_xaxes(gridcolor=grid, zerolinecolor=grid, tickfont={"color": ink}, title_font={"color": ink})
    fig.update_yaxes(gridcolor=grid, zerolinecolor=grid, tickfont={"color": ink}, title_font={"color": ink})
    return fig


def _build_gauges_echart_options(tank_pct: float, filter_pct: float, dark: bool) -> dict[str, Any]:
    """Build Apache ECharts dual radial gauge config for Tank Reserve and Filter Lifespan."""
    text_color = "#E2E8F0" if dark else "#0F213B"
    muted_color = "#94A3B8" if dark else "#64748B"
    track_color = "#1E293B" if dark else "#E2E8F0"
    filter_color = "#059669" if filter_pct >= 40.0 else "#DC2626"

    return {
        "backgroundColor": "transparent",
        "series": [
            {
                "type": "gauge",
                "center": ["25%", "55%"],
                "radius": "68%",
                "startAngle": 210,
                "endAngle": -30,
                "min": 0,
                "max": 100,
                "progress": {"show": True, "width": 9, "roundCap": True, "itemStyle": {"color": "#0EA5E9"}},
                "axisLine": {"roundCap": True, "lineStyle": {"width": 9, "color": [[1, track_color]]}},
                "pointer": {"show": False},
                "axisTick": {"show": False},
                "splitLine": {"show": False},
                "axisLabel": {"show": False},
                "title": {"show": True, "offsetCenter": [0, "62%"], "fontSize": 11, "color": muted_color},
                "detail": {
                    "valueAnimation": True,
                    "offsetCenter": [0, "8%"],
                    "fontSize": 16,
                    "fontWeight": 700,
                    "color": text_color,
                    "formatter": "{value}%",
                },
                "data": [{"value": round(tank_pct, 1), "name": "Tank Reserve"}],
            },
            {
                "type": "gauge",
                "center": ["75%", "55%"],
                "radius": "68%",
                "startAngle": 210,
                "endAngle": -30,
                "min": 0,
                "max": 100,
                "progress": {"show": True, "width": 9, "roundCap": True, "itemStyle": {"color": filter_color}},
                "axisLine": {"roundCap": True, "lineStyle": {"width": 9, "color": [[1, track_color]]}},
                "pointer": {"show": False},
                "axisTick": {"show": False},
                "splitLine": {"show": False},
                "axisLabel": {"show": False},
                "title": {"show": True, "offsetCenter": [0, "62%"], "fontSize": 11, "color": muted_color},
                "detail": {
                    "valueAnimation": True,
                    "offsetCenter": [0, "8%"],
                    "fontSize": 16,
                    "fontWeight": 700,
                    "color": text_color,
                    "formatter": "{value}%",
                },
                "data": [{"value": round(filter_pct, 1), "name": "Filter Health"}],
            },
        ],
    }


def _make_kpi_card(title: str) -> tuple[ui.label, ui.label]:
    """Create a React-like flat KPI card returning (value_label, delta_label)."""
    with ui.column().classes("awg-kpi-card gap-1 w-full"):
        ui.label(title).classes("text-xs font-semibold").style("color: var(--ink-secondary);")
        val_lbl = ui.label("--").classes("text-2xl font-bold tracking-tight tabular-nums").style(
            "color: var(--ink-primary);"
        )
        delta_lbl = ui.label("--").classes("text-xs font-semibold tabular-nums").style(
            "color: var(--ink-muted);"
        )
    return val_lbl, delta_lbl


@ui.page("/")
def digital_twin_page() -> None:
    """Render the interactive React-like NiceGUI AWG Digital Twin & Sandbox."""
    ui.add_head_html(_DASHBOARD_HEAD_HTML)
    dark_mode = ui.dark_mode(value=False)

    session = DigitalTwinSession()
    seasonal_rows, seasonal_summary = get_seasonal_summary()

    # Guard flag to avoid recursive slider/select callbacks when syncing baselines
    syncing_controls = {"active": False}

    # --- Top Command Header ---
    with ui.header(elevated=False).classes("px-4 py-2.5 items-center justify-between gap-3").style(
        "background-color: var(--bg-surface); color: var(--ink-primary); "
        "box-shadow: 0 1px 0 var(--ring-soft);"
    ):
        with ui.row().classes("items-center gap-3 no-wrap"):
            menu_btn = ui.button(icon="menu").props("flat round dense").style("color: var(--ink-primary);")
            ui.html(
                '<div style="width:36px;height:36px;border-radius:9px;background:#0F3557;color:#fff;'
                'display:flex;align-items:center;justify-content:center;font-weight:700;font-size:13px;">AWG</div>',
                sanitize=False,
            )
            with ui.column().classes("gap-0"):
                ui.label("Hybrid SIL AWG Digital Twin").classes(
                    "text-base font-bold leading-tight tracking-tight"
                )
                ui.label("Psychrometrics · XGBoost + SHAP · Mass Balance · Kerala ToU").classes(
                    "text-xs hidden sm:block"
                ).style("color: var(--ink-muted);")

        with ui.row().classes("items-center gap-2 flex-wrap justify-end"):
            hdr_scenario_chip = ui.label("").classes("awg-chip")
            hdr_tariff_chip = ui.label("").classes("awg-chip tabular-nums")
            hdr_tick_chip = ui.label("").classes("awg-chip tabular-nums")
            hdr_status_chip = ui.label("").classes("awg-chip")
            theme_btn = ui.button(icon="dark_mode").props("flat round dense").tooltip("Toggle Dark / Light Mode")

    # --- Left Control Drawer ---
    with ui.left_drawer(value=True, bordered=False).classes("p-4").props("width=300 breakpoint=1024").style(
        "box-shadow: 1px 0 0 var(--ring-soft);"
    ) as left_drawer:
        menu_btn.on_click(left_drawer.toggle)

        ui.label("Live Simulation").classes("text-xs font-bold uppercase tracking-wider mb-2").style(
            "color: var(--ink-muted);"
        )
        with ui.row().classes("w-full gap-2 no-wrap mb-2"):
            play_btn = ui.button("Play", icon="play_arrow").props("unelevated no-caps").classes(
                "flex-1 font-semibold"
            ).style("background-color: #0F3557; color: #FFFFFF; border-radius: 8px;")
            step_btn = ui.button("Step", icon="skip_next").props("outline no-caps").classes(
                "flex-1 font-semibold"
            ).style("border-radius: 8px;")

        speed_toggle = ui.toggle(
            {0.5: "0.5 Hz", 1.0: "1 Hz", 2.0: "2 Hz"},
            value=1.0,
        ).props("dense no-caps spread unelevated toggle-color=primary").classes("w-full mb-4")

        ui.label("Scenario & Faults").classes("text-xs font-bold uppercase tracking-wider mb-2").style(
            "color: var(--ink-muted);"
        )
        scenario_select = ui.select(
            options=list(SCENARIO_LABELS.keys()),
            value=session.scenario_label,
            label="Scenario Preset",
        ).props("outlined dense").classes("w-full mb-2.5")

        fault_select = ui.select(
            options=list(FAULT_LABELS.keys()),
            value=session.fault_label,
            label="Fault Injection",
        ).props("outlined dense").classes("w-full mb-2.5")

        auto_switch = ui.switch("Twin Auto-Control", value=session.auto_control).classes("mb-3 font-medium")

        ui.label("Environmental & Coil Overrides").classes(
            "text-xs font-bold uppercase tracking-wider mb-2"
        ).style("color: var(--ink-muted);")

        def _make_slider(label: str, unit: str, min_v: float, max_v: float, step: float, init_v: float):
            with ui.column().classes("w-full gap-0 mb-2"):
                with ui.row().classes("w-full justify-between items-center"):
                    ui.label(label).classes("text-xs font-medium").style("color: var(--ink-secondary);")
                    readout = ui.label(f"{init_v:.1f} {unit}").classes("text-xs font-bold tabular-nums")
                slider = ui.slider(min=min_v, max=max_v, step=step, value=init_v).props("dense color=primary")
            return slider, readout

        s_tamb, r_tamb = _make_slider("Ambient Temp", "°C", 0.0, 50.0, 0.5, session.slider_tamb)
        s_rh, r_rh = _make_slider("Relative Humidity", "%", 5.0, 100.0, 1.0, session.slider_rh)
        s_tevp, r_tevp = _make_slider("Evaporator Temp", "°C", -5.0, 40.0, 0.2, session.slider_tevp)
        s_pm25, r_pm25 = _make_slider("Intake PM2.5", "µg/m³", 0.0, 300.0, 2.0, session.slider_pm25)
        s_cfm, r_cfm = _make_slider("Fan Airflow", "CFM", 20.0, 250.0, 5.0, session.slider_cfm)

        ui.label("Plant Maintenance").classes("text-xs font-bold uppercase tracking-wider mt-3 mb-2").style(
            "color: var(--ink-muted);"
        )
        with ui.grid(columns=2).classes("w-full gap-2"):
            btn_clean = ui.button("Clean Heatsink", icon="cleaning_services").props(
                "outline dense no-caps"
            ).classes("text-xs font-semibold").style("border-radius: 8px;")
            btn_filter = ui.button("Replace Filter", icon="air").props(
                "outline dense no-caps"
            ).classes("text-xs font-semibold").style("border-radius: 8px;")
            btn_drain = ui.button("Drain Tank", icon="water_drop").props(
                "outline dense no-caps"
            ).classes("text-xs font-semibold").style("border-radius: 8px;")
            btn_reset = ui.button("Reset Sandbox", icon="restart_alt").props(
                "outline dense no-caps color=negative"
            ).classes("text-xs font-semibold").style("border-radius: 8px;")

    # --- Main Content Canvas ---
    with ui.column().classes("w-full max-w-[1460px] mx-auto px-4 py-4 gap-4"):
        # Operational Alert Banners (hidden unless triggered)
        frost_banner = ui.row().classes(
            "w-full items-center justify-between gap-3 px-4 py-2.5 rounded-xl awg-status-info"
        )
        with frost_banner:
            with ui.row().classes("items-center gap-2"):
                ui.icon("ac_unit", size="sm")
                frost_banner_lbl = ui.label("").classes("text-sm font-semibold")
            ui.button("Enable Auto-Control", on_click=lambda: _toggle_auto(True)).props(
                "flat dense no-caps"
            ).classes("text-xs font-bold")

        dry_banner = ui.row().classes(
            "w-full items-center justify-between gap-3 px-4 py-2.5 rounded-xl awg-status-warn"
        )
        with dry_banner:
            with ui.row().classes("items-center gap-2"):
                ui.icon("warning_amber", size="sm")
                dry_banner_lbl = ui.label("").classes("text-sm font-semibold")
            ui.button("Auto-Optimize Coil", on_click=lambda: _toggle_auto(True)).props(
                "flat dense no-caps"
            ).classes("text-xs font-bold")

        diag_banner = ui.row().classes(
            "w-full items-center justify-between gap-3 px-4 py-2.5 rounded-xl awg-status-crit"
        )
        with diag_banner:
            with ui.row().classes("items-center gap-2"):
                ui.icon("error_outline", size="sm")
                diag_banner_lbl = ui.label("").classes("text-sm font-semibold")
            ui.button("Clean Heatsink", on_click=lambda: _do_clean()).props(
                "flat dense no-caps"
            ).classes("text-xs font-bold")

        # 8-KPI Ribbon (Responsive 4-col desktop, 2-col tablet, 1-col mobile)
        with ui.element("div").classes(
            "w-full grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3"
        ):
            kpi_yield_v, kpi_yield_d = _make_kpi_card("Live Water Yield (L/hr)")
            kpi_sec_v, kpi_sec_d = _make_kpi_card("Specific Energy (kWh/L)")
            kpi_subdp_v, kpi_subdp_d = _make_kpi_card("Sub-Dewpoint Margin (°C)")
            kpi_health_v, kpi_health_d = _make_kpi_card("System Health Index (%)")
            kpi_24h_v, kpi_24h_d = _make_kpi_card("Projected 24h Yield (L)")
            kpi_cost_v, kpi_cost_d = _make_kpi_card("Net Cost (₹/L)")
            kpi_wq_v, kpi_wq_d = _make_kpi_card("Water Quality (TDS + UV)")
            kpi_filt_v, kpi_filt_d = _make_kpi_card("Filter Lifespan (%)")

        # Segmented Navigation Tabs
        with ui.element("div").classes("awg-surface p-1.5 w-full"):
            with ui.tabs().props("dense inline-label align=left no-caps active-color=white active-bg-color=primary").classes(
                "w-full"
            ) as tabs:
                tab_visual = ui.tab("Digital Twin & P&ID", icon="hub")
                tab_trends = ui.tab("Telemetry & Thermal", icon="show_chart")
                tab_diag = ui.tab("Diagnostics & SHAP", icon="psychology")
                tab_econ = ui.tab("Economics & Seasonal", icon="bolt")

        with ui.tab_panels(tabs, value=tab_visual, animated=False).classes("w-full bg-transparent p-0"):
            # --- TAB 1: Visual Digital Twin ---
            with ui.tab_panel(tab_visual).classes("p-0 flex flex-col gap-4"):
                with ui.column().classes("awg-surface p-4 w-full gap-3"):
                    ui.label("Process Stage Overview").classes("text-sm font-bold")
                    pipeline_html = ui.html("", sanitize=False).classes("w-full")

                with ui.column().classes("awg-surface p-4 w-full gap-2"):
                    ui.label("Interactive P&ID Process Schematic").classes("text-sm font-bold")
                    pid_html = ui.html("", sanitize=False).classes("w-full pid-svg-wrap")

                with ui.element("div").classes("w-full grid grid-cols-1 lg:grid-cols-3 gap-4"):
                    with ui.column().classes("awg-surface p-4 lg:col-span-2 w-full"):
                        psy_plot = ui.plotly(
                            render_psychrometric_chart(
                                ambient_temp_c=session.current_state.Ambient_Temp,
                                rh_pct=session.current_state.Relative_Humidity,
                                tevp_c=session.current_state.Tevp,
                                pressure_kpa=session.current_state.Absolute_Pressure,
                                defrost_active=session.current_state.defrost_active,
                            )
                        ).classes("w-full")

                    with ui.column().classes("awg-surface p-4 w-full gap-2"):
                        ui.label("Moist-Air Enthalpy & Mass Balance").classes("text-sm font-bold")
                        thermo_kv_html = ui.html("", sanitize=False).classes("w-full")
                        gauges_chart = ui.echart(
                            _build_gauges_echart_options(0.0, 100.0, False)
                        ).classes("w-full h-44")

            # --- TAB 2: Telemetry & Thermal Trends ---
            with ui.tab_panel(tab_trends).classes("p-0 flex flex-col gap-4"):
                with ui.element("div").classes("w-full grid grid-cols-1 lg:grid-cols-2 gap-4"):
                    with ui.column().classes("awg-surface p-4 w-full"):
                        yield_plot = ui.plotly(render_yield_history_chart(session.history)).classes("w-full")
                    with ui.column().classes("awg-surface p-4 w-full"):
                        thermal_plot = ui.plotly(render_thermal_profile_chart(session.history)).classes("w-full")

                with ui.column().classes("awg-surface p-4 w-full gap-3"):
                    with ui.row().classes("w-full items-center justify-between"):
                        ui.label("Recent Telemetry Log (Latest 12 Ticks)").classes("text-sm font-bold")
                        log_empty_btn = ui.button("Step Simulation", icon="skip_next").props(
                            "outline dense no-caps"
                        ).classes("text-xs font-semibold")
                    telemetry_table = ui.table(
                        columns=[
                            {"name": "tick", "label": "Tick", "field": "tick", "align": "right"},
                            {"name": "hour", "label": "Hour", "field": "hour", "align": "center"},
                            {"name": "tamb", "label": "Tamb (°C)", "field": "tamb", "align": "right"},
                            {"name": "rh", "label": "RH (%)", "field": "rh", "align": "right"},
                            {"name": "tevp", "label": "Tevp (°C)", "field": "tevp", "align": "right"},
                            {"name": "th_tec", "label": "Th_TEC (°C)", "field": "th_tec", "align": "right"},
                            {"name": "yield_l", "label": "Yield (L/hr)", "field": "yield_l", "align": "right"},
                            {"name": "tank", "label": "Tank (L)", "field": "tank", "align": "right"},
                            {"name": "fault", "label": "Fault", "field": "fault", "align": "left"},
                        ],
                        rows=[],
                        row_key="tick",
                    ).props("flat dense").classes("w-full tabular-nums")

            # --- TAB 3: Diagnostics, SHAP & Optimizer ---
            with ui.tab_panel(tab_diag).classes("p-0 flex flex-col gap-4"):
                with ui.element("div").classes("w-full grid grid-cols-1 lg:grid-cols-2 gap-4"):
                    with ui.column().classes("awg-surface p-4 w-full gap-3"):
                        ui.label("Dual-Layer Diagnostics & RUL").classes("text-sm font-bold")
                        diag_kv_html = ui.html("", sanitize=False).classes("w-full")
                        shap_plot = ui.plotly(
                            render_shap_bar_chart(session.last_prediction.shap_top_features)
                        ).classes("w-full")

                    with ui.column().classes("awg-surface p-4 w-full gap-3"):
                        ui.label("Prescriptive Setpoint Optimizer").classes("text-sm font-bold")
                        opt_active_box = ui.column().classes("w-full gap-3")
                        with opt_active_box:
                            opt_kv_html = ui.html("", sanitize=False).classes("w-full")
                            opt_savings_lbl = ui.label("").classes("text-xs font-semibold tabular-nums")
                            opt_savings_bar = ui.linear_progress(value=0.0, show_value=False).props(
                                "rounded size=10px color=positive"
                            )
                        opt_idle_box = ui.column().classes(
                            "awg-subtle-tile w-full gap-2 items-start p-4"
                        )
                        with opt_idle_box:
                            ui.label(
                                "Enable Twin Auto-Control to compute optimal (Tevp*, Tcold*) setpoints "
                                "that minimize specific energy consumption (kWh/L)."
                            ).classes("text-sm").style("color: var(--ink-secondary);")
                            ui.button("Enable Twin Auto-Control", icon="auto_fix_high").props(
                                "unelevated dense no-caps"
                            ).style("background:#0F3557;color:#fff;border-radius:8px;").on_click(
                                lambda: _toggle_auto(True)
                            )

            # --- TAB 4: Economics & Kerala Seasonal ---
            with ui.tab_panel(tab_econ).classes("p-0 flex flex-col gap-4"):
                with ui.element("div").classes("w-full grid grid-cols-1 lg:grid-cols-3 gap-4"):
                    with ui.column().classes("awg-surface p-4 w-full gap-3"):
                        ui.label("ToU Tariff & Solar PV Offset").classes("text-sm font-bold")
                        econ_kv_html = ui.html("", sanitize=False).classes("w-full")
                        energy_plot = ui.plotly(
                            render_energy_mix_donut(
                                net_grid_kwh=session.current_state.net_grid_energy_kwh,
                                solar_offset_kwh=session.current_state.solar_pv_offset_kwh,
                            )
                        ).classes("w-full")

                    with ui.column().classes("awg-surface p-4 lg:col-span-2 w-full gap-3"):
                        ui.label("12-Month Kollam Kerala Seasonal Simulation").classes("text-sm font-bold")
                        with ui.row().classes("gap-2 flex-wrap"):
                            ui.label(
                                f"Peak Summer ({seasonal_summary['peak_summer_month']}): "
                                f"{seasonal_summary['peak_summer_yield_l_per_day']:.2f} L/day"
                            ).classes("awg-chip tabular-nums")
                            ui.label(
                                f"SW Monsoon Advantage: "
                                f"+{seasonal_summary['sw_monsoon_efficiency_advantage_pct']:.2f}%"
                            ).classes("awg-chip tabular-nums")
                            ui.label(
                                f"Annual Total: {seasonal_summary['annual_total_yield_l']:.1f} L/yr"
                            ).classes("awg-chip tabular-nums")

                        seasonal_cols = [
                            {
                                "name": col,
                                "label": col.replace("_", " ").title(),
                                "field": col,
                                "align": "left" if col in ("month", "season") else "right",
                            }
                            for col in (seasonal_rows[0].keys() if seasonal_rows else [])
                        ]
                        formatted_seasonal = [
                            {
                                k: (round(v, 3) if isinstance(v, float) else v)
                                for k, v in row.items()
                            }
                            for row in seasonal_rows
                        ]
                        with ui.element("div").classes("w-full overflow-x-auto"):
                            ui.table(
                                columns=seasonal_cols,
                                rows=formatted_seasonal,
                                row_key="month",
                            ).props("flat dense").classes("w-full tabular-nums")

    # --- Bottom Command Footer ---
    with ui.footer().classes("px-4 py-2 items-center justify-between text-xs tabular-nums").style(
        "background-color: #0F213B; color: #CBD5E1;"
    ):
        footer_left = ui.label("")
        footer_right = ui.label("")

    # --- Reactive Render Function ---
    def render_all() -> None:
        state = session.current_state
        diag = session.last_diagnostic
        pred = session.last_prediction
        setpoint = session.last_setpoint

        # Header chips
        hdr_scenario_chip.set_text(session.scenario_label)
        hdr_tariff_chip.set_text(
            f"{state.tariff_band.replace('_', ' ').title()} · ₹{state.tariff_rate_inr_per_kwh:.2f}/kWh"
        )
        hdr_tick_chip.set_text(f"Tick {state.tick} · {state.hour:02d}:00")

        severity, status_text = session.status_badge()
        hdr_status_chip.set_text(status_text)
        hdr_status_chip.classes(
            replace=f"awg-chip awg-status-{severity}"
        )

        # Alert banners
        frost_banner.set_visibility(state.defrost_active)
        if state.defrost_active:
            frost_banner_lbl.set_text(
                f"Frost-Protection / Defrost Guard Active: Tevp = {state.Tevp:.1f}°C <= 0.5°C. "
                "Condensation paused (yield forced to 0.00 L/hr)."
            )

        dry_active = (not state.defrost_active) and (not state.condensation_active)
        dry_banner.set_visibility(dry_active)
        if dry_active:
            dry_banner_lbl.set_text(
                f"Condensation Inactive: Tevp ({state.Tevp:.1f}°C) >= Dew Point ({state.Dew_Point_Temp:.1f}°C)."
            )

        diag_alert = bool(diag.is_anomaly or diag.maintenance_alert)
        diag_banner.set_visibility(diag_alert)
        if diag_alert:
            diag_banner_lbl.set_text(
                f"Diagnostics Alert: {diag.anomaly_reason} | Health: {diag.health_index:.1f}% | "
                f"RUL: {diag.rul_hours_estimate:.1f} h"
            )

        # KPI Cards
        sub_dp = state.Dew_Point_Temp - state.Tevp
        kpi_yield_v.set_text(f"{state.yield_l:.2f} L/hr")
        kpi_yield_d.set_text(f"Δω {state.delta_omega_g_kg:.2f} g/kg")
        kpi_yield_d.style(
            "color: #059669;" if state.yield_l > 0.0 else "color: var(--ink-muted);"
        )

        kpi_sec_v.set_text(
            f"{state.specific_energy_kwh_per_l:.2f}" if state.yield_l > 0.0 else "N/A"
        )
        kpi_sec_d.set_text(f"{state.gross_energy_kwh:.2f} kWh gross")

        kpi_subdp_v.set_text(f"{sub_dp:+.1f} °C")
        kpi_subdp_d.set_text(f"Tdp {state.Dew_Point_Temp:.1f}°C")
        kpi_subdp_d.style("color: #059669;" if sub_dp > 0.0 else "color: #DC2626;")

        kpi_health_v.set_text(f"{diag.health_index:.1f}%")
        kpi_health_d.set_text(f"RUL {diag.rul_hours_estimate:.0f} h")
        kpi_health_d.style("color: #059669;" if diag.health_index >= 75.0 else "color: #DC2626;")

        kpi_24h_v.set_text(f"{state.projected_24h_yield_l:.2f} L")
        kpi_24h_d.set_text(f"Tank {state.tank_level_l:.1f}/{state.tank_capacity_l:.0f} L")

        kpi_cost_v.set_text(
            f"₹{state.net_cost_per_litre_inr:.2f}/L"
            if state.net_cost_per_litre_inr is not None
            else "N/A"
        )
        kpi_cost_d.set_text(f"PV -{state.solar_pv_offset_kwh:.2f} kWh")

        kpi_wq_v.set_text(
            f"{state.tds_ppm:.0f} ppm · {'UV OK' if state.uv_sterilization_ok else 'UV ALERT'}"
        )
        kpi_wq_d.set_text(f"{state.uv_intensity_mw_cm2:.1f} mW/cm²")
        kpi_wq_d.style("color: #059669;" if state.uv_sterilization_ok else "color: #DC2626;")

        kpi_filt_v.set_text(f"{state.filter_health_pct:.1f}%")
        kpi_filt_d.set_text(f"{state.effective_cfm:.0f} CFM")
        kpi_filt_d.style("color: #059669;" if state.filter_health_pct >= 50.0 else "color: #DC2626;")

        # Tab 1: Pipeline, P&ID SVG, Psychrometrics, Enthalpy Ledger + ECharts Gauges
        is_dark = bool(dark_mode.value)
        pipeline_html.set_content(_build_pipeline_html(state))
        pid_html.set_content(render_pid_schematic(state))
        psy_plot.update_figure(
            _apply_plotly_theme(
                render_psychrometric_chart(
                    ambient_temp_c=state.Ambient_Temp,
                    rh_pct=state.Relative_Humidity,
                    tevp_c=state.Tevp,
                    pressure_kpa=state.Absolute_Pressure,
                    defrost_active=state.defrost_active,
                ),
                is_dark,
            )
        )
        tank_pct = min(100.0, max(0.0, (state.tank_level_l / max(1e-6, state.tank_capacity_l)) * 100.0))
        thermo_kv_html.set_content(
            _build_kv_html(
                [
                    ("Intake Enthalpy", f"{state.enthalpy_amb_kj_kg:.2f} kJ/kg"),
                    ("Coil Exit Enthalpy", f"{state.enthalpy_evp_kj_kg:.2f} kJ/kg"),
                    ("Humidity Drop (Δω)", f"{state.delta_omega_g_kg:.2f} g/kg"),
                    ("Latent Heat (Q_latent)", f"{state.q_latent_kw:.4f} kW"),
                    ("Effective Airflow", f"{state.effective_cfm:.0f} CFM · {state.airflow_kg_s:.3f} kg/s"),
                    ("Storage Tank", f"{state.tank_level_l:.2f} / {state.tank_capacity_l:.1f} L"),
                ]
            )
        )
        gauges_chart.options.clear()
        gauges_chart.options.update(
            _build_gauges_echart_options(tank_pct, state.filter_health_pct, is_dark)
        )
        gauges_chart.update()

        # Tab 2: Trends & Telemetry Table
        yield_plot.update_figure(
            _apply_plotly_theme(render_yield_history_chart(session.history), is_dark, extra_top=68)
        )
        thermal_plot.update_figure(
            _apply_plotly_theme(render_thermal_profile_chart(session.history), is_dark, extra_top=68)
        )
        telemetry_table.rows = [
            {
                "tick": r.tick,
                "hour": f"{r.hour:02d}:00",
                "tamb": round(r.Ambient_Temp, 1),
                "rh": round(r.Relative_Humidity, 1),
                "tevp": round(r.Tevp, 1),
                "th_tec": round(r.Th_TEC, 1),
                "yield_l": round(r.yield_l, 3),
                "tank": round(r.tank_level_l, 2),
                "fault": r.fault_mode,
            }
            for r in reversed(session.history[-12:])
        ]
        telemetry_table.update()
        log_empty_btn.set_visibility(len(session.history) == 0)

        # Tab 3: Diagnostics, SHAP & Optimizer
        diag_kv_html.set_content(
            _build_kv_html(
                [
                    ("Residual Error", f"{diag.residual_error:+.4f} L"),
                    ("Z-Score", f"{diag.z_score:+.2f}"),
                    ("Anomaly Status", str(diag.anomaly_reason)),
                    ("Estimated RUL", f"{diag.rul_hours_estimate:.1f} hours"),
                    ("Health Index", f"{diag.health_index:.1f}%"),
                ]
            )
        )
        shap_plot.update_figure(
            _apply_plotly_theme(
                render_shap_bar_chart(pred.shap_top_features),
                is_dark,
                left_margin=135,
                right_margin=64,
            )
        )

        opt_active_box.set_visibility(setpoint is not None)
        opt_idle_box.set_visibility(setpoint is None)
        if setpoint is not None:
            opt_kv_html.set_content(
                _build_kv_html(
                    [
                        ("Recommended Tevp*", f"{setpoint.recommended_tevp:.2f} °C"),
                        ("Recommended Tcold*", f"{setpoint.recommended_tcold:.2f} °C"),
                        ("Baseline SEC", f"{setpoint.baseline_kwh_per_l:.3f} kWh/L"),
                        ("Optimized SEC", f"{setpoint.expected_kwh_per_l:.3f} kWh/L"),
                        ("Projected Savings", f"{setpoint.estimated_savings_pct:.2f}%"),
                    ]
                )
            )
            savings_clamped = min(100.0, max(0.0, float(setpoint.estimated_savings_pct)))
            opt_savings_lbl.set_text(f"SEC Reduction Achieved: {savings_clamped:.1f}%")
            opt_savings_bar.set_value(savings_clamped / 100.0)

        # Tab 4: Economics
        econ_kv_html.set_content(
            _build_kv_html(
                [
                    (
                        "Tariff Band",
                        f"{state.tariff_band.replace('_', ' ').title()} (₹{state.tariff_rate_inr_per_kwh:.2f}/kWh)",
                    ),
                    ("Gross TEC Energy", f"{state.gross_energy_kwh:.3f} kWh"),
                    ("Solar PV Offset", f"{state.solar_pv_offset_kwh:.3f} kWh"),
                    ("Net Grid Energy", f"{state.net_grid_energy_kwh:.3f} kWh"),
                    ("Net Grid Cost", f"₹{state.net_grid_cost_inr:.2f}"),
                ]
            )
        )
        energy_plot.update_figure(
            _apply_plotly_theme(
                render_energy_mix_donut(
                    net_grid_kwh=state.net_grid_energy_kwh,
                    solar_offset_kwh=state.solar_pv_offset_kwh,
                ),
                is_dark,
            )
        )

        # Footer
        stream_state = f"LIVE ({session.tick_hz:.1f} Hz)" if session.is_playing else "PAUSED"
        footer_left.set_text(
            f"Mode: Software-in-the-Loop (SIL) Virtual AWG Plant · Fault: {session.fault_label}"
        )
        footer_right.set_text(
            f"Stream: {stream_state} · History: {len(session.history)} ticks · "
            f"Auto-Control: {'ON' if session.auto_control else 'OFF'}"
        )

    def _sync_slider_widgets() -> None:
        syncing_controls["active"] = True
        try:
            s_tamb.set_value(session.slider_tamb)
            r_tamb.set_text(f"{session.slider_tamb:.1f} °C")
            s_rh.set_value(session.slider_rh)
            r_rh.set_text(f"{session.slider_rh:.0f} %")
            s_tevp.set_value(session.slider_tevp)
            r_tevp.set_text(f"{session.slider_tevp:.1f} °C")
            s_pm25.set_value(session.slider_pm25)
            r_pm25.set_text(f"{session.slider_pm25:.0f} µg/m³")
            s_cfm.set_value(session.slider_cfm)
            r_cfm.set_text(f"{session.slider_cfm:.0f} CFM")
        finally:
            syncing_controls["active"] = False

    # --- Live Simulation Timer ---
    sim_timer = ui.timer(
        interval=1.0 / session.tick_hz,
        callback=lambda: (session.step_once(dt_hours=1.0), render_all()),
        active=False,
    )

    def _set_playing(playing: bool) -> None:
        session.is_playing = playing
        sim_timer.active = playing
        play_btn.set_text("Pause" if playing else "Play")
        play_btn.props(f"icon={'pause' if playing else 'play_arrow'}")
        render_all()

    def _on_speed_change(e: Any) -> None:
        session.tick_hz = float(e.value)
        sim_timer.interval = 1.0 / session.tick_hz
        render_all()

    def _on_scenario_change(e: Any) -> None:
        if syncing_controls["active"]:
            return
        session.change_scenario(str(e.value))
        _sync_slider_widgets()
        render_all()

    def _on_fault_change(e: Any) -> None:
        if syncing_controls["active"]:
            return
        session.update_overrides(fault_label=str(e.value))
        render_all()

    def _toggle_auto(enabled: bool) -> None:
        auto_switch.set_value(enabled)
        session.set_auto_control(enabled)
        render_all()

    def _on_slider_change() -> None:
        if syncing_controls["active"]:
            return
        r_tamb.set_text(f"{float(s_tamb.value):.1f} °C")
        r_rh.set_text(f"{float(s_rh.value):.0f} %")
        r_tevp.set_text(f"{float(s_tevp.value):.1f} °C")
        r_pm25.set_text(f"{float(s_pm25.value):.0f} µg/m³")
        r_cfm.set_text(f"{float(s_cfm.value):.0f} CFM")
        session.update_overrides(
            tamb=float(s_tamb.value),
            rh=float(s_rh.value),
            tevp=float(s_tevp.value),
            pm25=float(s_pm25.value),
            cfm=float(s_cfm.value),
        )
        render_all()

    def _do_step() -> None:
        session.step_once(dt_hours=1.0)
        render_all()

    def _do_clean() -> None:
        session.clean_heatsink()
        render_all()
        ui.notify("Heatsink cleaned and diagnostics reset.", type="positive")

    def _do_replace_filter() -> None:
        session.replace_filter()
        render_all()
        ui.notify("Intake PM2.5 filter replaced (100% health).", type="positive")

    def _do_drain() -> None:
        session.drain_tank()
        render_all()
        ui.notify("Storage tank drained to 0.0 L.", type="info")

    def _do_reset() -> None:
        _set_playing(False)
        session.reset()
        _sync_slider_widgets()
        render_all()
        ui.notify("Sandbox reset to baseline.", type="warning")

    def _toggle_theme() -> None:
        dark_mode.toggle()
        theme_btn.props(f"icon={'light_mode' if dark_mode.value else 'dark_mode'}")
        render_all()

    # Wire event listeners
    play_btn.on_click(lambda: _set_playing(not session.is_playing))
    step_btn.on_click(_do_step)
    log_empty_btn.on_click(_do_step)
    speed_toggle.on_value_change(_on_speed_change)
    scenario_select.on_value_change(_on_scenario_change)
    fault_select.on_value_change(_on_fault_change)
    auto_switch.on_value_change(lambda e: (session.set_auto_control(bool(e.value)), render_all()))

    for slider in (s_tamb, s_rh, s_tevp, s_pm25, s_cfm):
        slider.on("update:model-value", lambda _: _on_slider_change(), throttle=0.08)

    btn_clean.on_click(_do_clean)
    btn_filter.on_click(_do_replace_filter)
    btn_drain.on_click(_do_drain)
    btn_reset.on_click(_do_reset)
    theme_btn.on_click(_toggle_theme)

    # Initial paint
    _sync_slider_widgets()
    render_all()


def create_integrated_app() -> FastAPI:
    """Create a unified FastAPI + NiceGUI ASGI app exposing REST, WebSocket, and UI on one port."""
    api = create_api_app()
    ui.run_with(
        api,
        mount_path="/",
        title="Hybrid SIL AWG Digital Twin & Sandbox",
        favicon="💧",
        storage_secret=os.environ.get("AWG_STORAGE_SECRET", "awg-digital-twin-local"),
    )
    return api


if __name__ in {"__main__", "__mp_main__"}:
    import uvicorn

    port = int(os.environ.get("PORT", "8080"))
    uvicorn.run(
        create_integrated_app(),
        host="127.0.0.1",
        port=port,
        log_level="info",
    )
