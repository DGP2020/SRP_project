"""Architectural cutaway SVG/CSS AWG condenser, transfer manifold, and borosilicate cistern visualizer."""

import json
from typing import Optional
import streamlit.components.v1 as components


def render_water_production_visualizer(
    predicted_litres: Optional[float],
    production_rate_l_h: Optional[float],
    operating_condition: str,
    production_status: str,
    model_connected: bool,
    condensation_possible: bool,
    extractable_moisture_g_kg: Optional[float] = None,
    tevp_c: float = 6.0,
    dew_point_c: Optional[float] = None,
) -> None:
    """
    Render an architectural cutaway AWG condensation & cistern instrument console
    with interactive Play/Pause, time-scrubber, speed control, and snapshot logging.
    """
    val = float(predicted_litres) if predicted_litres is not None else 0.0
    rate_val = (
        float(production_rate_l_h)
        if production_rate_l_h is not None
        else (val if predicted_litres is not None else 0.0)
    )
    is_flowing = predicted_litres is not None and val > 0.0

    if val <= 2.0:
        tank_capacity_l = 2.0
    elif val <= 5.0:
        tank_capacity_l = 5.0
    else:
        tank_capacity_l = 20.0

    fill_pct = min(94.0, max(6.0, (val / tank_capacity_l) * 100.0)) if is_flowing else 0.0

    if is_flowing:
        norm_flow = min(1.0, val / tank_capacity_l)
        flow_speed_s = max(0.55, min(2.4, 2.2 - norm_flow * 1.4))
        drop_speed_s = max(0.7, min(2.2, 2.0 - norm_flow * 1.1))
    else:
        flow_speed_s = 0.0
        drop_speed_s = 0.0

    display_value = f"{val:.3f} L" if predicted_litres is not None else "Model Pending"
    rate_text = (
        f"{production_rate_l_h:.3f} L/h"
        if production_rate_l_h is not None
        else ("0.000 L/h" if predicted_litres == 0.0 else "Model Pending")
    )
    moisture_text = (
        f"{extractable_moisture_g_kg:.2f} g/kg"
        if extractable_moisture_g_kg is not None
        else "—"
    )
    dp_text = f"{dew_point_c:.1f} °C" if dew_point_c is not None else "—"

    status_color = (
        "#2ea068"
        if is_flowing
        else ("#d4942a" if not model_connected and predicted_litres is None else "#d94f52")
    )

    flow_css = (
        f"""
        .water-stream {{
            animation: pipeFlow {flow_speed_s:.2f}s linear infinite;
            opacity: 0.96;
        }}
        .air-chevron {{
            animation: airDrift 1.4s ease-in-out infinite;
        }}
        .droplet {{
            animation: dropFall {drop_speed_s:.2f}s ease-in infinite;
            opacity: 1;
        }}
        .droplet-2 {{ animation-delay: {(drop_speed_s * 0.33):.2f}s; }}
        .droplet-3 {{ animation-delay: {(drop_speed_s * 0.66):.2f}s; }}
        .coil-bead {{
            animation: beadPulse 1.8s ease-in-out infinite;
        }}
        .tank-wave {{
            animation: waveSlide 3.0s linear infinite;
        }}
        .fan-spin {{
            animation: spinFan 2.2s linear infinite;
            transform-box: view-box;
            transform-origin: 96px 140px;
        }}
        """
        if is_flowing
        else """
        .water-stream { opacity: 0.12; animation: none; }
        .air-chevron { opacity: 0.25; animation: none; }
        .droplet { opacity: 0; animation: none; }
        .coil-bead { opacity: 0.25; animation: none; }
        .tank-wave { animation: none; }
        .fan-spin { animation: none; }
        """
    )

    tank_top_y = 224.0 - (fill_pct / 100.0) * 144.0
    tank_fill_h = (fill_pct / 100.0) * 144.0

    sim_config_json = json.dumps(
        {
            "isFlowing": is_flowing,
            "rateLH": round(rate_val, 6),
            "baselineLitres": round(val, 6),
            "initialCapacityL": tank_capacity_l,
            "tevpC": round(float(tevp_c), 2),
            "dewPointText": dp_text,
            "operatingCondition": operating_condition,
            "productionStatus": production_status,
            "moistureText": moisture_text,
            "modelConnected": bool(model_connected),
        }
    )

    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8" />
<style>
  @import url('https://api.fontshare.com/v2/css?f[]=cabinet-grotesk@400,500,700,800&display=swap');

  * {{ box-sizing: border-box; }}
  html, body {{
    margin: 0; padding: 0;
    background: transparent;
    color: #0d1e29;
    font-family: 'Cabinet Grotesk', 'Helvetica Neue', Arial, sans-serif;
  }}

  .viz-shell {{
    background: #f7f9f8;
    border-radius: 2px;
    padding: 16px 18px 14px 18px;
  }}

  /* Playback & recording control rail */
  .sim-toolbar {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding: 10px 14px;
    margin-bottom: 12px;
    background: #e1e6e3;
    border-radius: 2px;
  }}

  .sim-controls-left, .sim-controls-right {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
  }}

  .sim-btn {{
    display: inline-flex;
    align-items: center;
    gap: 5px;
    border: none;
    background: #f7f9f8;
    color: #0d1e29;
    font-family: 'Cabinet Grotesk', sans-serif;
    font-size: 0.84rem;
    font-weight: 700;
    padding: 6px 13px;
    border-radius: 2px;
    cursor: pointer;
    transition: background-color 0.12s ease, color 0.12s ease;
  }}
  .sim-btn:hover:not(:disabled) {{
    background: #0d2233;
    color: #f7f9f8;
  }}
  .sim-btn:disabled {{
    opacity: 0.42;
    cursor: not-allowed;
  }}
  .sim-btn-primary {{
    background: #005288;
    color: #f7f9f8;
  }}
  .sim-btn-primary:hover:not(:disabled) {{
    background: #003e68;
  }}
  .sim-btn-paused {{
    background: #9a5404;
    color: #f7f9f8;
  }}
  .sim-btn-paused:hover:not(:disabled) {{
    background: #7c4303;
  }}
  .sim-btn-record {{
    background: #006d77;
    color: #f7f9f8;
  }}
  .sim-btn-record:hover:not(:disabled) {{
    background: #00545c;
  }}

  .sim-select {{
    font-family: 'Cabinet Grotesk', sans-serif;
    font-size: 0.84rem;
    font-weight: 700;
    padding: 6px 10px;
    border-radius: 2px;
    border: none;
    background: #f7f9f8;
    color: #0d1e29;
    cursor: pointer;
    font-variant-numeric: tabular-nums;
  }}

  .sim-clock-box {{
    display: inline-flex;
    align-items: center;
    gap: 10px;
    font-size: 0.88rem;
    font-weight: 800;
    color: #edf2f4;
    background: #0d2233;
    padding: 6px 12px;
    border-radius: 2px;
    font-variant-numeric: tabular-nums;
  }}

  .sim-state-tag {{
    font-size: 0.72rem;
    font-weight: 700;
    padding: 2px 6px;
    border-radius: 2px;
  }}
  .badge-running {{ background: #2ea068; color: #0d2233; }}
  .badge-paused {{ background: #d4942a; color: #0d2233; }}
  .badge-idle {{ background: #3b5263; color: #edf2f4; }}

  .scrubber-row {{
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 14px;
    padding: 0 2px;
  }}
  .scrubber-lbl {{
    font-size: 0.82rem;
    font-weight: 700;
    color: #445866;
    white-space: nowrap;
    font-variant-numeric: tabular-nums;
  }}
  .sim-scrubber {{
    flex: 1;
    accent-color: #005288;
    cursor: pointer;
    height: 6px;
  }}

  .viz-grid {{
    display: grid;
    grid-template-columns: 1.78fr 1fr;
    gap: 14px;
    align-items: stretch;
  }}

  @media (max-width: 900px) {{
    .viz-grid {{ grid-template-columns: 1fr; }}
  }}

  .scada-stage {{
    width: 100%;
    background: #ecefed;
    border-radius: 2px;
    padding: 12px 14px;
    position: relative;
    display: flex;
    align-items: center;
  }}

  .scada-stage.is-paused .water-stream,
  .scada-stage.is-paused .air-chevron,
  .scada-stage.is-paused .droplet,
  .scada-stage.is-paused .coil-bead,
  .scada-stage.is-paused .tank-wave,
  .scada-stage.is-paused .fan-spin {{
    animation-play-state: paused !important;
  }}

  svg.awg-diagram {{
    width: 100%;
    height: auto;
    display: block;
  }}

  @keyframes pipeFlow {{
    0% {{ stroke-dashoffset: 48; }}
    100% {{ stroke-dashoffset: 0; }}
  }}

  @keyframes airDrift {{
    0%, 100% {{ transform: translateX(0px); opacity: 0.35; }}
    50% {{ transform: translateX(5px); opacity: 0.9; }}
  }}

  @keyframes dropFall {{
    0% {{ transform: translateY(0px); opacity: 0; }}
    18% {{ opacity: 1; }}
    85% {{ opacity: 0.95; }}
    100% {{ transform: translateY(72px); opacity: 0; }}
  }}

  @keyframes beadPulse {{
    0%, 100% {{ opacity: 0.45; }}
    50% {{ opacity: 1; }}
  }}

  @keyframes waveSlide {{
    0% {{ transform: translateX(0px); }}
    100% {{ transform: translateX(-40px); }}
  }}

  @keyframes spinFan {{
    0% {{ transform: rotate(0deg); }}
    100% {{ transform: rotate(360deg); }}
  }}

  {flow_css}

  .readout-panel {{
    display: flex;
    flex-direction: column;
    gap: 8px;
    justify-content: space-between;
  }}

  .output-hero {{
    background: #0d2233;
    color: #edf2f4;
    border-left: 6px solid {status_color};
    border-radius: 2px;
    padding: 16px 18px;
  }}

  .output-kicker {{
    font-size: 0.82rem;
    font-weight: 500;
    color: #9eb3c2;
    margin-bottom: 4px;
  }}

  .output-val {{
    font-size: 2.1rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    color: #edf2f4;
    line-height: 1.05;
    font-variant-numeric: tabular-nums;
  }}

  .output-sub {{
    font-size: 0.82rem;
    color: #9eb3c2;
    margin-top: 6px;
    font-variant-numeric: tabular-nums;
  }}

  .kpi-mini-grid {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 8px;
    flex: 1;
  }}

  .kpi-mini {{
    background: #e1e6e3;
    border-radius: 2px;
    padding: 10px 12px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}

  .kpi-mini-lbl {{
    font-size: 0.78rem;
    color: #445866;
    font-weight: 500;
  }}

  .kpi-mini-val {{
    font-size: 0.96rem;
    font-weight: 800;
    color: #0d1e29;
    font-variant-numeric: tabular-nums;
    margin-top: 4px;
  }}

  /* Recorded Snapshots Log */
  .log-panel {{
    margin-top: 14px;
    background: #e1e6e3;
    padding: 12px 14px;
    border-radius: 2px;
  }}

  .log-header {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 8px;
  }}

  .log-title {{
    font-size: 0.88rem;
    font-weight: 800;
    color: #0d1e29;
  }}

  .log-actions {{
    display: flex;
    gap: 6px;
  }}

  .log-table-wrap {{
    max-height: 124px;
    overflow-y: auto;
    background: #f7f9f8;
    border-radius: 2px;
  }}

  table.log-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 0.82rem;
  }}
  table.log-table th {{
    position: sticky;
    top: 0;
    background: #0d2233;
    color: #edf2f4;
    font-weight: 700;
    text-align: left;
    padding: 6px 10px;
    font-size: 0.78rem;
  }}
  table.log-table td {{
    padding: 6px 10px;
    font-variant-numeric: tabular-nums;
    color: #0d1e29;
  }}
  table.log-table tbody tr:nth-child(even) {{
    background: #ecefed;
  }}
  .log-empty {{
    padding: 12px 14px;
    font-size: 0.84rem;
    color: #445866;
    text-align: center;
  }}
</style>
</head>
<body>
  <div class="viz-shell">
    <!-- Simulation Playback & Snapshot Controls -->
    <div class="sim-toolbar">
      <div class="sim-controls-left">
        <button id="btnPlayPause" class="sim-btn sim-btn-primary" type="button">Pause</button>
        <button id="btnReset" class="sim-btn" type="button">Reset</button>
        <select id="speedSelect" class="sim-select" title="Simulation time speed">
          <option value="1">1× Real-time</option>
          <option value="60">60× (1 min/s)</option>
          <option value="600" selected>600× (10 min/s)</option>
          <option value="3600">3600× (1 hr/s)</option>
        </select>
        <div class="sim-clock-box">
          <span id="simClock">00:00:00</span>
          <span id="simBadge" class="sim-state-tag badge-running">Running</span>
        </div>
      </div>

      <div class="sim-controls-right">
        <button id="btnRecord" class="sim-btn sim-btn-record" type="button">Record Snapshot</button>
      </div>
    </div>

    <!-- Time Scrubber (0 to 24 hours) -->
    <div class="scrubber-row">
      <span class="scrubber-lbl">Elapsed horizon (0–24 h)</span>
      <input id="timeScrubber" class="sim-scrubber" type="range" min="0" max="86400" step="60" value="3600" />
      <span id="scrubberReadout" class="scrubber-lbl" style="color:#005288;">1.00 h</span>
    </div>

    <div class="viz-grid">
      <div id="scadaStage" class="scada-stage">
        <svg class="awg-diagram" viewBox="0 0 740 264">
          <defs>
            <clipPath id="tankClip">
              <rect x="514" y="76" width="160" height="150" />
            </clipPath>
          </defs>

          <!-- Floor Datum Plinth -->
          <rect x="16" y="238" width="708" height="8" fill="#0d2233" />

          <!-- ============================================================ -->
          <!-- LEFT ASSEMBLY: CUTAWAY AWG CONDENSER & PELTIER TEC CHASSIS    -->
          <!-- ============================================================ -->
          <!-- Outer Machined Housing -->
          <rect x="34" y="26" width="234" height="212" fill="#1b2e3c" />
          <!-- Recessed Aluminum Chamber -->
          <rect x="44" y="56" width="214" height="134" fill="#d4dbd7" />

          <!-- Top Header Plate -->
          <text x="48" y="45" fill="#edf2f4" font-family="Cabinet Grotesk, sans-serif" font-size="12" font-weight="800">AWG CONDENSER UNIT</text>
          <rect x="206" y="34" width="52" height="14" fill="{status_color}" />

          <!-- Intake Air Louvers (Left Side) -->
          <g class="air-chevron" fill="none" stroke="#005288" stroke-width="2.2" stroke-linecap="square">
            <polyline points="14,122 22,128 14,134" />
            <polyline points="14,138 22,144 14,150" />
            <polyline points="14,154 22,160 14,166" />
          </g>
          <rect x="34" y="106" width="10" height="68" fill="#0d2233" />

          <!-- Axial Intake Fan Housing -->
          <circle cx="96" cy="140" r="36" fill="#0d2233" />
          <circle cx="96" cy="140" r="31" fill="#ecefed" />
          <g class="fan-spin">
            <line x1="96" y1="113" x2="96" y2="167" stroke="#005288" stroke-width="5" stroke-linecap="butt" />
            <line x1="69" y1="140" x2="123" y2="140" stroke="#005288" stroke-width="5" stroke-linecap="butt" />
            <line x1="77" y1="121" x2="115" y2="159" stroke="#006d77" stroke-width="3.5" stroke-linecap="butt" />
            <line x1="115" y1="121" x2="77" y2="159" stroke="#006d77" stroke-width="3.5" stroke-linecap="butt" />
          </g>
          <circle cx="96" cy="140" r="8" fill="#0d2233" />
          <circle cx="96" cy="140" r="3" fill="#edf2f4" />

          <!-- Upper Peltier TEC Thermal Bridge & Copper Rejection Heatsink -->
          <rect x="148" y="64" width="98" height="22" fill="#b84a14" />
          <rect x="156" y="64" width="6" height="14" fill="#1b2e3c" />
          <rect x="170" y="64" width="6" height="14" fill="#1b2e3c" />
          <rect x="184" y="64" width="6" height="14" fill="#1b2e3c" />
          <rect x="198" y="64" width="6" height="14" fill="#1b2e3c" />
          <rect x="212" y="64" width="6" height="14" fill="#1b2e3c" />
          <rect x="226" y="64" width="6" height="14" fill="#1b2e3c" />
          <!-- Ceramic TEC Junction Bar -->
          <rect x="148" y="86" width="98" height="7" fill="#f7f9f8" />
          <text x="197" y="99" text-anchor="middle" fill="#1b2e3c" font-family="Cabinet Grotesk, sans-serif" font-size="8.5" font-weight="800">TEC BRIDGE</text>

          <!-- Chilled Evaporator Fin-Tube Core -->
          <rect x="148" y="104" width="98" height="66" fill="#0d2233" />
          <rect x="155" y="110" width="8" height="54" fill="#006d77" />
          <rect x="169" y="110" width="8" height="54" fill="#005288" />
          <rect x="183" y="110" width="8" height="54" fill="#006d77" />
          <rect x="197" y="110" width="8" height="54" fill="#005288" />
          <rect x="211" y="110" width="8" height="54" fill="#006d77" />
          <rect x="225" y="110" width="8" height="54" fill="#005288" />
          <rect x="239" y="110" width="4" height="54" fill="#38a3d1" />

          <!-- Condensation Drip Pan under Evaporator -->
          <polygon points="148,170 246,170 236,184 158,184" fill="#005288" />
          <circle class="coil-bead" cx="164" cy="175" r="2.5" fill="#edf2f4" />
          <circle class="coil-bead" cx="192" cy="176" r="2.5" fill="#edf2f4" />
          <circle class="coil-bead" cx="220" cy="175" r="2.5" fill="#edf2f4" />

          <!-- Chassis Lower Telemetry Plate -->
          <rect x="44" y="198" width="214" height="30" fill="#0d2233" />
          <text x="54" y="217" fill="#edf2f4" font-family="Cabinet Grotesk, sans-serif" font-size="11" font-weight="700">Tevp {tevp_c:.1f} °C</text>
          <text x="150" y="217" fill="#38a3d1" font-family="Cabinet Grotesk, sans-serif" font-size="11" font-weight="700">Dew {dp_text}</text>

          <!-- ============================================================ -->
          <!-- CENTER: STAINLESS TRANSFER MANIFOLD & BOROSILICATE SIGHT PIPE -->
          <!-- ============================================================ -->
          <!-- Pipe Outer Wall -->
          <rect x="268" y="114" width="244" height="24" fill="#f7f9f8" stroke="#1b2e3c" stroke-width="2.5" />
          <!-- Manifold Flanges -->
          <rect x="266" y="106" width="10" height="40" fill="#0d2233" />
          <rect x="382" y="106" width="12" height="40" fill="#0d2233" />
          <rect x="385" y="112" width="6" height="28" fill="#b84a14" />
          <rect x="502" y="106" width="10" height="40" fill="#0d2233" />

          <!-- Animated Laminar Flow Bars Inside Pipe -->
          <line class="water-stream" x1="276" y1="126" x2="504" y2="126"
                stroke="#005288" stroke-width="12" stroke-dasharray="18 8" stroke-linecap="butt" />
          <line class="water-stream" x1="276" y1="122" x2="504" y2="122"
                stroke="#38a3d1" stroke-width="3.5" stroke-dasharray="12 14" stroke-linecap="butt" />

          <!-- Manifold Flow Label -->
          <text x="388" y="164" text-anchor="middle" fill="#445866" font-family="Cabinet Grotesk, sans-serif" font-size="10.5" font-weight="700">CONDENSATE MANIFOLD</text>

          <!-- ============================================================ -->
          <!-- RIGHT ASSEMBLY: GRADUATED BOROSILICATE COLLECTION CISTERN     -->
          <!-- ============================================================ -->
          <!-- Cistern Cap & Label -->
          <rect x="506" y="54" width="176" height="22" fill="#0d2233" />
          <text x="594" y="69" text-anchor="middle" fill="#edf2f4" font-family="Cabinet Grotesk, sans-serif" font-size="11.5" font-weight="800">COLLECTION CISTERN</text>

          <!-- Cistern Cavity -->
          <rect x="514" y="76" width="160" height="150" fill="#f7f9f8" />

          <!-- Water Column Inside Cistern -->
          <g clip-path="url(#tankClip)">
            <rect id="tankWaterRect" x="514" y="{tank_top_y:.1f}" width="160" height="{tank_fill_h + 12:.1f}" fill="#005288" />
            <path id="tankWavePath" class="tank-wave"
                  d="M 510 {tank_top_y:.1f} Q 530 {tank_top_y - 5:.1f}, 550 {tank_top_y:.1f} T 590 {tank_top_y:.1f} T 630 {tank_top_y:.1f} T 670 {tank_top_y:.1f} T 710 {tank_top_y:.1f} L 710 236 L 510 236 Z"
                  fill="#38a3d1" fill-opacity="0.45" />
          </g>

          <!-- Inlet Elbow Nozzle Inside Tank -->
          <path d="M 512 114 L 558 114 L 558 134 L 542 134 L 542 130 L 512 130 Z" fill="#1b2e3c" />

          <!-- Falling Condensate Droplets -->
          <g transform="translate(550, 140)">
            <rect class="droplet" x="-3" y="-6" width="6" height="12" rx="3" fill="#005288" />
            <rect class="droplet droplet-2" x="-11" y="-12" width="5" height="10" rx="2.5" fill="#38a3d1" />
            <rect class="droplet droplet-3" x="6" y="-10" width="5" height="10" rx="2.5" fill="#006d77" />
          </g>

          <!-- Cistern Outer Frame & Graduated Sight Scale -->
          <rect x="514" y="76" width="160" height="150" fill="none" stroke="#0d2233" stroke-width="3" />
          <line x1="658" y1="112" x2="674" y2="112" stroke="#0d2233" stroke-width="2" />
          <line x1="664" y1="131" x2="674" y2="131" stroke="#445866" stroke-width="1.2" />
          <line x1="658" y1="150" x2="674" y2="150" stroke="#0d2233" stroke-width="2" />
          <line x1="664" y1="169" x2="674" y2="169" stroke="#445866" stroke-width="1.2" />
          <line x1="658" y1="188" x2="674" y2="188" stroke="#0d2233" stroke-width="2" />
          <text x="682" y="116" fill="#445866" font-family="Cabinet Grotesk, sans-serif" font-size="9.5" font-weight="700">75%</text>
          <text x="682" y="154" fill="#445866" font-family="Cabinet Grotesk, sans-serif" font-size="9.5" font-weight="700">50%</text>
          <text x="682" y="192" fill="#445866" font-family="Cabinet Grotesk, sans-serif" font-size="9.5" font-weight="700">25%</text>

          <!-- Cistern Base Foot -->
          <rect x="506" y="226" width="176" height="12" fill="#1b2e3c" />

          <text id="tankFillLabel" x="594" y="259" text-anchor="middle" fill="#0d1e29" font-family="Cabinet Grotesk, sans-serif" font-size="11" font-weight="800">
            Cistern fill: {fill_pct:.0f}% ({tank_capacity_l:.0f} L scale)
          </text>
        </svg>
      </div>

      <div class="readout-panel">
        <div class="output-hero">
          <div class="output-kicker">Accumulated Water Output</div>
          <div id="liveOutputVal" class="output-val">{display_value}</div>
          <div id="baselineSub" class="output-sub">1 h baseline: {display_value}</div>
        </div>

        <div class="kpi-mini-grid">
          <div class="kpi-mini">
            <div class="kpi-mini-lbl">Production rate</div>
            <div class="kpi-mini-val">{rate_text}</div>
          </div>
          <div class="kpi-mini">
            <div class="kpi-mini-lbl">Engine status</div>
            <div class="kpi-mini-val" style="color: {status_color};">{production_status}</div>
          </div>
          <div class="kpi-mini">
            <div class="kpi-mini-lbl">Condensation state</div>
            <div class="kpi-mini-val">{operating_condition}</div>
          </div>
          <div class="kpi-mini">
            <div class="kpi-mini-lbl">Extractable moisture</div>
            <div class="kpi-mini-val">{moisture_text}</div>
          </div>
        </div>
      </div>
    </div>

    <!-- Recorded Snapshots Table -->
    <div class="log-panel">
      <div class="log-header">
        <span class="log-title">Recorded time snapshots (<span id="logCount">0</span>)</span>
        <div class="log-actions">
          <button id="btnExportCsv" class="sim-btn" type="button" disabled>Export CSV</button>
          <button id="btnClearLog" class="sim-btn" type="button" disabled>Clear</button>
        </div>
      </div>
      <div class="log-table-wrap">
        <div id="logEmpty" class="log-empty">
          Pause or scrub to any timestamp and click <strong>Record Snapshot</strong> to log production readings.
        </div>
        <table id="logTable" class="log-table" style="display:none;">
          <thead>
            <tr>
              <th>#</th>
              <th>Elapsed</th>
              <th>Accumulated (L)</th>
              <th>Rate (L/h)</th>
              <th>Cistern Fill</th>
              <th>Tevp</th>
              <th>Dew Pt</th>
              <th>State</th>
            </tr>
          </thead>
          <tbody id="logTbody"></tbody>
        </table>
      </div>
    </div>
  </div>

  <script>
    (function() {{
      const CFG = {sim_config_json};
      const STORAGE_KEY = "awg_sim_snapshots_v1";
      const MAX_SECONDS = 86400;

      const stageEl = document.getElementById("scadaStage");
      const btnPlayPause = document.getElementById("btnPlayPause");
      const btnReset = document.getElementById("btnReset");
      const btnRecord = document.getElementById("btnRecord");
      const btnExportCsv = document.getElementById("btnExportCsv");
      const btnClearLog = document.getElementById("btnClearLog");
      const speedSelect = document.getElementById("speedSelect");
      const simClockEl = document.getElementById("simClock");
      const simBadgeEl = document.getElementById("simBadge");
      const scrubberEl = document.getElementById("timeScrubber");
      const scrubberReadoutEl = document.getElementById("scrubberReadout");
      const liveOutputValEl = document.getElementById("liveOutputVal");
      const tankWaterRectEl = document.getElementById("tankWaterRect");
      const tankWavePathEl = document.getElementById("tankWavePath");
      const tankFillLabelEl = document.getElementById("tankFillLabel");
      const logCountEl = document.getElementById("logCount");
      const logEmptyEl = document.getElementById("logEmpty");
      const logTableEl = document.getElementById("logTable");
      const logTbodyEl = document.getElementById("logTbody");

      let elapsedSec = CFG.isFlowing ? 3600 : 0;
      let isPaused = !CFG.isFlowing;
      let lastTickMs = performance.now();

      function loadSnapshots() {{
        try {{
          const raw = window.sessionStorage.getItem(STORAGE_KEY);
          return raw ? JSON.parse(raw) : [];
        }} catch (_) {{
          return [];
        }}
      }}

      function saveSnapshots(rows) {{
        try {{
          window.sessionStorage.setItem(STORAGE_KEY, JSON.stringify(rows));
        }} catch (_) {{}}
      }}

      let snapshots = loadSnapshots();

      function formatHMS(totalSec) {{
        const s = Math.max(0, Math.floor(totalSec));
        const hrs = Math.floor(s / 3600);
        const mins = Math.floor((s % 3600) / 60);
        const secs = s % 60;
        return (
          String(hrs).padStart(2, "0") + ":" +
          String(mins).padStart(2, "0") + ":" +
          String(secs).padStart(2, "0")
        );
      }}

      function getTankScale(litres) {{
        if (litres <= 2.0) return 2.0;
        if (litres <= 5.0) return 5.0;
        if (litres <= 20.0) return 20.0;
        if (litres <= 50.0) return 50.0;
        return 100.0;
      }}

      function computeCurrentMetrics() {{
        const hours = elapsedSec / 3600.0;
        const accumL = CFG.isFlowing ? Math.max(0, CFG.rateLH * hours) : 0.0;
        const capL = getTankScale(Math.max(accumL, CFG.initialCapacityL));
        const fillPct = CFG.isFlowing && accumL > 0
          ? Math.min(96.0, Math.max(4.0, (accumL / capL) * 100.0))
          : 0.0;
        return {{ hours, accumL, capL, fillPct }};
      }}

      function updateVisuals() {{
        const {{ hours, accumL, capL, fillPct }} = computeCurrentMetrics();

        simClockEl.textContent = formatHMS(elapsedSec);
        scrubberEl.value = String(Math.min(MAX_SECONDS, Math.round(elapsedSec)));
        scrubberReadoutEl.textContent = hours.toFixed(2) + " h";

        if (CFG.isFlowing) {{
          liveOutputValEl.textContent = accumL.toFixed(3) + " L";
        }}

        const fillH = (fillPct / 100.0) * 144.0;
        const topY = 224.0 - fillH;
        tankWaterRectEl.setAttribute("y", topY.toFixed(1));
        tankWaterRectEl.setAttribute("height", (fillH + 12.0).toFixed(1));
        const waveD =
          `M 510 ${{topY.toFixed(1)}} Q 530 ${{(topY - 5).toFixed(1)}}, 550 ${{topY.toFixed(1)}} ` +
          `T 590 ${{topY.toFixed(1)}} T 630 ${{topY.toFixed(1)}} T 670 ${{topY.toFixed(1)}} ` +
          `T 710 ${{topY.toFixed(1)}} L 710 236 L 510 236 Z`;
        tankWavePathEl.setAttribute("d", waveD);
        tankFillLabelEl.textContent = `Cistern fill: ${{Math.round(fillPct)}}% (${{capL.toFixed(0)}} L scale)`;

        if (!CFG.isFlowing) {{
          stageEl.classList.add("is-paused");
          btnPlayPause.disabled = true;
          btnPlayPause.textContent = "Pause";
          btnPlayPause.className = "sim-btn";
          simBadgeEl.textContent = "Idle";
          simBadgeEl.className = "sim-state-tag badge-idle";
        }} else if (isPaused) {{
          stageEl.classList.add("is-paused");
          btnPlayPause.disabled = false;
          btnPlayPause.textContent = "Resume";
          btnPlayPause.className = "sim-btn sim-btn-paused";
          simBadgeEl.textContent = "Paused";
          simBadgeEl.className = "sim-state-tag badge-paused";
        }} else {{
          stageEl.classList.remove("is-paused");
          btnPlayPause.disabled = false;
          btnPlayPause.textContent = "Pause";
          btnPlayPause.className = "sim-btn sim-btn-primary";
          simBadgeEl.textContent = "Running";
          simBadgeEl.className = "sim-state-tag badge-running";
        }}
      }}

      function renderSnapshots() {{
        logCountEl.textContent = String(snapshots.length);
        const hasRows = snapshots.length > 0;
        logEmptyEl.style.display = hasRows ? "none" : "block";
        logTableEl.style.display = hasRows ? "table" : "none";
        btnExportCsv.disabled = !hasRows;
        btnClearLog.disabled = !hasRows;

        if (!hasRows) {{
          logTbodyEl.innerHTML = "";
          return;
        }}

        logTbodyEl.innerHTML = snapshots
          .map((r, idx) => `
            <tr>
              <td>${{idx + 1}}</td>
              <td>${{r.elapsed}}</td>
              <td>${{r.accumulated_l}}</td>
              <td>${{r.rate_l_h}}</td>
              <td>${{r.tank_fill}}</td>
              <td>${{r.tevp}}</td>
              <td>${{r.dew_pt}}</td>
              <td>${{r.state}}</td>
            </tr>
          `)
          .join("");
      }}

      btnPlayPause.addEventListener("click", () => {{
        if (!CFG.isFlowing) return;
        isPaused = !isPaused;
        lastTickMs = performance.now();
        updateVisuals();
      }});

      btnReset.addEventListener("click", () => {{
        elapsedSec = 0;
        lastTickMs = performance.now();
        updateVisuals();
      }});

      scrubberEl.addEventListener("input", () => {{
        elapsedSec = Number(scrubberEl.value);
        if (CFG.isFlowing && !isPaused) {{
          isPaused = true;
        }}
        lastTickMs = performance.now();
        updateVisuals();
      }});

      btnRecord.addEventListener("click", () => {{
        const {{ accumL, capL, fillPct }} = computeCurrentMetrics();
        snapshots.unshift({{
          elapsed: formatHMS(elapsedSec),
          accumulated_l: CFG.isFlowing ? accumL.toFixed(3) : "0.000",
          rate_l_h: CFG.isFlowing ? CFG.rateLH.toFixed(3) : "0.000",
          tank_fill: `${{Math.round(fillPct)}}% (${{capL.toFixed(0)}}L)`,
          tevp: `${{CFG.tevpC.toFixed(1)}}°C`,
          dew_pt: CFG.dewPointText,
          state: CFG.operatingCondition,
        }});
        saveSnapshots(snapshots);
        renderSnapshots();
      }});

      btnExportCsv.addEventListener("click", () => {{
        if (!snapshots.length) return;
        const header = ["Index", "Elapsed_Time", "Accumulated_L", "Rate_L_per_h", "Tank_Fill", "Tevp_C", "Dew_Point", "Operating_State"];
        const lines = [header.join(",")];
        snapshots.forEach((r, idx) => {{
          const row = [
            idx + 1,
            r.elapsed,
            r.accumulated_l,
            r.rate_l_h,
            `"${{r.tank_fill}}"`,
            `"${{r.tevp}}"`,
            `"${{r.dew_pt}}"`,
            `"${{r.state}}"`,
          ];
          lines.push(row.join(","));
        }});
        const blob = new Blob([lines.join("\\n")], {{ type: "text/csv;charset=utf-8;" }});
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = "awg_water_production_snapshots.csv";
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        URL.revokeObjectURL(url);
      }});

      btnClearLog.addEventListener("click", () => {{
        snapshots = [];
        saveSnapshots(snapshots);
        renderSnapshots();
      }});

      function tick(nowMs) {{
        const dtSec = Math.min(0.25, Math.max(0, (nowMs - lastTickMs) / 1000.0));
        lastTickMs = nowMs;
        if (CFG.isFlowing && !isPaused) {{
          const speed = Number(speedSelect.value) || 600;
          elapsedSec += dtSec * speed;
          if (elapsedSec >= MAX_SECONDS) {{
            elapsedSec = MAX_SECONDS;
            isPaused = true;
          }}
          updateVisuals();
        }}
        requestAnimationFrame(tick);
      }}

      updateVisuals();
      renderSnapshots();
      requestAnimationFrame(tick);
    }})();
  </script>
</body>
</html>
"""
    components.html(html, height=520, scrolling=True)
