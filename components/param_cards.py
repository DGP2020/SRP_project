"""Architectural instrument parameter cards with flat rotary arc gauges."""

import math
from typing import Any, Dict, Optional
import streamlit as st

from utils.config import MACHINE_PARAMETERS


_INSTRUMENT_COLORS = {
    "Tevp": "#005288",
    "Tcold": "#006d77",
    "Thot": "#b84a14",
    "Th_TEC": "#a81e22",
}


def _arc_path(cx: float, cy: float, r: float, start_deg: float, end_deg: float) -> str:
    """Build an SVG arc path from start_deg to end_deg (degrees clockwise from top)."""
    if abs(end_deg - start_deg) < 0.1:
        return ""

    def _pt(deg: float) -> tuple[float, float]:
        rad = math.radians(deg - 90.0)
        return cx + r * math.cos(rad), cy + r * math.sin(rad)

    x1, y1 = _pt(end_deg)
    x0, y0 = _pt(start_deg)
    large_arc = 1 if (end_deg - start_deg) > 180.0 else 0
    return f"M {x1:.1f} {y1:.1f} A {r:.1f} {r:.1f} 0 {large_arc} 0 {x0:.1f} {y0:.1f}"


def render_recommended_parameter_cards(
    recommended_params: Optional[Dict[str, float]],
    current_params: Dict[str, float],
    valid_ranges: Dict[str, Dict[str, float]],
    dataset_ranges: Dict[str, Dict[str, float]],
    model_connected: bool,
) -> None:
    """Render 4 architectural rotary indicator tiles for Tevp, Thot, Tcold, and Th,TEC."""
    cols = st.columns(4, gap="small")
    param_keys = ("Tevp", "Thot", "Tcold", "Th_TEC")

    for col, key in zip(cols, param_keys):
        meta = MACHINE_PARAMETERS[key]
        color = _INSTRUMENT_COLORS.get(key, meta["color"])
        unit = meta["unit"]
        cur_val = float(current_params.get(key, meta["default"]))

        v_range = valid_ranges.get(key, {"min": meta["min"], "max": meta["max"]})
        d_range = dataset_ranges.get(key, v_range)
        v_min, v_max = float(v_range["min"]), float(v_range["max"])
        d_min, d_max = float(d_range["min"]), float(d_range["max"])

        rec_val = (
            float(recommended_params[key])
            if (model_connected and recommended_params and key in recommended_params)
            else None
        )

        if rec_val is not None:
            frac = max(0.0, min(1.0, (rec_val - v_min) / max(v_max - v_min, 1e-6)))
            sweep_end = -125.0 + frac * 250.0
            bg_arc = _arc_path(60.0, 56.0, 42.0, -125.0, 125.0)
            val_arc = _arc_path(60.0, 56.0, 42.0, -125.0, sweep_end)

            delta = rec_val - cur_val
            if abs(delta) < 0.05:
                delta_str = "Matches"
                delta_color = "#1b6e44"
            else:
                delta_str = f"{delta:+.1f} {unit}"
                delta_color = "#005288" if delta < 0 else "#b84a14"

            in_dataset = (d_min - 1e-6) <= rec_val <= (d_max + 1e-6)
            domain_badge = (
                '<span class="awg-param-status awg-domain-ok">Validated</span>'
                if in_dataset
                else '<span class="awg-param-status awg-domain-extrap">Extended</span>'
            )
            center_text = f"{rec_val:.1f}"
        else:
            bg_arc = _arc_path(60.0, 56.0, 42.0, -125.0, 125.0)
            val_arc = ""
            delta_str = "Pending"
            delta_color = "#9a5404"
            domain_badge = '<span class="awg-param-status awg-domain-pending">Pending</span>'
            center_text = "—"

        card_html = f"""
        <div class="awg-param-card" style="--param-accent:{color};">
          <div class="awg-param-top">
            <span class="awg-param-code">{meta['variable']}</span>
            {domain_badge}
          </div>
          <div class="awg-param-title">{meta['label']}</div>
          <svg width="120" height="96" viewBox="0 0 120 96" style="display:block; margin:4px auto 2px auto;">
            <path d="{bg_arc}" fill="none" stroke="#d4dbd7" stroke-width="9" stroke-linecap="butt" />
            {f'<path d="{val_arc}" fill="none" stroke="{color}" stroke-width="9" stroke-linecap="butt" />' if val_arc else ''}
            <text x="60" y="58" text-anchor="middle" fill="#0d1e29"
                  font-family="Cabinet Grotesk, sans-serif" font-size="22" font-weight="800">{center_text}</text>
            <text x="60" y="75" text-anchor="middle" fill="{color}"
                  font-family="Cabinet Grotesk, sans-serif" font-size="11" font-weight="700">{unit}</text>
          </svg>
          <div class="awg-param-rows">
            <div class="awg-param-row">
              <span>Current setpoint</span>
              <strong>{cur_val:.1f} {unit}</strong>
            </div>
            <div class="awg-param-row">
              <span>Adjustment</span>
              <strong style="color:{delta_color};">{delta_str}</strong>
            </div>
            <div class="awg-param-row">
              <span>Dataset range</span>
              <strong>{d_min:.1f}–{d_max:.1f} {unit}</strong>
            </div>
            <div class="awg-param-row">
              <span>Operating bounds</span>
              <strong>{v_min:.1f}–{v_max:.1f} {unit}</strong>
            </div>
          </div>
        </div>
        """
        with col:
            st.markdown(card_html, unsafe_allow_html=True)
