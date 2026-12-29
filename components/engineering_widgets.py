"""Engineering UI widgets, range cards, constraint panels, and inner filament schematic."""

from __future__ import annotations

import html
import math
from typing import Any, Dict, List, Optional


def status_color_meta(status: str) -> Dict[str, str]:
    """Map parameter/design status to flat architectural color hex, CSS badge class, and label."""
    normalized = str(status or "PENDING").strip().upper()
    if normalized == "OK":
        return {"hex": "#1b6e44", "badge_cls": "awg-tier-green", "label": "Within Recommended"}
    if normalized == "WARN":
        return {"hex": "#9a5404", "badge_cls": "awg-tier-yellow", "label": "Approaching Limits"}
    if normalized == "CRITICAL":
        return {"hex": "#a81e22", "badge_cls": "awg-tier-red", "label": "Outside Limits"}
    return {"hex": "#445866", "badge_cls": "awg-tier-pending", "label": "Backend Pending"}


def compute_range_marker_pct(
    value: Optional[float],
    min_val: Optional[float],
    max_val: Optional[float],
) -> Optional[float]:
    """Return clamped 0.0..100.0 percentage for a marker within [min_val, max_val]."""
    if value is None or min_val is None or max_val is None:
        return None
    try:
        v = float(value)
        lo = float(min_val)
        hi = float(max_val)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(v) and math.isfinite(lo) and math.isfinite(hi)) or hi <= lo:
        return None
    pct = ((v - lo) / (hi - lo)) * 100.0
    return max(0.0, min(100.0, pct))


def compute_filament_visual_geometry(
    selected: Optional[float],
    min_len: Optional[float],
    max_len: Optional[float],
    rec_len: Optional[float],
    status: str = "PENDING",
) -> Dict[str, Any]:
    """Compute coil turns, fill ratio, marker positions, and stroke color for the filament SVG."""
    if selected is None or min_len is None or max_len is None:
        return {
            "fill_ratio": 0.5,
            "coil_turns": 8,
            "stroke_color": status_color_meta("PENDING")["hex"],
            "marker_x_pct": 50.0,
            "rec_x_pct": 50.0,
            "is_placeholder": True,
        }
    try:
        sel_f = float(selected)
        min_f = float(min_len)
        max_f = float(max_len)
    except (TypeError, ValueError):
        return {
            "fill_ratio": 0.5,
            "coil_turns": 8,
            "stroke_color": status_color_meta("PENDING")["hex"],
            "marker_x_pct": 50.0,
            "rec_x_pct": 50.0,
            "is_placeholder": True,
        }

    if not (math.isfinite(sel_f) and math.isfinite(min_f) and math.isfinite(max_f)) or max_f <= min_f:
        return {
            "fill_ratio": 0.5,
            "coil_turns": 8,
            "stroke_color": status_color_meta("PENDING")["hex"],
            "marker_x_pct": 50.0,
            "rec_x_pct": 50.0,
            "is_placeholder": True,
        }

    fill_ratio = max(0.0, min(1.0, (sel_f - min_f) / (max_f - min_f)))
    coil_turns = int(round(6 + fill_ratio * 12))
    marker_x_pct = round(fill_ratio * 100.0, 2)

    rec_x_pct = 50.0
    if rec_len is not None:
        rec_pct = compute_range_marker_pct(rec_len, min_f, max_f)
        if rec_pct is not None:
            rec_x_pct = round(rec_pct, 2)

    return {
        "fill_ratio": fill_ratio,
        "coil_turns": coil_turns,
        "stroke_color": status_color_meta(status)["hex"],
        "marker_x_pct": marker_x_pct,
        "rec_x_pct": rec_x_pct,
        "is_placeholder": False,
    }


def _fmt_num(val: Optional[float], unit: str = "", precision: int = 2) -> str:
    if val is None:
        return "Pending"
    try:
        num = float(val)
        if not math.isfinite(num):
            return "Pending"
        return f"{num:.{precision}f}{(' ' + unit) if unit else ''}"
    except (TypeError, ValueError):
        return "Pending"


def build_inner_filament_schematic_svg(result: Any) -> str:
    """Build a 2D cutaway SVG of the AWG evaporator coil housing with Min/Rec/Selected markers."""
    available = bool(getattr(result, "available", False)) if result is not None else False
    selected = getattr(result, "selected_length", None) if result is not None else None
    min_len = getattr(result, "min_length", None) if result is not None else None
    max_len = getattr(result, "max_length", None) if result is not None else None
    rec_len = getattr(result, "recommended_length", None) if result is not None else None
    unit = str(getattr(result, "unit", "m") or "m") if result is not None else "m"
    status = str(getattr(result, "status", "PENDING") or "PENDING") if result is not None else "PENDING"
    mat_name = str(getattr(result, "material_name", "Evaporator Filament") or "Evaporator Filament") if result is not None else "Evaporator Filament"

    geom = compute_filament_visual_geometry(selected, min_len, max_len, rec_len, status=status)
    meta = status_color_meta(status if available else "PENDING")

    # SVG coordinate frame
    width = 760
    height = 240
    housing_x, housing_y, housing_w, housing_h = 80, 46, 600, 108
    coil_x0 = housing_x + 28
    coil_max_w = housing_w - 56
    active_w = max(48.0, coil_max_w * (0.28 + 0.72 * geom["fill_ratio"]))
    coil_y_mid = housing_y + housing_h / 2.0
    coil_amp = 32.0

    turns = max(4, int(geom["coil_turns"]))
    step_x = active_w / turns
    path_parts: List[str] = [f"M {coil_x0:.1f} {coil_y_mid:.1f}"]
    for i in range(turns):
        x_start = coil_x0 + i * step_x
        x_mid1 = x_start + step_x * 0.25
        x_mid2 = x_start + step_x * 0.50
        x_mid3 = x_start + step_x * 0.75
        x_end = x_start + step_x
        path_parts.append(
            f"Q {x_mid1:.1f} {coil_y_mid - coil_amp:.1f}, {x_mid2:.1f} {coil_y_mid:.1f} "
            f"Q {x_mid3:.1f} {coil_y_mid + coil_amp:.1f}, {x_end:.1f} {coil_y_mid:.1f}"
        )
    coil_path = " ".join(path_parts)

    # Bottom ruler bar coordinates
    bar_x0 = 90.0
    bar_w = 580.0
    bar_y = 188.0
    sel_x = bar_x0 + (geom["marker_x_pct"] / 100.0) * bar_w
    rec_x = bar_x0 + (geom["rec_x_pct"] / 100.0) * bar_w

    min_txt = _fmt_num(min_len, unit)
    max_txt = _fmt_num(max_len, unit)
    rec_txt = _fmt_num(rec_len, unit)
    sel_txt = _fmt_num(selected, unit)
    safe_mat = html.escape(mat_name)
    safe_label = html.escape(meta["label"])
    stroke_color = html.escape(geom["stroke_color"])

    dash_attr = ' stroke-dasharray="6 4"' if geom["is_placeholder"] else ""

    return (
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="240" '
        f'xmlns="http://www.w3.org/2000/svg" role="img" '
        f'aria-label="Inner filament coil schematic">'
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#f7f9f8" rx="2"/>'
        f'<text x="20" y="26" font-family="Cabinet Grotesk, Arial, sans-serif" font-size="13" '
        f'font-weight="700" fill="#0d1e29">EVAPORATOR COIL CUTAWAY — {safe_mat}</text>'
        f'<rect x="{width - 196}" y="10" width="176" height="24" rx="2" fill="{stroke_color}" opacity="0.14"/>'
        f'<text x="{width - 108}" y="26" text-anchor="middle" font-family="Cabinet Grotesk, Arial, sans-serif" '
        f'font-size="11" font-weight="700" fill="{stroke_color}">{safe_label}</text>'
        # Outer evaporator housing
        f'<rect x="{housing_x}" y="{housing_y}" width="{housing_w}" height="{housing_h}" '
        f'fill="#e1e6e3" stroke="#0d2233" stroke-width="2.5" rx="2"/>'
        f'<rect x="{housing_x + 8}" y="{housing_y + 8}" width="{housing_w - 16}" height="{housing_h - 16}" '
        f'fill="#edf2f4" stroke="#b8c4be" stroke-width="1"/>'
        # Air inlet & condensate outlet labels
        f'<text x="16" y="{coil_y_mid - 4:.1f}" font-family="Cabinet Grotesk, Arial, sans-serif" '
        f'font-size="11" font-weight="700" fill="#005288">AIR IN</text>'
        f'<line x1="18" y1="{coil_y_mid + 4:.1f}" x2="{housing_x - 4}" y2="{coil_y_mid + 4:.1f}" '
        f'stroke="#005288" stroke-width="2"/>'
        f'<text x="{housing_x + housing_w + 10}" y="{coil_y_mid - 4:.1f}" '
        f'font-family="Cabinet Grotesk, Arial, sans-serif" font-size="11" font-weight="700" fill="#006d77">H2O OUT</text>'
        f'<line x1="{housing_x + housing_w + 4}" y1="{coil_y_mid + 4:.1f}" x2="{width - 16}" y2="{coil_y_mid + 4:.1f}" '
        f'stroke="#006d77" stroke-width="2"/>'
        # Helical filament coil
        f'<path d="{coil_path}" fill="none" stroke="{stroke_color}" stroke-width="4.2" '
        f'stroke-linecap="round" stroke-linejoin="round"{dash_attr}/>'
        # Scale bar
        f'<rect x="{bar_x0}" y="{bar_y}" width="{bar_w}" height="8" fill="#d4dbd7"/>'
        # Min marker
        f'<line x1="{bar_x0}" y1="{bar_y - 6}" x2="{bar_x0}" y2="{bar_y + 14}" stroke="#445866" stroke-width="2"/>'
        f'<text x="{bar_x0}" y="{bar_y + 30}" text-anchor="middle" font-family="Cabinet Grotesk, Arial, sans-serif" '
        f'font-size="11" font-weight="700" fill="#445866">Min: {html.escape(min_txt)}</text>'
        # Max marker
        f'<line x1="{bar_x0 + bar_w}" y1="{bar_y - 6}" x2="{bar_x0 + bar_w}" y2="{bar_y + 14}" stroke="#445866" stroke-width="2"/>'
        f'<text x="{bar_x0 + bar_w}" y="{bar_y + 30}" text-anchor="middle" font-family="Cabinet Grotesk, Arial, sans-serif" '
        f'font-size="11" font-weight="700" fill="#445866">Max: {html.escape(max_txt)}</text>'
        # Recommended marker
        f'<line x1="{rec_x:.1f}" y1="{bar_y - 8}" x2="{rec_x:.1f}" y2="{bar_y + 14}" stroke="#006d77" stroke-width="2.2" stroke-dasharray="3 2"/>'
        f'<text x="{rec_x:.1f}" y="{bar_y - 12}" text-anchor="middle" font-family="Cabinet Grotesk, Arial, sans-serif" '
        f'font-size="11" font-weight="700" fill="#006d77">Rec: {html.escape(rec_txt)}</text>'
        # Selected marker
        f'<circle cx="{sel_x:.1f}" cy="{bar_y + 4}" r="6.5" fill="{stroke_color}" stroke="#f7f9f8" stroke-width="2"/>'
        f'<text x="{sel_x:.1f}" y="{bar_y + 30}" text-anchor="middle" font-family="Cabinet Grotesk, Arial, sans-serif" '
        f'font-size="11" font-weight="800" fill="{stroke_color}">Selected: {html.escape(sel_txt)}</text>'
        f'</svg>'
    )


def render_design_parameter_grid(result: Any) -> None:
    """Render a 3-column grid of horizontal range cards for all design parameters."""
    import streamlit as st

    params = getattr(result, "parameters", None) if result is not None else None
    if not params:
        st.markdown(
            '<div class="awg-banner awg-banner-info">No design parameters available.</div>',
            unsafe_allow_html=True,
        )
        return

    cards_html: List[str] = []
    for p in params:
        status = getattr(p, "status", "PENDING")
        meta = status_color_meta(status)
        label = html.escape(str(getattr(p, "label", getattr(p, "key", "Parameter"))))
        cat = html.escape(str(getattr(p, "category", "system")))
        unit = html.escape(str(getattr(p, "unit", "")))
        cur = getattr(p, "current_value", None)
        min_p = getattr(p, "min_permissible", None)
        max_p = getattr(p, "max_permissible", None)
        rec_min = getattr(p, "recommended_min", None)
        rec_max = getattr(p, "recommended_max", None)

        cur_str = f"{float(cur):.2f}" if cur is not None else "—"
        min_str = f"{float(min_p):.2f} {unit}".strip() if min_p is not None else "Pending"
        max_str = f"{float(max_p):.2f} {unit}".strip() if max_p is not None else "Pending"
        if rec_min is not None and rec_max is not None:
            rec_str = f"Recommended: {float(rec_min):.2f} – {float(rec_max):.2f} {unit}".strip()
        else:
            rec_str = "Recommended band: Backend Pending"

        marker_pct = compute_range_marker_pct(cur, min_p, max_p)
        band_left = compute_range_marker_pct(rec_min, min_p, max_p)
        band_right = compute_range_marker_pct(rec_max, min_p, max_p)

        band_html = ""
        if band_left is not None and band_right is not None and band_right > band_left:
            band_html = (
                f'<div class="awg-range-band" style="left:{band_left:.1f}%;width:{band_right - band_left:.1f}%;"></div>'
            )
        marker_html = ""
        if marker_pct is not None:
            marker_html = f'<div class="awg-range-marker" style="left:{marker_pct:.1f}%;"></div>'

        cards_html.append(
            f'<div class="awg-range-card" style="--range-accent:{meta["hex"]};">'
            f'  <div>'
            f'    <div class="awg-range-head">'
            f'      <div>'
            f'        <div class="awg-range-title">{label}</div>'
            f'        <div class="awg-range-cat">{cat}</div>'
            f'      </div>'
            f'      <span class="awg-tier-tag {meta["badge_cls"]}">{html.escape(meta["label"])}</span>'
            f'    </div>'
            f'    <div class="awg-range-value">{cur_str}<span class="awg-range-unit">{unit}</span></div>'
            f'  </div>'
            f'  <div>'
            f'    <div class="awg-range-track">{band_html}{marker_html}</div>'
            f'    <div class="awg-range-bounds"><span>Min: {min_str}</span><span>Max: {max_str}</span></div>'
            f'    <div class="awg-range-rec">{html.escape(rec_str)}</div>'
            f'  </div>'
            f'</div>'
        )

    st.markdown(f'<div class="awg-range-grid">{"".join(cards_html)}</div>', unsafe_allow_html=True)


def render_constraint_validation_panel(validation: Any) -> None:
    """Render DESIGN CONSTRAINT VALIDATION header and constraint law cards."""
    import streamlit as st

    status_label = str(getattr(validation, "status_label", "BACKEND PENDING") if validation is not None else "BACKEND PENDING")
    st.markdown(
        f'<div class="awg-section-header">'
        f'  <h2>DESIGN CONSTRAINT VALIDATION</h2>'
        f'  <span class="awg-section-meta">{html.escape(status_label)}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    if validation is None or not getattr(validation, "available", False):
        msg = str(
            getattr(validation, "message", "Constraint validation backend pending. Live telemetry is displayed without fabricated limits.")
            if validation is not None
            else "Constraint validation backend pending."
        )
        st.markdown(f'<div class="awg-banner awg-banner-info">{html.escape(msg)}</div>', unsafe_allow_html=True)
        return

    checks = getattr(validation, "checks", None) or []
    if not checks:
        st.markdown('<div class="awg-banner awg-banner-info">No constraint checks returned by backend.</div>', unsafe_allow_html=True)
        return

    for chk in checks:
        raw_status = str(getattr(chk, "status", "PENDING")).upper()
        if raw_status in ("PASS", "OK"):
            meta = status_color_meta("OK")
            badge_text = "PASS"
        elif raw_status in ("WARN", "WARNING"):
            meta = status_color_meta("WARN")
            badge_text = "WARN"
        elif raw_status in ("FAIL", "CRITICAL"):
            meta = status_color_meta("CRITICAL")
            badge_text = "FAIL"
        else:
            meta = status_color_meta("PENDING")
            badge_text = raw_status

        title = html.escape(str(getattr(chk, "name", getattr(chk, "key", "Constraint"))))
        detail = html.escape(str(getattr(chk, "message", "")))
        actual = getattr(chk, "actual_value", None)
        limit_expr = getattr(chk, "limit_expression", None)
        summary_parts: List[str] = []
        if actual is not None:
            summary_parts.append(f"Measured: {float(actual):.2f}")
        if limit_expr:
            summary_parts.append(f"Limit: {html.escape(str(limit_expr))}")
        summary_line = " | ".join(summary_parts)

        st.markdown(
            f'<div class="awg-law-card" style="--law-bar:{meta["hex"]};">'
            f'  <div class="awg-law-head">'
            f'    <span class="awg-law-title">{title}</span>'
            f'    <span class="awg-tier-tag {meta["badge_cls"]}">{badge_text}</span>'
            f'  </div>'
            f'  {f"<div class=awg-law-summary>{summary_line}</div>" if summary_line else ""}'
            f'  {f"<div class=awg-law-detail>{detail}</div>" if detail else ""}'
            f'</div>',
            unsafe_allow_html=True,
        )


def render_inner_filament_section(result: Any, context: Optional[Dict[str, Any]] = None) -> None:
    """Render interactive material selector, length slider, cutaway SVG, and equation details."""
    import streamlit as st
    from services.engineering_service import FILAMENT_MATERIALS, update_filament_length
    from utils.session_state import update_filament_length_state

    ctx = dict(context or {})
    mat_ids = list(FILAMENT_MATERIALS.keys())
    current_mat = getattr(result, "material_id", None) if result is not None else None
    if current_mat not in mat_ids and mat_ids:
        current_mat = mat_ids[0]

    selected_mat = st.selectbox(
        "Filament Material Profile (Simulated)",
        options=mat_ids,
        index=mat_ids.index(current_mat) if current_mat in mat_ids else 0,
        format_func=lambda mid: f"{FILAMENT_MATERIALS[mid]['name']} (k={FILAMENT_MATERIALS[mid]['thermal_conductivity_w_mk']} W/m·K)",
        key="eng_filament_material_select",
    )

    if selected_mat != current_mat:
        new_default_len = float(FILAMENT_MATERIALS[selected_mat]["recommended_length_m"])
        update_filament_length_state(new_default_len, material_id=selected_mat)
        ctx["inner_filament_material"] = selected_mat
        ctx["inner_filament_length"] = new_default_len
        result = update_filament_length(new_default_len, ctx)

    status = str(getattr(result, "status", "PENDING") if result is not None else "PENDING")
    meta = status_color_meta(status if getattr(result, "available", False) else "PENDING")
    unit = str(getattr(result, "unit", "m") if result is not None else "m")
    sel_len = getattr(result, "selected_length", None) if result is not None else None
    water_rate = getattr(result, "predicted_water_l_h", None) if result is not None else None
    water_delta = getattr(result, "water_delta_l_h", None) if result is not None else None

    readout_str = f"{float(sel_len):.2f} {unit}" if sel_len is not None else "Pending"
    sub_parts: List[str] = [meta["label"]]
    if water_rate is not None:
        sub_parts.append(f"Predicted Water: {float(water_rate):.3f} L/h")
    if water_delta is not None:
        sub_parts.append(f"Delta vs. Rec: {float(water_delta):+.3f} L/h")

    st.markdown(
        f'<div class="awg-filament-readout" style="--filament-bar:{meta["hex"]};">'
        f'  <div class="awg-filament-readout-label">Active Inner Filament Length</div>'
        f'  <div class="awg-filament-readout-val">{html.escape(readout_str)}</div>'
        f'  <div class="awg-filament-readout-sub">{html.escape(" • ".join(sub_parts))}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    if result is not None and getattr(result, "available", False):
        min_l = float(getattr(result, "min_length", 0.5) or 0.5)
        max_l = float(getattr(result, "max_length", 5.0) or 5.0)
        step_l = float(getattr(result, "step", 0.05) or 0.05)
        cur_l = float(sel_len if sel_len is not None else min_l)
        slider_val = max(min_l, min(max_l, cur_l))

        new_len = st.slider(
            "INNER FILAMENT LENGTH CONTROL",
            min_value=min_l,
            max_value=max_l,
            value=slider_val,
            step=step_l,
            format=f"%.2f {unit}",
            key=f"eng_filament_length_slider_{selected_mat}",
        )
        if abs(new_len - cur_l) > 1e-6:
            update_filament_length_state(float(new_len), material_id=selected_mat)
            ctx["inner_filament_material"] = selected_mat
            ctx["inner_filament_length"] = float(new_len)
            result = update_filament_length(float(new_len), ctx)

    svg_html = build_inner_filament_schematic_svg(result)
    st.markdown(f'<div class="awg-filament-svg-wrap">{svg_html}</div>', unsafe_allow_html=True)

    min_c = _fmt_num(getattr(result, "min_length", None) if result is not None else None, unit)
    sel_c = _fmt_num(getattr(result, "selected_length", None) if result is not None else None, unit)
    rec_c = _fmt_num(getattr(result, "recommended_length", None) if result is not None else None, unit)
    st.markdown(
        f'<div class="awg-filament-callouts">'
        f'  <div class="awg-filament-callout" style="--callout-bar:#445866;">'
        f'    <div class="awg-filament-callout-k">Minimum Permissible</div>'
        f'    <div class="awg-filament-callout-v">{html.escape(min_c)}</div>'
        f'  </div>'
        f'  <div class="awg-filament-callout" style="--callout-bar:{meta["hex"]};">'
        f'    <div class="awg-filament-callout-k">Selected Length</div>'
        f'    <div class="awg-filament-callout-v">{html.escape(sel_c)}</div>'
        f'  </div>'
        f'  <div class="awg-filament-callout" style="--callout-bar:#006d77;">'
        f'    <div class="awg-filament-callout-k">Recommended Optimal</div>'
        f'    <div class="awg-filament-callout-v">{html.escape(rec_c)}</div>'
        f'  </div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    warnings_list = getattr(result, "warnings", None) or [] if result is not None else []
    is_valid = bool(getattr(result, "is_valid_config", False)) if result is not None else False
    if not is_valid or warnings_list:
        warn_text = " ".join(str(w) for w in warnings_list) if warnings_list else "Configuration is outside permissible limits."
        cls = "awg-banner-danger" if not is_valid else "awg-banner-warn"
        st.markdown(f'<div class="awg-banner {cls}">{html.escape(warn_text)}</div>', unsafe_allow_html=True)

    if st.button(
        "Apply Inner Filament Configuration",
        disabled=not is_valid,
        key="eng_apply_filament_btn",
        use_container_width=True,
    ):
        if result is not None and getattr(result, "selected_length", None) is not None:
            update_filament_length_state(float(result.selected_length), material_id=selected_mat)
            st.success(f"Applied {selected_mat} filament length: {float(result.selected_length):.2f} {unit}")

    equations = getattr(result, "equations", None) or [] if result is not None else []
    with st.expander("ENGINEERING EQUATION DETAILS", expanded=False):
        if not equations:
            st.info("No engineering equations available for the current configuration.")
        else:
            eq_cards: List[str] = []
            for eq in equations:
                eq_title = html.escape(str(getattr(eq, "name", getattr(eq, "key", "Equation"))))
                eq_formula = html.escape(str(getattr(eq, "formula", "")))
                eq_val = getattr(eq, "computed_value", None)
                eq_unit = html.escape(str(getattr(eq, "unit", "")))
                eq_desc = html.escape(str(getattr(eq, "description", "")))
                val_str = f"{float(eq_val):.4f} {eq_unit}".strip() if eq_val is not None else "Pending"
                eq_cards.append(
                    f'<div class="awg-eq-card">'
                    f'  <div class="awg-eq-title">{eq_title}</div>'
                    f'  {f"<div class=awg-eq-formula>{eq_formula}</div>" if eq_formula else ""}'
                    f'  <div class="awg-eq-result">Result: {html.escape(val_str)}</div>'
                    f'  {f"<div class=awg-eq-desc>{eq_desc}</div>" if eq_desc else ""}'
                    f'</div>'
                )
            st.markdown(f'<div class="awg-eq-grid">{"".join(eq_cards)}</div>', unsafe_allow_html=True)
