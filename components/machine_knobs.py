"""Bidirectional custom rotary knob control component for the 4 AWG machine parameters."""

from pathlib import Path
from typing import Any, Dict, List
import streamlit as st
import streamlit.components.v1 as components

from utils.config import MACHINE_PARAMETERS
from utils.session_state import update_machine_params


_FRONTEND_DIR = Path(__file__).resolve().parent / "knob_frontend"
_rotary_knob_component = components.declare_component(
    "awg_rotary_knobs",
    path=str(_FRONTEND_DIR),
)


def render_machine_knob_panel(
    machine_params: Dict[str, float],
    machine_bounds: Dict[str, Dict[str, Any]],
) -> Dict[str, float]:
    """
    Render four interactive industrial rotary knobs for Tevp, Thot, Tcold, and Th,TEC.
    Syncs changes directly into st.session_state['machine_params'].
    """
    knob_payload: List[Dict[str, Any]] = []
    for key in ("Tevp", "Thot", "Tcold", "Th_TEC"):
        meta = MACHINE_PARAMETERS[key]
        bounds = machine_bounds.get(key, {})
        knob_payload.append({
            "key": key,
            "label": meta["label"],
            "variable": meta["variable"],
            "unit": meta["unit"],
            "min": float(bounds.get("min", meta["min"])),
            "max": float(bounds.get("max", meta["max"])),
            "default": float(bounds.get("default", meta["default"])),
            "step": float(bounds.get("step", meta["step"])),
            "color": meta["color"],
            "glow": meta["glow"],
        })

    sync_ver = int(st.session_state.get("knob_sync_version", 0))
    returned = _rotary_knob_component(
        knobs=knob_payload,
        values={k: float(machine_params[k]) for k in ("Tevp", "Thot", "Tcold", "Th_TEC")},
        key=f"awg_rotary_knob_widget_{sync_ver}",
        default=None,
    )

    if isinstance(returned, dict):
        changed = any(
            abs(float(returned.get(k, machine_params[k])) - float(machine_params[k])) > 1e-4
            for k in ("Tevp", "Thot", "Tcold", "Th_TEC")
        )
        if changed:
            update_machine_params(returned, bump_knob_version=False)
            return st.session_state["machine_params"]

    return machine_params
