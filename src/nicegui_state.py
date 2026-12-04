"""Framework-agnostic reactive session controller for the NiceGUI AWG Digital Twin UI."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from src.db import TwinDatabase
from src.diagnostics import DiagnosticsEngine
from src.economics import run_kerala_seasonal_simulation, summarize_seasonal_comparison
from src.ml_engine import HybridPredictor
from src.optimizer import SetpointOptimizer
from src.sandbox import (
    SandboxFaultMode,
    SandboxOverrides,
    SandboxTickPayload,
    ScenarioName,
    ThermodynamicSandbox,
)

MODEL_PATH = Path("models/xgb_water_yield.json")
METADATA_PATH = Path("models/scaler_metadata.json")
CLIMATE_CSV_PATH = Path("data/processed/kollam_12month_climate.csv")

SCENARIO_LABELS: dict[str, ScenarioName] = {
    "Coastal Humid": "coastal_humid",
    "Arid Desert": "arid_desert",
    "Tropical Monsoon": "tropical_monsoon",
    "Live Open-Meteo": "live_open_meteo",
}

FAULT_LABELS: dict[str, SandboxFaultMode] = {
    "Normal": "normal",
    "Heatsink Fouling": "heatsink_fouling",
    "TEC Degradation": "tec_degradation",
    "Filter Clogging": "filter_clogging",
}


def resolve_db_path(explicit: Path | None = None) -> Path:
    """Resolve the SQLite persistence path from explicit argument or AWG_DB_PATH env var."""
    if explicit is not None:
        return explicit
    return Path(os.environ.get("AWG_DB_PATH", "data/processed/twin_state.db"))


@lru_cache(maxsize=1)
def get_predictor() -> HybridPredictor:
    """Load and cache the XGBoost + SHAP hybrid predictor once per process."""
    return HybridPredictor(MODEL_PATH, METADATA_PATH)


@lru_cache(maxsize=1)
def get_optimizer() -> SetpointOptimizer:
    """Load and cache the prescriptive setpoint optimizer once per process."""
    return SetpointOptimizer(predictor=get_predictor(), thermal_limit_c=65.0)


@lru_cache(maxsize=1)
def get_seasonal_summary() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run and cache the 12-month Kollam Kerala seasonal simulation."""
    predictor = get_predictor()
    rows = run_kerala_seasonal_simulation(
        predictor=predictor,
        climate_csv_path=CLIMATE_CSV_PATH,
        tariff_category="domestic",
        regime="nominal",
        operating_hours_per_day=24.0,
    )
    summary = summarize_seasonal_comparison(rows)
    return [row.model_dump() for row in rows], summary


class DigitalTwinSession:
    """Per-client reactive session state wrapping sandbox, ML, diagnostics, and optimizer."""

    def __init__(
        self,
        db_path: Path | None = None,
        sandbox: ThermodynamicSandbox | None = None,
        max_history: int = 120,
    ) -> None:
        self.db_path = resolve_db_path(db_path)
        self.max_history = max_history
        self.predictor = get_predictor()
        self.optimizer = get_optimizer()
        self.sandbox = sandbox if sandbox is not None else ThermodynamicSandbox(scenario="coastal_humid")
        self.diagnostics = DiagnosticsEngine()

        self.scenario_label: str = "Coastal Humid"
        self.fault_label: str = "Normal"
        self.auto_control: bool = False
        self.is_playing: bool = False
        self.tick_hz: float = 1.0

        self.slider_tamb: float = 30.0
        self.slider_rh: float = 75.0
        self.slider_tevp: float = 12.0
        self.slider_pm25: float = 35.0
        self.slider_cfm: float = 120.0
        self._sync_sliders_to_baseline()

        self.history: list[SandboxTickPayload] = []
        self.last_setpoint: Any | None = None

        initial_tick = self.sandbox.step(dt_hours=1.0)
        pred, diag = self._persist_tick(initial_tick, setpoint=None)
        self.history.append(initial_tick)
        self.current_state: SandboxTickPayload = initial_tick
        self.last_prediction: Any = pred
        self.last_diagnostic: Any = diag

    def _sync_sliders_to_baseline(self) -> None:
        base = self.sandbox.get_current_baseline_conditions()
        self.slider_tamb = float(min(50.0, max(0.0, base["Tamb"])))
        self.slider_rh = float(min(100.0, max(5.0, base["RH"])))
        self.slider_tevp = float(min(40.0, max(-5.0, base["Tevp"])))
        self.slider_pm25 = float(min(300.0, max(0.0, base["PM2_5"])))
        self.slider_cfm = float(min(250.0, max(20.0, base["CFM"])))

    def _persist_tick(
        self,
        payload: SandboxTickPayload,
        setpoint: Any | None = None,
    ) -> tuple[Any, Any]:
        packet = self.sandbox.to_telemetry_packet(payload)
        prediction = self.predictor.predict(packet, include_shap=True)
        report = self.diagnostics.evaluate(packet, prediction)
        with TwinDatabase(self.db_path, max_rows=5000) as db:
            db.insert_telemetry(packet)
            db.insert_prediction(packet.timestamp, prediction)
            db.insert_diagnostic(packet.timestamp, report)
            if setpoint is not None:
                db.insert_control_action(packet.timestamp, setpoint)
        return prediction, report

    def _apply_current_controls(self) -> None:
        self.sandbox.apply_overrides(
            SandboxOverrides(
                Tamb=self.slider_tamb,
                RH=self.slider_rh,
                Tevp=self.slider_tevp,
                PM2_5=self.slider_pm25,
                CFM=self.slider_cfm,
                fault_mode=FAULT_LABELS[self.fault_label],
            )
        )
        if self.auto_control:
            preview_for_opt = self.sandbox.preview(dt_hours=1.0)
            opt_packet = self.sandbox.to_telemetry_packet(preview_for_opt)
            self.last_setpoint = self.optimizer.optimize(
                opt_packet,
                fouling_offset=self.sandbox.fouling_offset,
            )
            self.sandbox.apply_overrides(
                SandboxOverrides(
                    Tevp=self.last_setpoint.recommended_tevp,
                    Tcold=self.last_setpoint.recommended_tcold,
                )
            )

    def refresh_preview(self) -> SandboxTickPayload:
        """Apply current overrides/auto-control and compute live preview without advancing tick."""
        self._apply_current_controls()
        state = self.sandbox.preview(dt_hours=1.0)
        packet = self.sandbox.to_telemetry_packet(state)
        self.current_state = state
        self.last_prediction = self.predictor.predict(packet, include_shap=True)
        return state

    def change_scenario(self, label: str) -> SandboxTickPayload:
        """Switch climate scenario preset, clear overrides, and sync sliders to baseline."""
        if label not in SCENARIO_LABELS:
            raise ValueError(f"Unknown scenario label: {label}")
        self.scenario_label = label
        self.sandbox.set_scenario(SCENARIO_LABELS[label], reset_cursor=True)
        self.sandbox.clear_overrides()
        self._sync_sliders_to_baseline()
        return self.refresh_preview()

    def update_overrides(
        self,
        *,
        tamb: float | None = None,
        rh: float | None = None,
        tevp: float | None = None,
        pm25: float | None = None,
        cfm: float | None = None,
        fault_label: str | None = None,
    ) -> SandboxTickPayload:
        """Update one or more environmental/coil overrides or fault mode and refresh preview."""
        if tamb is not None:
            self.slider_tamb = float(tamb)
        if rh is not None:
            self.slider_rh = float(rh)
        if tevp is not None:
            self.slider_tevp = float(tevp)
        if pm25 is not None:
            self.slider_pm25 = float(pm25)
        if cfm is not None:
            self.slider_cfm = float(cfm)
        if fault_label is not None:
            if fault_label not in FAULT_LABELS:
                raise ValueError(f"Unknown fault label: {fault_label}")
            self.fault_label = fault_label
        return self.refresh_preview()

    def set_auto_control(self, enabled: bool) -> SandboxTickPayload:
        """Toggle prescriptive Twin Auto-Control and recompute optimal setpoints when enabled."""
        self.auto_control = bool(enabled)
        return self.refresh_preview()

    def step_once(self, dt_hours: float = 1.0) -> SandboxTickPayload:
        """Advance simulation by one tick, append to history, and persist to SQLite."""
        self._apply_current_controls()
        state = self.sandbox.step(dt_hours=dt_hours)
        self.history.append(state)
        if len(self.history) > self.max_history:
            del self.history[: -self.max_history]
        pred, diag = self._persist_tick(
            state,
            setpoint=self.last_setpoint if self.auto_control else None,
        )
        self.current_state = state
        self.last_prediction = pred
        self.last_diagnostic = diag
        return state

    def clean_heatsink(self) -> SandboxTickPayload:
        """Clear heatsink fouling and reset diagnostic residual buffer."""
        self.sandbox.clean_heatsink()
        self.diagnostics.reset()
        return self.refresh_preview()

    def replace_filter(self) -> SandboxTickPayload:
        """Restore intake PM2.5 filter health to 100%."""
        self.sandbox.replace_filter()
        return self.refresh_preview()

    def drain_tank(self) -> SandboxTickPayload:
        """Drain storage tank level back to 0 L."""
        self.sandbox.drain_tank()
        return self.refresh_preview()

    def reset(self) -> SandboxTickPayload:
        """Reset sandbox state, diagnostics, history buffer, and setpoint."""
        self.is_playing = False
        self.sandbox.reset()
        self.diagnostics.reset()
        self.history = []
        self.last_setpoint = None
        self._sync_sliders_to_baseline()
        return self.refresh_preview()

    def status_badge(self) -> tuple[str, str]:
        """Return (severity_key, human_label) for the top status indicator."""
        state = self.current_state
        diag = self.last_diagnostic
        if state.defrost_active:
            return "info", "Defrost Guard"
        if diag.is_anomaly or diag.maintenance_alert or state.Th_TEC > 75.0:
            return "crit", "Attention Required"
        if not state.condensation_active:
            return "warn", "Dry Coil"
        return "ok", "Condensing Nominal"
