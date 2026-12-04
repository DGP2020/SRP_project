"""Decoupled FastAPI + WebSocket simulation API for the AWG Thermodynamic Sandbox."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

from fastapi import FastAPI, Query, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field

from src.sandbox import (
    SandboxFaultMode,
    SandboxOverrides,
    ScenarioName,
    ThermodynamicSandbox,
)


class OverrideRequest(BaseModel):
    """REST / WebSocket override and maintenance action payload."""

    Tamb: float | None = Field(default=None, ge=-10.0, le=60.0)
    RH: float | None = Field(default=None, ge=1.0, le=100.0)
    PM2_5: float | None = Field(default=None, ge=0.0, le=1000.0)
    CFM: float | None = Field(default=None, ge=0.0, le=500.0)
    Tevp: float | None = Field(default=None, ge=-10.0, le=45.0)
    Tcold: float | None = Field(default=None, ge=-15.0, le=45.0)
    fault_mode: SandboxFaultMode | None = None
    scenario: ScenarioName | None = None
    clear_overrides: bool = False
    reset: bool = False
    clean_heatsink: bool = False
    replace_filter: bool = False
    drain_tank: bool = False


def _apply_override_request(sandbox: ThermodynamicSandbox, req: OverrideRequest) -> None:
    """Apply maintenance actions and override fields onto a sandbox instance."""
    if req.reset:
        sandbox.reset()
        return
    if req.clear_overrides:
        sandbox.clear_overrides()
    if req.clean_heatsink:
        sandbox.clean_heatsink()
    if req.replace_filter:
        sandbox.replace_filter()
    if req.drain_tank:
        sandbox.drain_tank()

    overrides = SandboxOverrides(
        Tamb=req.Tamb,
        RH=req.RH,
        PM2_5=req.PM2_5,
        CFM=req.CFM,
        Tevp=req.Tevp,
        Tcold=req.Tcold,
        fault_mode=req.fault_mode,
        scenario=req.scenario,
    )
    sandbox.apply_overrides(overrides)


def create_app(sandbox: ThermodynamicSandbox | None = None) -> FastAPI:
    """Build a FastAPI application serving REST controls and 1-10 Hz WebSocket telemetry."""
    api = FastAPI(
        title="Hybrid SIL AWG Thermodynamic Sandbox API",
        version="0.1.0",
        description="Decoupled 1-10 Hz WebSocket simulation stream and live override controller.",
    )
    engine = sandbox if sandbox is not None else ThermodynamicSandbox()
    api.state.sandbox = engine

    @api.get("/health")
    def get_health() -> dict[str, Any]:
        return {
            "status": "ok",
            "scenario": engine.scenario,
            "fault_mode": engine.fault_mode,
            "tick": engine.tick,
        }

    @api.get("/state")
    def get_state() -> dict[str, Any]:
        payload = engine.preview(dt_hours=1.0)
        return payload.model_dump(mode="json")

    @api.post("/overrides")
    def post_overrides(req: OverrideRequest) -> dict[str, Any]:
        _apply_override_request(engine, req)
        return {
            "status": "applied",
            "scenario": engine.scenario,
            "fault_mode": engine.fault_mode,
            "tick": engine.tick,
        }

    @api.websocket("/ws/telemetry")
    async def ws_telemetry(
        websocket: WebSocket,
        rate_hz: float = Query(default=5.0, ge=1.0, le=10.0),
        dt_hours: float = Query(default=1.0, gt=0.0, le=24.0),
    ) -> None:
        await websocket.accept()
        period_s = 1.0 / float(rate_hz)
        stop_event = asyncio.Event()

        async def _receive_overrides() -> None:
            try:
                while not stop_event.is_set():
                    raw_msg = await websocket.receive_text()
                    data = json.loads(raw_msg)
                    req = OverrideRequest(**data)
                    _apply_override_request(engine, req)
            except WebSocketDisconnect:
                stop_event.set()
            except Exception:
                stop_event.set()

        reader_task = asyncio.create_task(_receive_overrides())
        try:
            while not stop_event.is_set():
                t0 = time.perf_counter()
                payload = engine.step(dt_hours=dt_hours)
                await websocket.send_json(payload.model_dump(mode="json"))
                elapsed = time.perf_counter() - t0
                sleep_s = max(0.0, period_s - elapsed)
                if sleep_s > 0.0:
                    await asyncio.sleep(sleep_s)
        except WebSocketDisconnect:
            pass
        finally:
            stop_event.set()
            reader_task.cancel()
            try:
                await reader_task
            except BaseException:
                pass

    return api


app = create_app()
