"""Unit and WebSocket API tests for TICKET-010 (Standalone Thermodynamic Sandbox)."""

from __future__ import annotations

import math
import time

import pytest
from fastapi.testclient import TestClient

from src.api import create_app
from src.physics import calc_humidity_ratio
from src.sandbox import (
    DEFAULT_TANK_CAPACITY_L,
    FROST_GUARD_THRESHOLD_C,
    GridTariffScheduler,
    SandboxOverrides,
    StorageAndFiltrationModel,
    ThermodynamicSandbox,
    apply_frost_guard,
    calc_latent_condensation_heat_kw,
    calc_moist_air_enthalpy,
    cfm_to_dry_air_mass_flow_kg_s,
    get_synthetic_profile,
)
from src.schemas import TelemetryPacket


@pytest.mark.parametrize(
    ("temp_c", "omega", "expected_kj_kg"),
    [
        (25.0, 0.0, 25.15),
        (25.0, 0.01189, 55.439775),
        (30.0, 0.020, 81.316),
        (0.0, 0.0038, 9.5038),
    ],
)
def test_calc_moist_air_enthalpy_formula(
    temp_c: float,
    omega: float,
    expected_kj_kg: float,
) -> None:
    """Verify h = 1.006*T + omega*(2501 + 1.86*T) across representative states."""
    result = calc_moist_air_enthalpy(temp_c, omega)
    assert result == pytest.approx(expected_kj_kg, rel=1e-5, abs=1e-4)


@pytest.mark.parametrize(
    ("temp_c", "omega"),
    [
        (math.nan, 0.01),
        (25.0, math.inf),
        (25.0, -0.001),
    ],
)
def test_calc_moist_air_enthalpy_rejects_invalid_inputs(
    temp_c: float,
    omega: float,
) -> None:
    """Reject non-finite temperatures or negative/non-finite humidity ratios."""
    with pytest.raises(ValueError):
        calc_moist_air_enthalpy(temp_c, omega)


def test_latent_condensation_heat_transfer() -> None:
    """Verify Q_latent = m_dot_w * h_fg and mass flow conversion from L/hr."""
    # 1.8 L over 1 hour = 1.8 kg / 3600 s = 0.0005 kg/s
    m_dot_w = 1.8 / 3600.0
    q_kw = calc_latent_condensation_heat_kw(m_dot_w, h_fg_kj_per_kg=2501.0)
    assert q_kw == pytest.approx(m_dot_w * 2501.0, rel=1e-9)

    with pytest.raises(ValueError):
        calc_latent_condensation_heat_kw(-0.001)


def test_cfm_to_dry_air_mass_flow_conversion() -> None:
    """Verify CFM converts to positive dry-air mass flow (kg/s) and rejects negative CFM."""
    m_air = cfm_to_dry_air_mass_flow_kg_s(cfm=100.0, temp_c=25.0, pressure_kpa=101.325)
    assert 0.05 <= m_air <= 0.065
    assert cfm_to_dry_air_mass_flow_kg_s(0.0) == 0.0
    with pytest.raises(ValueError):
        cfm_to_dry_air_mass_flow_kg_s(-10.0)


@pytest.mark.parametrize(
    ("tevp_c", "expected_yield", "expected_defrost"),
    [
        (-1.0, 0.0, True),
        (0.0, 0.0, True),
        (FROST_GUARD_THRESHOLD_C, 0.0, True),
        (0.51, 0.65, False),
        (5.0, 0.65, False),
        (12.0, 0.65, False),
    ],
)
def test_apply_frost_guard_threshold(
    tevp_c: float,
    expected_yield: float,
    expected_defrost: bool,
) -> None:
    """Frost guard must force yield=0.0 and defrost_active=True whenever Tevp <= 0.5 C."""
    gated, defrost = apply_frost_guard(0.65, tevp_c)
    assert gated == pytest.approx(expected_yield)
    assert defrost is expected_defrost


def test_storage_tank_mass_balance_conservation() -> None:
    """Verify exact mass balance conservation across inflow, evaporation, withdrawal, and overflow."""
    model = StorageAndFiltrationModel(
        capacity_l=DEFAULT_TANK_CAPACITY_L,
        initial_level_l=18.5,
        evaporation_rate_l_per_h=0.02,
    )
    start_level = model.tank_level_l
    inflows = [0.6, 0.7, 0.8, 0.5, 0.9]
    withdrawals = [0.0, 0.5, 0.0, 1.0, 0.0]

    total_in = 0.0
    total_evap = 0.0
    total_withdrawn = 0.0
    total_overflow = 0.0

    for inflow, withdrawal in zip(inflows, withdrawals, strict=True):
        state = model.step(
            inflow_l=inflow,
            withdrawal_l=withdrawal,
            pm2_5_ug_m3=25.0,
            nominal_cfm=110.0,
            dt_hours=1.0,
            fault_mode="normal",
        )
        total_in += inflow
        total_evap += state.evaporation_loss_l
        total_withdrawn += state.actual_withdrawal_l
        total_overflow += state.overflow_l
        assert 0.0 <= state.tank_level_l <= DEFAULT_TANK_CAPACITY_L

    expected_end = start_level + total_in - total_evap - total_withdrawn - total_overflow
    assert model.tank_level_l == pytest.approx(expected_end, abs=1e-12)
    assert total_overflow > 0.0


def test_storage_water_quality_and_filter_degradation() -> None:
    """Verify TDS mineralization range, UV status, and faster filter wear under high PM2.5."""
    clean_model = StorageAndFiltrationModel()
    dusty_model = StorageAndFiltrationModel()

    for _ in range(12):
        clean_state = clean_model.step(
            inflow_l=0.6,
            pm2_5_ug_m3=12.0,
            nominal_cfm=110.0,
            dt_hours=1.0,
        )
        dusty_state = dusty_model.step(
            inflow_l=0.6,
            pm2_5_ug_m3=180.0,
            nominal_cfm=110.0,
            dt_hours=1.0,
        )

    assert 45.0 <= clean_state.tds_ppm <= 85.0
    assert clean_state.uv_sterilization_ok is True
    assert clean_state.uv_intensity_mw_cm2 >= 30.0
    assert dusty_state.filter_health_pct < clean_state.filter_health_pct

    dusty_model.replace_filter()
    assert dusty_model.filter_health_pct == pytest.approx(100.0)


def test_filter_clogging_fault_reduces_airflow_and_yield() -> None:
    """filter_clogging fault mode must progressively drop effective CFM and water yield."""
    sandbox = ThermodynamicSandbox(scenario="coastal_humid")
    sandbox.apply_overrides(SandboxOverrides(Tamb=30.0, RH=80.0, Tevp=12.0, CFM=120.0))
    baseline_tick = sandbox.step(dt_hours=1.0)

    sandbox.set_fault_mode("filter_clogging")
    cfms: list[float] = []
    yields: list[float] = []
    for _ in range(8):
        tick = sandbox.step(dt_hours=1.0)
        cfms.append(tick.effective_cfm)
        yields.append(tick.yield_l)

    assert cfms[-1] < cfms[0] < baseline_tick.effective_cfm
    assert yields[-1] < yields[0] < baseline_tick.yield_l


def test_synthetic_climate_profiles_and_tou_solar_tariff() -> None:
    """Verify all 3 24h synthetic profiles and ToU + Solar PV net grid cost calculation."""
    coastal = get_synthetic_profile("coastal_humid")
    arid = get_synthetic_profile("arid_desert")
    monsoon = get_synthetic_profile("tropical_monsoon")

    assert len(coastal) == 24
    assert len(arid) == 24
    assert len(monsoon) == 24

    mean_rh_monsoon = sum(row["Relative_Humidity"] for row in monsoon) / 24.0
    mean_rh_arid = sum(row["Relative_Humidity"] for row in arid) / 24.0
    mean_pm_arid = sum(row["PM2_5"] for row in arid) / 24.0
    mean_pm_monsoon = sum(row["PM2_5"] for row in monsoon) / 24.0
    assert mean_rh_monsoon > mean_rh_arid
    assert mean_pm_arid > mean_pm_monsoon

    scheduler = GridTariffScheduler()
    off_peak_no_sun = scheduler.calculate_tick_cost(
        hour=2,
        gross_energy_kwh=0.40,
        solar_radiation_w_m2=0.0,
        yield_l=0.50,
    )
    peak_no_sun = scheduler.calculate_tick_cost(
        hour=19,
        gross_energy_kwh=0.40,
        solar_radiation_w_m2=0.0,
        yield_l=0.50,
    )
    midday_with_sun = scheduler.calculate_tick_cost(
        hour=12,
        gross_energy_kwh=0.40,
        solar_radiation_w_m2=850.0,
        yield_l=0.50,
    )
    dry_tick = scheduler.calculate_tick_cost(
        hour=12,
        gross_energy_kwh=0.20,
        solar_radiation_w_m2=0.0,
        yield_l=0.0,
    )

    assert off_peak_no_sun.tariff_band == "off_peak"
    assert peak_no_sun.tariff_band == "peak"
    assert peak_no_sun.tariff_rate_inr_per_kwh > off_peak_no_sun.tariff_rate_inr_per_kwh
    assert peak_no_sun.net_cost_per_litre_inr > off_peak_no_sun.net_cost_per_litre_inr
    assert midday_with_sun.solar_pv_offset_kwh > 0.0
    assert midday_with_sun.net_grid_energy_kwh < 0.40
    assert dry_tick.net_cost_per_litre_inr is None


def test_sandbox_frost_guard_and_telemetry_packet_conversion() -> None:
    """Verify sandbox step enforces frost guard at Tevp <= 0.5 C and emits valid TelemetryPacket."""
    sandbox = ThermodynamicSandbox(scenario="coastal_humid")
    sandbox.apply_overrides(SandboxOverrides(Tamb=30.0, RH=80.0, Tevp=0.5))
    tick = sandbox.step(dt_hours=1.0)

    assert tick.defrost_active is True
    assert tick.yield_l == 0.0
    assert tick.condensation_active is False
    assert tick.net_cost_per_litre_inr is None

    expected_omega_amb = calc_humidity_ratio(tick.Ambient_Temp, tick.Relative_Humidity, tick.Absolute_Pressure)
    assert tick.omega_amb_g_kg == pytest.approx(expected_omega_amb * 1000.0, rel=1e-4)

    packet = sandbox.to_telemetry_packet(tick)
    assert isinstance(packet, TelemetryPacket)
    assert packet.to_feature_array().shape == (13,)


def test_fastapi_websocket_5hz_streaming_and_live_overrides() -> None:
    """Verify FastAPI /health, /ws/telemetry at 5 Hz, and live JSON override payloads."""
    app = create_app()
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    with client.websocket_connect("/ws/telemetry?rate_hz=5") as ws:
        t0 = time.perf_counter()
        ticks = [ws.receive_json() for _ in range(5)]
        elapsed = time.perf_counter() - t0

        assert len(ticks) == 5
        assert [t["tick"] for t in ticks] == [1, 2, 3, 4, 5]
        assert 0.4 <= elapsed <= 3.0

        # Send live override payload mid-stream
        ws.send_json({"Tamb": 35.0, "RH": 85.0, "CFM": 130.0, "fault_mode": "filter_clogging"})

        updated_tick = None
        for _ in range(6):
            candidate = ws.receive_json()
            if candidate["fault_mode"] == "filter_clogging" and abs(candidate["Ambient_Temp"] - 35.0) < 1e-3:
                updated_tick = candidate
                break

        assert updated_tick is not None
        assert updated_tick["Relative_Humidity"] == pytest.approx(85.0)
        assert updated_tick["nominal_cfm"] == pytest.approx(130.0)

        # Trigger Frost Guard via live WebSocket payload
        ws.send_json({"Tevp": 0.4})
        frost_tick = None
        for _ in range(6):
            candidate = ws.receive_json()
            if candidate["defrost_active"] is True:
                frost_tick = candidate
                break

        assert frost_tick is not None
        assert frost_tick["yield_l"] == 0.0
        assert frost_tick["condensation_active"] is False

    # Reject out-of-range rate_hz (allowed: 1-10 Hz)
    with pytest.raises(Exception):
        with client.websocket_connect("/ws/telemetry?rate_hz=15"):
            pass
