"""Full-system closed-loop SIL end-to-end integration tests and latency benchmarks."""

from __future__ import annotations

import gc
import json
import math
import time
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import httpx
import numpy as np
import pandas as pd
import pytest

from src.db import TwinDatabase
from src.diagnostics import DiagnosticsEngine, ResidualAnomalyDetector
from src.economics import (
    calculate_economic_report,
    run_kerala_seasonal_simulation,
    summarize_seasonal_comparison,
)
from src.ml_engine import (
    HybridPredictor,
    apply_hybrid_gate_batch,
    normalize_dataframe_columns,
)
from src.optimizer import SetpointOptimizer
from src.schemas import CANONICAL_FEATURES, DiagnosticReport, TelemetryPacket, TwinPrediction
from src.simulator import VirtualAWGPlant
from src.weather_client import OpenMeteoClient

_MODEL_PATH = Path("models/xgb_water_yield.json")
_METADATA_PATH = Path("models/scaler_metadata.json")
_BENCHMARK_PATH = Path("models/benchmark_report.json")
_RAW_CSV_PATH = Path("data/raw/awg_historical.csv")
_STREAM_PATH = Path("data/processed/test_stream.parquet")
_CLIMATE_CSV_PATH = Path("data/processed/kollam_12month_climate.csv")
_WEATHER_CACHE_PATH = Path("data/processed/open_meteo_cache.json")


def _row_to_packet(row: pd.Series) -> TelemetryPacket:
    """Convert a Parquet/DataFrame row into a validated TelemetryPacket."""
    ts_val = row["timestamp"]
    ts = ts_val.to_pydatetime() if hasattr(ts_val, "to_pydatetime") else datetime.fromisoformat(str(ts_val))
    kwargs: dict[str, object] = {}
    for feat in CANONICAL_FEATURES:
        kwargs[feat] = int(row[feat]) if feat in ("Month", "Day") else float(row[feat])
    return TelemetryPacket(
        timestamp=ts,
        **kwargs,  # type: ignore[arg-type]
        actual_yield_l=float(row["Actual_Yield_L"]) if "Actual_Yield_L" in row and pd.notna(row["Actual_Yield_L"]) else None,
        fault_mode="normal",
    )


@pytest.fixture(scope="module")
def real_predictor() -> HybridPredictor:
    """Load and warm up the real HybridPredictor (including SHAP TreeExplainer) once per module."""
    predictor = HybridPredictor(_MODEL_PATH, _METADATA_PATH)
    df = pd.read_parquet(_STREAM_PATH)
    warmup_pkt = _row_to_packet(df.iloc[0])
    predictor.predict(warmup_pkt, include_shap=True)
    return predictor


def test_closed_loop_sil_normal_fouling_optimization_and_recovery(
    tmp_path: Path,
    real_predictor: HybridPredictor,
) -> None:
    """Verify 50 normal -> 20 fouling -> anomaly -> optimize/actuate -> cleaning/recovery E2E in SQLite WAL."""
    db_path = tmp_path / "twin_closed_loop.sqlite"
    predictor = real_predictor
    diagnostics = DiagnosticsEngine()
    optimizer = SetpointOptimizer(predictor=predictor, thermal_limit_c=65.0, lambda_thermal=10.0)
    plant = VirtualAWGPlant(
        stream_path=_STREAM_PATH,
        fault_mode="normal",
        seed=42,
        fouling_rate_c_per_tick=0.8,
    )

    normal_healths: list[float] = []
    fouling_healths: list[float] = []
    fouling_reports: list[DiagnosticReport] = []
    recovery_healths: list[float] = []

    with TwinDatabase(db_path) as db:
        assert db.get_journal_mode().lower() == "wal"

        # Phase 1: 50 normal ticks
        for _ in range(50):
            packet = plant.step()
            prediction = predictor.predict(packet, include_shap=True)
            report = diagnostics.evaluate(packet, prediction)

            assert isinstance(prediction, TwinPrediction)
            assert len(prediction.shap_top_features) == 5
            assert set(prediction.shap_top_features.keys()).issubset(set(CANONICAL_FEATURES))

            db.insert_telemetry(packet)
            db.insert_prediction(packet.timestamp, prediction)
            db.insert_diagnostic(packet.timestamp, report)
            normal_healths.append(report.health_index)

        normal_mean_health = float(np.mean(normal_healths))
        assert min(normal_healths) >= 75.0
        assert normal_mean_health >= 85.0

        # Phase 2: 20 heatsink_fouling ticks
        plant.set_fault_mode("heatsink_fouling")
        last_fouled_packet: TelemetryPacket | None = None
        for _ in range(20):
            packet = plant.step()
            prediction = predictor.predict(packet, include_shap=True)
            report = diagnostics.evaluate(packet, prediction)

            db.insert_telemetry(packet)
            db.insert_prediction(packet.timestamp, prediction)
            db.insert_diagnostic(packet.timestamp, report)
            fouling_healths.append(report.health_index)
            fouling_reports.append(report)
            last_fouled_packet = packet

        assert last_fouled_packet is not None
        assert plant.fouling_offset == pytest.approx(20 * 0.8)
        assert any(rep.is_anomaly for rep in fouling_reports)
        assert min(fouling_healths) < normal_mean_health - 20.0
        assert fouling_healths[-1] < normal_mean_health - 15.0

        # Phase 3: Closed-loop optimization and setpoint actuation
        setpoint = optimizer.optimize(last_fouled_packet, fouling_offset=plant.fouling_offset)
        db.insert_control_action(last_fouled_packet.timestamp, setpoint)

        assert setpoint.optimization_converged is True
        assert setpoint.expected_kwh_per_l <= setpoint.baseline_kwh_per_l
        assert 0.0 <= setpoint.recommended_tcold <= setpoint.recommended_tevp
        assert setpoint.recommended_tevp <= last_fouled_packet.Dew_Point_Temp - 0.5 + 1e-6

        plant.apply_setpoint(setpoint)
        actuated_packet = plant.step()
        actuated_pred = predictor.predict(actuated_packet, include_shap=True)
        actuated_diag = diagnostics.evaluate(actuated_packet, actuated_pred)
        db.insert_telemetry(actuated_packet)
        db.insert_prediction(actuated_packet.timestamp, actuated_pred)
        db.insert_diagnostic(actuated_packet.timestamp, actuated_diag)

        assert actuated_packet.Tevp == pytest.approx(setpoint.recommended_tevp, abs=1.0)
        assert actuated_packet.Tcold == pytest.approx(setpoint.recommended_tcold, abs=1.0)

        # Phase 4: Maintenance cleaning & recovery (15 ticks)
        plant.clean_heatsink()
        plant.set_fault_mode("normal")
        plant.clear_setpoint()
        assert plant.fouling_offset == 0.0
        assert plant.fault_mode == "normal"

        for _ in range(15):
            packet = plant.step()
            prediction = predictor.predict(packet, include_shap=True)
            report = diagnostics.evaluate(packet, prediction)

            db.insert_telemetry(packet)
            db.insert_prediction(packet.timestamp, prediction)
            db.insert_diagnostic(packet.timestamp, report)
            recovery_healths.append(report.health_index)

        assert recovery_healths[-1] > fouling_healths[-1] + 15.0
        assert recovery_healths[-1] >= 80.0

        # Phase 5: Persistence integrity across all 4 SQLite WAL tables
        assert db.count_rows("telemetry_log") == 86
        assert db.count_rows("predictions_log") == 86
        assert db.count_rows("diagnostics_log") == 86
        assert db.count_rows("control_actions") == 1

        recent_preds = db.fetch_predictions(limit=5)
        assert len(recent_preds) == 5
        assert len(recent_preds[0]["shap_top_features"]) == 5

        actions = db.fetch_control_actions()
        assert len(actions) == 1
        assert actions[0]["optimization_converged"] is True
        assert actions[0]["expected_kwh_per_l"] <= actions[0]["baseline_kwh_per_l"]


def test_weather_driven_thermal_runaway_and_diagnostics_e2e(
    tmp_path: Path,
    real_predictor: HybridPredictor,
) -> None:
    """Verify offline Open-Meteo fallback -> VirtualAWGPlant -> thermal runaway (>75C) -> clean recovery."""
    client = OpenMeteoClient(cache_path=_WEATHER_CACHE_PATH)
    with patch("httpx.Client", side_effect=httpx.ConnectError("simulated offline network")):
        weather_records = client.fetch_hourly_forecast()
    assert len(weather_records) == 24

    predictor = real_predictor
    diagnostics = DiagnosticsEngine(
        anomaly_detector=ResidualAnomalyDetector(min_baseline_samples=8, min_std=0.025)
    )
    optimizer = SetpointOptimizer(predictor=predictor, thermal_limit_c=65.0)
    plant = VirtualAWGPlant(
        stream_path=None,
        weather_records=weather_records,
        fault_mode="normal",
        seed=42,
        fouling_rate_c_per_tick=2.2,
    )

    with TwinDatabase(tmp_path / "weather_runaway.sqlite") as db:
        # 15 normal weather-driven ticks remain healthy with zero anomalies
        for _ in range(15):
            pkt = plant.step()
            pred = predictor.predict(pkt, include_shap=True)
            rep = diagnostics.evaluate(pkt, pred)
            assert rep.is_anomaly is False
            assert rep.health_index > 90.0
            db.insert_telemetry(pkt)
            db.insert_prediction(pkt.timestamp, pred)
            db.insert_diagnostic(pkt.timestamp, rep)

        # 20 accelerated fouling ticks trigger Th_TEC > 75.0 thermal runaway
        plant.set_fault_mode("heatsink_fouling")
        runaway_triggered = False
        fouled_healths: list[float] = []
        for _ in range(20):
            pkt = plant.step()
            pred = predictor.predict(pkt, include_shap=True)
            rep = diagnostics.evaluate(pkt, pred)
            fouled_healths.append(rep.health_index)
            if rep.is_anomaly and pkt.Th_TEC > 75.0 and "thermal runaway" in rep.anomaly_reason.lower():
                runaway_triggered = True
            db.insert_telemetry(pkt)
            db.insert_prediction(pkt.timestamp, pred)
            db.insert_diagnostic(pkt.timestamp, rep)

        assert runaway_triggered is True
        assert fouled_healths[-1] < 50.0

        # Maintenance cleaning restores safe operating envelope for optimizer + actuation
        plant.clean_heatsink()
        assert plant.fouling_offset == 0.0
        clean_pkt = plant.step()
        setpoint = optimizer.optimize(clean_pkt, fouling_offset=plant.fouling_offset)
        assert setpoint.optimization_converged is True
        assert setpoint.expected_kwh_per_l <= setpoint.baseline_kwh_per_l
        plant.apply_setpoint(setpoint)
        next_pkt = plant.step()
        assert next_pkt.Th_TEC <= 65.0
        assert next_pkt.Tevp == pytest.approx(setpoint.recommended_tevp, abs=1.0)
        db.insert_control_action(clean_pkt.timestamp, setpoint)
        assert db.count_rows("control_actions") == 1


def test_economics_and_kerala_seasonal_e2e(real_predictor: HybridPredictor) -> None:
    """Verify Open-Meteo cache -> VirtualAWGPlant -> KSEB economic report -> 12-month Kollam simulation."""
    client = OpenMeteoClient(cache_path=_WEATHER_CACHE_PATH)
    weather_records = client.load_cache()
    plant = VirtualAWGPlant(stream_path=None, weather_records=weather_records, seed=42)
    predictor = real_predictor

    pkt = plant.step()
    pred = predictor.predict(pkt, include_shap=True)
    assert pred.condensation_active is True
    assert pred.predicted_yield_l > 0.0

    daily_yield = pred.predicted_yield_l * 24.0
    daily_energy = pred.estimated_energy_kwh * 24.0
    dom_report = calculate_economic_report(
        yield_l=daily_yield,
        energy_kwh=daily_energy,
        tariff_category="domestic",
        monthly_kwh=daily_energy * 30.0,
    )
    com_report = calculate_economic_report(
        yield_l=daily_yield,
        energy_kwh=daily_energy,
        tariff_category="commercial",
        monthly_kwh=daily_energy * 30.0,
    )

    assert dom_report.litres_per_kwh > 0.0
    assert dom_report.cost_per_litre_inr is not None
    assert com_report.cost_per_litre_inr is not None
    assert dom_report.is_cheaper_than_bottled is True
    assert dom_report.cost_per_litre_inr < com_report.cost_per_litre_inr

    seasonal_rows = run_kerala_seasonal_simulation(
        predictor=predictor,
        climate_csv_path=_CLIMATE_CSV_PATH,
        tariff_category="domestic",
        regime="nominal",
        operating_hours_per_day=24.0,
    )
    assert len(seasonal_rows) == 12
    summary = summarize_seasonal_comparison(seasonal_rows)
    assert summary["ood_months"] == []
    assert summary["sw_monsoon_mean_litres_per_kwh"] > summary["summer_mean_litres_per_kwh"]
    assert summary["sw_monsoon_mean_cost_per_litre_inr"] < summary["summer_mean_cost_per_litre_inr"]
    assert summary["annual_total_yield_l"] > 0.0


def test_closed_loop_latency_budget_and_empirical_benchmark_summary(
    tmp_path: Path,
    real_predictor: HybridPredictor,
) -> None:
    """Verify <350 ms/tick closed-loop latency (p95) and print dynamic empirical benchmark table."""
    predictor = real_predictor
    diagnostics = DiagnosticsEngine()
    optimizer = SetpointOptimizer(predictor=predictor, thermal_limit_c=65.0)
    plant = VirtualAWGPlant(stream_path=_STREAM_PATH, fault_mode="normal", seed=42)

    with TwinDatabase(tmp_path / "latency_bench.sqlite") as db:
        # Warmup lazy-loaded XGBoost booster, SHAP TreeExplainer, SciPy, and SQLite WAL
        for _ in range(5):
            warmup_pkt = plant.step()
            warmup_pred = predictor.predict(warmup_pkt, include_shap=True)
            warmup_diag = diagnostics.evaluate(warmup_pkt, warmup_pred)
            warmup_sp = optimizer.optimize(warmup_pkt)
            db.insert_telemetry(warmup_pkt)
            db.insert_prediction(warmup_pkt.timestamp, warmup_pred)
            db.insert_diagnostic(warmup_pkt.timestamp, warmup_diag)
            db.insert_control_action(warmup_pkt.timestamp, warmup_sp)
        gc.collect()

        # Measure 30 normal closed-loop ticks (step + predict+SHAP + diagnostics + 3 DB inserts)
        normal_latencies_ms: list[float] = []
        for _ in range(30):
            t0 = time.perf_counter()
            pkt = plant.step()
            pred = predictor.predict(pkt, include_shap=True)
            rep = diagnostics.evaluate(pkt, pred)
            db.insert_telemetry(pkt)
            db.insert_prediction(pkt.timestamp, pred)
            db.insert_diagnostic(pkt.timestamp, rep)
            normal_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        # Measure 15 full closed-loop optimization ticks (+ optimizer.optimize + apply_setpoint + control DB insert)
        opt_latencies_ms: list[float] = []
        for _ in range(15):
            t0 = time.perf_counter()
            pkt = plant.step()
            pred = predictor.predict(pkt, include_shap=True)
            rep = diagnostics.evaluate(pkt, pred)
            sp = optimizer.optimize(pkt, fouling_offset=plant.fouling_offset)
            plant.apply_setpoint(sp)
            db.insert_telemetry(pkt)
            db.insert_prediction(pkt.timestamp, pred)
            db.insert_diagnostic(pkt.timestamp, rep)
            db.insert_control_action(pkt.timestamp, sp)
            opt_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    normal_p50 = float(np.percentile(normal_latencies_ms, 50))
    normal_p95 = float(np.percentile(normal_latencies_ms, 95))
    opt_p50 = float(np.percentile(opt_latencies_ms, 50))
    opt_p95 = float(np.percentile(opt_latencies_ms, 95))

    assert normal_p95 < 350.0, f"Normal loop p95={normal_p95:.2f} ms exceeded 350 ms budget"
    assert opt_p95 < 350.0, f"Optimization loop p95={opt_p95:.2f} ms exceeded 350 ms budget"

    # Dynamically compute Hybrid Physics+XGBoost RMSE vs Raw XGBoost RMSE on held-out test split & test_stream
    from sklearn.metrics import mean_squared_error
    from sklearn.model_selection import train_test_split

    hist_df = normalize_dataframe_columns(pd.read_csv(_RAW_CSV_PATH))
    X_hist = hist_df[list(CANONICAL_FEATURES)].to_numpy(dtype=np.float32)
    y_hist = hist_df["Actual_Yield_L"].to_numpy(dtype=np.float64)
    _, X_test, _, y_test = train_test_split(X_hist, y_hist, test_size=0.20, random_state=42)

    raw_hist_preds = predictor.predict_raw_batch(X_test)
    hyb_hist_preds, _ = apply_hybrid_gate_batch(raw_hist_preds, X_test)
    raw_hist_rmse = math.sqrt(mean_squared_error(y_test, raw_hist_preds))
    hyb_hist_rmse = math.sqrt(mean_squared_error(y_test, hyb_hist_preds))
    assert hyb_hist_rmse <= raw_hist_rmse + 1e-9

    # Cross-check against persisted offline benchmark report
    bench_report = json.loads(_BENCHMARK_PATH.read_text(encoding="utf-8"))
    assert hyb_hist_rmse == pytest.approx(
        bench_report["hybrid_vs_raw_xgboost"]["hybrid_xgb_test_rmse"], abs=1e-6
    )
    assert raw_hist_rmse == pytest.approx(
        bench_report["hybrid_vs_raw_xgboost"]["raw_xgb_test_rmse"], abs=1e-6
    )

    # Evaluate on sequential test_stream.parquet and compute optimizer kWh/L reduction across condensing rows
    stream_df = pd.read_parquet(_STREAM_PATH)
    X_stream = stream_df[list(CANONICAL_FEATURES)].to_numpy(dtype=np.float32)
    y_stream = stream_df["Actual_Yield_L"].to_numpy(dtype=np.float64)
    raw_stream_preds = predictor.predict_raw_batch(X_stream)
    hyb_stream_preds, _ = apply_hybrid_gate_batch(raw_stream_preds, X_stream)
    raw_stream_rmse = math.sqrt(mean_squared_error(y_stream, raw_stream_preds))
    hyb_stream_rmse = math.sqrt(mean_squared_error(y_stream, hyb_stream_preds))
    assert hyb_stream_rmse <= raw_stream_rmse + 1e-9

    condensing_rows = stream_df[stream_df["Tevp"] < stream_df["Dew_Point_Temp"]].head(20)
    savings_pct_list: list[float] = []
    sec_reduction_list: list[float] = []
    for _, row in condensing_rows.iterrows():
        pkt = _row_to_packet(row)
        sp = optimizer.optimize(pkt)
        assert sp.optimization_converged is True
        assert sp.expected_kwh_per_l <= sp.baseline_kwh_per_l
        savings_pct_list.append(sp.estimated_savings_pct)
        sec_reduction_list.append(sp.baseline_kwh_per_l - sp.expected_kwh_per_l)

    mean_savings_pct = float(np.mean(savings_pct_list))
    mean_sec_reduction = float(np.mean(sec_reduction_list))
    assert mean_savings_pct > 0.0
    assert mean_sec_reduction > 0.0

    # Print structured empirical benchmark table (captured via pytest -v -s)
    print("\n" + "=" * 78)
    print("HYBRID SIL AWG DIGITAL TWIN — EMPIRICAL BENCHMARK SUMMARY (TICKET-008)")
    print("=" * 78)
    print(f"Normal Tick Latency (n=30)         : p50 = {normal_p50:6.2f} ms | p95 = {normal_p95:6.2f} ms (< 350 ms)")
    print(f"Full Optimization Tick (n=15)      : p50 = {opt_p50:6.2f} ms | p95 = {opt_p95:6.2f} ms (< 350 ms)")
    print(f"Held-out Split (n=300) RMSE        : Hybrid = {hyb_hist_rmse:.5f} L | Raw XGB = {raw_hist_rmse:.5f} L")
    print(f"Test Stream (n=200) RMSE           : Hybrid = {hyb_stream_rmse:.5f} L | Raw XGB = {raw_stream_rmse:.5f} L")
    print(
        f"Above-Dewpoint Violations (n=300)  : Hybrid = "
        f"{bench_report['hybrid_vs_raw_xgboost']['above_dewpoint_violations_hybrid']} | "
        f"Raw XGB = {bench_report['hybrid_vs_raw_xgboost']['above_dewpoint_violations_raw']}"
    )
    print(f"Optimizer kWh/L Savings (n=20)     : {mean_savings_pct:6.2f}% ({mean_sec_reduction:.4f} kWh/L avg reduction)")
    print("=" * 78)
