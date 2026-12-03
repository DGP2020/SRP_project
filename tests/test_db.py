"""Tests for thread-safe SQLite WAL persistence and ring buffer (src/db.py)."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from src.db import TwinDatabase
from src.schemas import (
    ControlSetpoint,
    DiagnosticReport,
    TelemetryPacket,
    TwinPrediction,
)


def test_sqlite_wal_mode_enabled(temp_db_path: Path) -> None:
    with TwinDatabase(temp_db_path) as db:
        assert db.get_journal_mode().lower() == "wal"


def test_insert_and_query_all_tables(
    temp_db_path: Path,
    sample_telemetry_data: dict,
) -> None:
    packet = TelemetryPacket(**sample_telemetry_data)
    ts = packet.timestamp
    prediction = TwinPrediction(
        predicted_yield_l=0.41,
        psychrometric_max_l=0.85,
        condensation_active=True,
        estimated_power_kw=0.31,
        estimated_energy_kwh=0.31,
        specific_energy_kwh_per_l=0.756,
        shap_top_features={"Dew_Point_Temp": 0.14, "Tevp": -0.09},
        yield_ci_lower=0.35,
        yield_ci_upper=0.47,
        is_ood=False,
    )
    diagnostic = DiagnosticReport(
        residual_error=0.01,
        z_score=0.25,
        is_anomaly=False,
        anomaly_reason="Nominal",
        health_index=98.2,
        rul_hours_estimate=450.0,
        maintenance_alert=False,
    )
    setpoint = ControlSetpoint(
        recommended_tevp=12.5,
        recommended_tcold=10.0,
        expected_yield_l=0.48,
        expected_kwh_per_l=0.64,
        baseline_kwh_per_l=0.756,
        estimated_savings_pct=15.34,
        optimization_converged=True,
        solve_time_ms=42.5,
    )

    with TwinDatabase(temp_db_path) as db:
        t_id = db.insert_telemetry(packet)
        p_id = db.insert_prediction(ts, prediction)
        d_id = db.insert_diagnostic(ts, diagnostic)
        c_id = db.insert_control_action(ts, setpoint)

        assert all(row_id >= 1 for row_id in (t_id, p_id, d_id, c_id))

        telemetry_rows = db.fetch_telemetry()
        prediction_rows = db.fetch_predictions()
        diagnostic_rows = db.fetch_diagnostics()
        control_rows = db.fetch_control_actions()

        assert len(telemetry_rows) == 1
        assert telemetry_rows[0]["Month"] == 6
        assert telemetry_rows[0]["fault_mode"] == "normal"

        assert len(prediction_rows) == 1
        assert pytest.approx(prediction_rows[0]["predicted_yield_l"]) == 0.41
        assert prediction_rows[0]["condensation_active"] in (True, 1)

        assert len(diagnostic_rows) == 1
        assert pytest.approx(diagnostic_rows[0]["health_index"]) == 98.2

        assert len(control_rows) == 1
        assert pytest.approx(control_rows[0]["recommended_tevp"]) == 12.5
        assert pytest.approx(control_rows[0]["solve_time_ms"]) == 42.5


def test_ring_buffer_pruning(
    temp_db_path: Path,
    sample_telemetry_data: dict,
) -> None:
    max_rows = 5
    base_ts = datetime(2026, 6, 15, 12, 0, 0, tzinfo=timezone.utc)

    with TwinDatabase(temp_db_path, max_rows=max_rows) as db:
        for idx in range(12):
            data = dict(sample_telemetry_data)
            data["timestamp"] = base_ts + timedelta(seconds=idx)
            data["actual_yield_l"] = float(idx) * 0.1
            db.insert_telemetry(TelemetryPacket(**data))

        assert db.count_rows("telemetry_log") == max_rows
        rows = db.fetch_telemetry()
        assert len(rows) == max_rows
        yields = sorted(row["actual_yield_l"] for row in rows)
        expected = [round(idx * 0.1, 4) for idx in range(7, 12)]
        assert yields == pytest.approx(expected)


def test_concurrent_multithreaded_reads_and_writes(
    temp_db_path: Path,
    sample_telemetry_data: dict,
) -> None:
    base_ts = datetime(2026, 6, 15, 12, 0, 0, tzinfo=timezone.utc)

    with TwinDatabase(temp_db_path, max_rows=500) as db:
        def writer_worker(worker_id: int) -> int:
            for step in range(25):
                ts = base_ts + timedelta(seconds=worker_id * 100 + step)
                data = dict(sample_telemetry_data)
                data["timestamp"] = ts
                packet = TelemetryPacket(**data)
                db.insert_telemetry(packet)
                db.insert_prediction(
                    ts,
                    TwinPrediction(
                        predicted_yield_l=0.40,
                        psychrometric_max_l=0.80,
                        condensation_active=True,
                        estimated_power_kw=0.30,
                        estimated_energy_kwh=0.30,
                        specific_energy_kwh_per_l=0.75,
                    ),
                )
            return 25

        def reader_worker() -> int:
            total_seen = 0
            for _ in range(25):
                rows = db.fetch_telemetry(limit=10)
                total_seen += len(rows)
                _ = db.fetch_predictions(limit=10)
            return total_seen

        with ThreadPoolExecutor(max_workers=8) as pool:
            write_futures = [pool.submit(writer_worker, wid) for wid in range(4)]
            read_futures = [pool.submit(reader_worker) for _ in range(4)]

            written = sum(f.result() for f in write_futures)
            read_counts = [f.result() for f in read_futures]

        assert written == 100
        assert all(count >= 0 for count in read_counts)
        assert db.count_rows("telemetry_log") == 100
        assert db.count_rows("predictions_log") == 100


def test_count_rows_rejects_unknown_table(temp_db_path: Path) -> None:
    with TwinDatabase(temp_db_path) as db:
        with pytest.raises(ValueError, match="Unknown table"):
            db.count_rows("telemetry_log; DROP TABLE telemetry_log;")
