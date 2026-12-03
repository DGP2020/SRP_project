"""Thread-safe SQLite WAL state persistence and ring-buffer storage."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

from src.schemas import (
    ControlSetpoint,
    DiagnosticReport,
    TelemetryPacket,
    TwinPrediction,
)

ALLOWED_TABLES: frozenset[str] = frozenset(
    {
        "telemetry_log",
        "predictions_log",
        "diagnostics_log",
        "control_actions",
    }
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS telemetry_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    Month INTEGER NOT NULL,
    Day INTEGER NOT NULL,
    Solar_Hours REAL NOT NULL,
    Solar_Radiation REAL NOT NULL,
    Tevp REAL NOT NULL,
    Thot REAL NOT NULL,
    Tcold REAL NOT NULL,
    Th_TEC REAL NOT NULL,
    Ambient_Temp REAL NOT NULL,
    Relative_Humidity REAL NOT NULL,
    Wind_Speed REAL NOT NULL,
    Absolute_Pressure REAL NOT NULL,
    Dew_Point_Temp REAL NOT NULL,
    actual_yield_l REAL,
    fault_mode TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS predictions_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    predicted_yield_l REAL NOT NULL,
    psychrometric_max_l REAL NOT NULL,
    condensation_active INTEGER NOT NULL,
    estimated_power_kw REAL NOT NULL,
    estimated_energy_kwh REAL NOT NULL,
    specific_energy_kwh_per_l REAL NOT NULL,
    shap_top_features TEXT NOT NULL,
    yield_ci_lower REAL,
    yield_ci_upper REAL,
    is_ood INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS diagnostics_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    residual_error REAL NOT NULL,
    z_score REAL NOT NULL,
    is_anomaly INTEGER NOT NULL,
    anomaly_reason TEXT NOT NULL,
    health_index REAL NOT NULL,
    rul_hours_estimate REAL NOT NULL,
    maintenance_alert INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS control_actions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    recommended_tevp REAL NOT NULL,
    recommended_tcold REAL NOT NULL,
    expected_yield_l REAL NOT NULL,
    expected_kwh_per_l REAL NOT NULL,
    baseline_kwh_per_l REAL NOT NULL,
    estimated_savings_pct REAL NOT NULL,
    optimization_converged INTEGER NOT NULL,
    solve_time_ms REAL NOT NULL
);
"""


class TwinDatabase:
    """SQLite WAL state store for telemetry, predictions, diagnostics, and controls."""

    def __init__(self, db_path: str | Path, max_rows: int | None = None) -> None:
        if max_rows is not None and max_rows <= 0:
            raise ValueError("max_rows must be a positive integer when provided.")
        self.db_path = Path(db_path)
        self.max_rows = max_rows
        self._write_lock = threading.RLock()
        self._local = threading.local()
        self._connections: list[sqlite3.Connection] = []
        self._conn_lock = threading.Lock()
        self._closed = False
        self._initialize_schema()

    def _open_connection(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=5.0,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        with self._conn_lock:
            self._connections.append(conn)
        return conn

    def _get_connection(self) -> sqlite3.Connection:
        if self._closed:
            raise RuntimeError("TwinDatabase connection is closed.")
        conn: sqlite3.Connection | None = getattr(self._local, "conn", None)
        if conn is None:
            conn = self._open_connection()
            self._local.conn = conn
        return conn

    def _initialize_schema(self) -> None:
        with self._write_lock:
            conn = self._get_connection()
            conn.executescript(_SCHEMA_SQL)
            conn.commit()

    def __enter__(self) -> TwinDatabase:
        self._get_connection()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        self.close()
        return False

    def close(self) -> None:
        """Close all thread-local SQLite connections cleanly."""
        with self._conn_lock:
            for conn in self._connections:
                try:
                    conn.close()
                except sqlite3.Error:
                    pass
            self._connections.clear()
            self._closed = True
        if hasattr(self._local, "conn"):
            delattr(self._local, "conn")

    def get_journal_mode(self) -> str:
        """Return the active SQLite journal mode (expected: 'wal')."""
        conn = self._get_connection()
        row = conn.execute("PRAGMA journal_mode;").fetchone()
        return str(row[0]) if row is not None else ""

    def _prune_table(self, conn: sqlite3.Connection, table_name: str) -> None:
        if self.max_rows is None:
            return
        if table_name not in ALLOWED_TABLES:
            raise ValueError(f"Unknown table: {table_name}")
        conn.execute(
            f"""
            DELETE FROM {table_name}
            WHERE id NOT IN (
                SELECT id FROM {table_name}
                ORDER BY id DESC
                LIMIT ?
            )
            """,
            (self.max_rows,),
        )

    def insert_telemetry(self, packet: TelemetryPacket) -> int:
        """Insert a validated TelemetryPacket row and prune if max_rows is set."""
        with self._write_lock:
            conn = self._get_connection()
            cursor = conn.execute(
                """
                INSERT INTO telemetry_log (
                    timestamp, Month, Day, Solar_Hours, Solar_Radiation,
                    Tevp, Thot, Tcold, Th_TEC, Ambient_Temp,
                    Relative_Humidity, Wind_Speed, Absolute_Pressure,
                    Dew_Point_Temp, actual_yield_l, fault_mode
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    packet.timestamp.isoformat(),
                    packet.Month,
                    packet.Day,
                    packet.Solar_Hours,
                    packet.Solar_Radiation,
                    packet.Tevp,
                    packet.Thot,
                    packet.Tcold,
                    packet.Th_TEC,
                    packet.Ambient_Temp,
                    packet.Relative_Humidity,
                    packet.Wind_Speed,
                    packet.Absolute_Pressure,
                    packet.Dew_Point_Temp,
                    packet.actual_yield_l,
                    packet.fault_mode,
                ),
            )
            row_id = int(cursor.lastrowid)
            self._prune_table(conn, "telemetry_log")
            conn.commit()
            return row_id

    def insert_prediction(self, timestamp: datetime, prediction: TwinPrediction) -> int:
        """Insert a TwinPrediction row and prune if max_rows is set."""
        with self._write_lock:
            conn = self._get_connection()
            cursor = conn.execute(
                """
                INSERT INTO predictions_log (
                    timestamp, predicted_yield_l, psychrometric_max_l,
                    condensation_active, estimated_power_kw,
                    estimated_energy_kwh, specific_energy_kwh_per_l,
                    shap_top_features, yield_ci_lower, yield_ci_upper, is_ood
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    timestamp.isoformat(),
                    prediction.predicted_yield_l,
                    prediction.psychrometric_max_l,
                    int(prediction.condensation_active),
                    prediction.estimated_power_kw,
                    prediction.estimated_energy_kwh,
                    prediction.specific_energy_kwh_per_l,
                    json.dumps(prediction.shap_top_features),
                    prediction.yield_ci_lower,
                    prediction.yield_ci_upper,
                    int(prediction.is_ood),
                ),
            )
            row_id = int(cursor.lastrowid)
            self._prune_table(conn, "predictions_log")
            conn.commit()
            return row_id

    def insert_diagnostic(self, timestamp: datetime, report: DiagnosticReport) -> int:
        """Insert a DiagnosticReport row and prune if max_rows is set."""
        with self._write_lock:
            conn = self._get_connection()
            cursor = conn.execute(
                """
                INSERT INTO diagnostics_log (
                    timestamp, residual_error, z_score, is_anomaly,
                    anomaly_reason, health_index, rul_hours_estimate,
                    maintenance_alert
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    timestamp.isoformat(),
                    report.residual_error,
                    report.z_score,
                    int(report.is_anomaly),
                    report.anomaly_reason,
                    report.health_index,
                    report.rul_hours_estimate,
                    int(report.maintenance_alert),
                ),
            )
            row_id = int(cursor.lastrowid)
            self._prune_table(conn, "diagnostics_log")
            conn.commit()
            return row_id

    def insert_control_action(self, timestamp: datetime, setpoint: ControlSetpoint) -> int:
        """Insert a ControlSetpoint action row and prune if max_rows is set."""
        with self._write_lock:
            conn = self._get_connection()
            cursor = conn.execute(
                """
                INSERT INTO control_actions (
                    timestamp, recommended_tevp, recommended_tcold,
                    expected_yield_l, expected_kwh_per_l, baseline_kwh_per_l,
                    estimated_savings_pct, optimization_converged, solve_time_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    timestamp.isoformat(),
                    setpoint.recommended_tevp,
                    setpoint.recommended_tcold,
                    setpoint.expected_yield_l,
                    setpoint.expected_kwh_per_l,
                    setpoint.baseline_kwh_per_l,
                    setpoint.estimated_savings_pct,
                    int(setpoint.optimization_converged),
                    setpoint.solve_time_ms,
                ),
            )
            row_id = int(cursor.lastrowid)
            self._prune_table(conn, "control_actions")
            conn.commit()
            return row_id

    def _fetch_table(self, table_name: str, limit: int | None = None) -> list[dict[str, Any]]:
        if table_name not in ALLOWED_TABLES:
            raise ValueError(f"Unknown table: {table_name}")
        conn = self._get_connection()
        if limit is not None:
            rows = conn.execute(
                f"SELECT * FROM {table_name} ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        else:
            rows = conn.execute(f"SELECT * FROM {table_name} ORDER BY id DESC").fetchall()
        return [dict(row) for row in rows]

    def fetch_telemetry(self, limit: int | None = None) -> list[dict[str, Any]]:
        """Fetch recent telemetry rows ordered from newest to oldest."""
        return self._fetch_table("telemetry_log", limit=limit)

    def fetch_predictions(self, limit: int | None = None) -> list[dict[str, Any]]:
        """Fetch recent prediction rows with decoded JSON and boolean fields."""
        rows = self._fetch_table("predictions_log", limit=limit)
        for row in rows:
            row["condensation_active"] = bool(row["condensation_active"])
            row["is_ood"] = bool(row["is_ood"])
            row["shap_top_features"] = json.loads(row["shap_top_features"])
        return rows

    def fetch_diagnostics(self, limit: int | None = None) -> list[dict[str, Any]]:
        """Fetch recent diagnostic rows with decoded boolean fields."""
        rows = self._fetch_table("diagnostics_log", limit=limit)
        for row in rows:
            row["is_anomaly"] = bool(row["is_anomaly"])
            row["maintenance_alert"] = bool(row["maintenance_alert"])
        return rows

    def fetch_control_actions(self, limit: int | None = None) -> list[dict[str, Any]]:
        """Fetch recent control action rows with decoded boolean fields."""
        rows = self._fetch_table("control_actions", limit=limit)
        for row in rows:
            row["optimization_converged"] = bool(row["optimization_converged"])
        return rows

    def count_rows(self, table_name: str) -> int:
        """Return total row count for a validated TwinDatabase table."""
        if table_name not in ALLOWED_TABLES:
            raise ValueError(f"Unknown table: {table_name}")
        conn = self._get_connection()
        row = conn.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()
        return int(row[0]) if row is not None else 0
