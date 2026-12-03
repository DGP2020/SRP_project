"""Shared pytest fixtures for the Hybrid SIL AWG Digital Twin test suite."""

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest


@pytest.fixture
def sample_telemetry_data() -> dict[str, Any]:
    """Return a valid baseline telemetry dictionary matching the 13 canonical inputs."""
    return {
        "timestamp": datetime(2026, 6, 15, 12, 0, 0, tzinfo=timezone.utc),
        "Month": 6,
        "Day": 15,
        "Solar_Hours": 6.5,
        "Solar_Radiation": 580.0,
        "Tevp": 14.5,
        "Thot": 62.0,
        "Tcold": 12.0,
        "Th_TEC": 48.0,
        "Ambient_Temp": 29.5,
        "Relative_Humidity": 78.0,
        "Wind_Speed": 2.4,
        "Absolute_Pressure": 101.1,
        "Dew_Point_Temp": 25.2,
        "actual_yield_l": 0.42,
        "fault_mode": "normal",
    }


@pytest.fixture
def temp_db_path(tmp_path: Path) -> Path:
    """Return a temporary SQLite database path inside pytest's tmp_path."""
    return tmp_path / "twin_test.db"
