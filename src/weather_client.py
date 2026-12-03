"""Open-Meteo hourly weather client with lazy httpx import and local JSON cache fallback."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.physics import calc_dew_point

_DEFAULT_CACHE_PATH = Path("data/processed/open_meteo_cache.json")
_HOURLY_VARS = (
    "temperature_2m,"
    "relative_humidity_2m,"
    "wind_speed_10m,"
    "shortwave_radiation,"
    "surface_pressure,"
    "dew_point_2m"
)


def _parse_iso_timestamp(raw_ts: str) -> datetime:
    """Parse an Open-Meteo ISO-8601 timestamp and ensure UTC tzinfo."""
    normalized = raw_ts.replace("Z", "+00:00")
    ts = datetime.fromisoformat(normalized)
    if ts.tzinfo is None:
        return ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(timezone.utc)


class OpenMeteoClient:
    """Client for Open-Meteo hourly weather forecasts with offline JSON cache fallback."""

    BASE_URL = "https://api.open-meteo.com/v1/forecast"

    __slots__ = ("latitude", "longitude", "cache_path", "timeout_s")

    def __init__(
        self,
        latitude: float = 8.8932,
        longitude: float = 76.6141,
        cache_path: Path | str = _DEFAULT_CACHE_PATH,
        timeout_s: float = 5.0,
    ) -> None:
        if timeout_s <= 0.0:
            raise ValueError(f"timeout_s must be positive, got {timeout_s!r}")
        self.latitude = float(latitude)
        self.longitude = float(longitude)
        self.cache_path = Path(cache_path)
        self.timeout_s = float(timeout_s)

    @staticmethod
    def _parse_payload(payload: dict[str, Any]) -> list[dict[str, Any]]:
        """Parse Open-Meteo hourly JSON payload into canonical weather records."""
        if not isinstance(payload, dict) or "hourly" not in payload:
            raise ValueError("Open-Meteo payload missing 'hourly' object")

        hourly = payload["hourly"]
        required_keys = (
            "time",
            "temperature_2m",
            "relative_humidity_2m",
            "wind_speed_10m",
            "shortwave_radiation",
            "surface_pressure",
        )
        for key in required_keys:
            if key not in hourly or not isinstance(hourly[key], list):
                raise ValueError(f"Open-Meteo 'hourly' payload missing list field {key!r}")

        times = hourly["time"]
        n_rows = len(times)
        if n_rows == 0:
            raise ValueError("Open-Meteo 'hourly.time' must not be empty")

        temps = hourly["temperature_2m"]
        rhs = hourly["relative_humidity_2m"]
        winds = hourly["wind_speed_10m"]
        rads = hourly["shortwave_radiation"]
        pressures_hpa = hourly["surface_pressure"]
        dew_points = hourly.get("dew_point_2m")

        for key, arr in (
            ("temperature_2m", temps),
            ("relative_humidity_2m", rhs),
            ("wind_speed_10m", winds),
            ("shortwave_radiation", rads),
            ("surface_pressure", pressures_hpa),
        ):
            if len(arr) != n_rows:
                raise ValueError(f"Length mismatch in Open-Meteo field {key!r}")
        if dew_points is not None and len(dew_points) != n_rows:
            raise ValueError("Length mismatch in Open-Meteo field 'dew_point_2m'")

        records: list[dict[str, Any]] = []
        for idx in range(n_rows):
            ts = _parse_iso_timestamp(str(times[idx]))
            ambient_temp = float(temps[idx])
            rh = min(100.0, max(0.0, float(rhs[idx])))
            wind = max(0.0, float(winds[idx]))
            solar_rad = max(0.0, float(rads[idx]))
            pressure_kpa = float(pressures_hpa[idx]) * 0.1
            if dew_points is not None and dew_points[idx] is not None:
                dew_point = float(dew_points[idx])
            else:
                dew_point = calc_dew_point(ambient_temp, max(rh, 1e-3))

            records.append(
                {
                    "timestamp": ts,
                    "Month": ts.month,
                    "Day": ts.day,
                    "Solar_Hours": round(ts.hour + ts.minute / 60.0, 4),
                    "Solar_Radiation": solar_rad,
                    "Ambient_Temp": ambient_temp,
                    "Relative_Humidity": rh,
                    "Wind_Speed": wind,
                    "Absolute_Pressure": pressure_kpa,
                    "Dew_Point_Temp": dew_point,
                }
            )
        return records

    def _write_cache(self, payload: dict[str, Any]) -> None:
        """Atomically persist Open-Meteo payload JSON to cache_path."""
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.cache_path.with_name(f"{self.cache_path.name}.tmp")
        with tmp_path.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        os.replace(tmp_path, self.cache_path)

    def load_cache(self) -> list[dict[str, Any]]:
        """Load and parse hourly weather records from the local JSON cache."""
        if not self.cache_path.exists():
            raise FileNotFoundError(
                f"Weather cache not found at {self.cache_path} and network fetch failed"
            )
        with self.cache_path.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
        return self._parse_payload(payload)

    def fetch_hourly_forecast(self, forecast_days: int = 1) -> list[dict[str, Any]]:
        """Fetch hourly forecast from Open-Meteo or fall back gracefully to local cache."""
        if forecast_days <= 0:
            raise ValueError(f"forecast_days must be positive, got {forecast_days!r}")

        import httpx  # Lazy import per ADR-0002

        params = {
            "latitude": self.latitude,
            "longitude": self.longitude,
            "hourly": _HOURLY_VARS,
            "wind_speed_unit": "ms",
            "forecast_days": int(forecast_days),
            "timezone": "UTC",
        }
        try:
            with httpx.Client(timeout=self.timeout_s) as client:
                response = client.get(self.BASE_URL, params=params)
                response.raise_for_status()
                payload = response.json()
            records = self._parse_payload(payload)
            self._write_cache(payload)
            return records
        except (httpx.HTTPError, OSError, ValueError, KeyError, TypeError):
            return self.load_cache()


OpenMeteoWeatherClient = OpenMeteoClient
