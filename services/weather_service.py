"""Real-time environmental telemetry service backed by Open-Meteo Forecast API."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
import requests

from utils.config import HPA_TO_MMHG, OPEN_METEO_FORECAST_URL


WMO_WEATHER_CODES: Dict[int, str] = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    71: "Slight snow fall",
    73: "Moderate snow fall",
    75: "Heavy snow fall",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    95: "Thunderstorm",
    96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}


@dataclass
class WeatherFetchResult:
    """Structured Open-Meteo telemetry mapped to AWG dataset physical units."""

    success: bool
    error: Optional[str] = None
    fetched_at_utc: Optional[str] = None
    timezone: Optional[str] = None
    observation_time: Optional[str] = None
    weather_description: str = "Unknown"
    weather_code: Optional[int] = None

    # Dataset-aligned physical quantities
    ambient_temp_c: Optional[float] = None
    relative_humidity_pct: Optional[float] = None
    wind_speed_ms: Optional[float] = None
    pressure_hpa: Optional[float] = None
    pressure_mmhg: Optional[float] = None
    solar_radiation_wm2: Optional[float] = None  # Instantaneous shortwave radiation (W/m2)
    dew_point_c: Optional[float] = None

    # 24-hour hourly forecast for regional analysis
    hourly_series: List[Dict[str, Any]] = field(default_factory=list)


def hpa_to_mmhg(pressure_hpa: float) -> float:
    """Convert atmospheric pressure from hectopascals (hPa) to mmHg."""
    return float(pressure_hpa) * HPA_TO_MMHG


def _parse_open_meteo_payload(
    data: Dict[str, Any],
    max_hourly_points: int = 24,
) -> WeatherFetchResult:
    """Parse one Open-Meteo JSON response object into a WeatherFetchResult."""
    current = data.get("current")
    if not current:
        return WeatherFetchResult(
            success=False,
            error="Open-Meteo API response did not include 'current' weather telemetry.",
        )

    pressure_hpa = current.get("surface_pressure")
    pressure_mmhg = hpa_to_mmhg(pressure_hpa) if pressure_hpa is not None else None
    wcode = current.get("weather_code")
    wdesc = WMO_WEATHER_CODES.get(int(wcode), f"WMO Code {wcode}") if wcode is not None else "Unavailable"

    hourly = data.get("hourly", {})
    times = hourly.get("time", [])
    hourly_rows: List[Dict[str, Any]] = []
    if times:
        temps = hourly.get("temperature_2m", [])
        rhs = hourly.get("relative_humidity_2m", [])
        dps = hourly.get("dew_point_2m", [])
        press = hourly.get("surface_pressure", [])
        winds = hourly.get("wind_speed_10m", [])
        rads = hourly.get("shortwave_radiation_instant", [])

        cur_time = current.get("time", "")
        start_idx = 0
        if cur_time:
            cur_hour_prefix = cur_time[:13]
            for idx, t in enumerate(times):
                if str(t).startswith(cur_hour_prefix):
                    start_idx = idx
                    break

        end_idx = min(len(times), start_idx + max_hourly_points)
        for idx in range(start_idx, end_idx):
            p_hpa = press[idx] if idx < len(press) else None
            hourly_rows.append({
                "time": times[idx],
                "ambient_temp_c": temps[idx] if idx < len(temps) else None,
                "relative_humidity_pct": rhs[idx] if idx < len(rhs) else None,
                "dew_point_c": dps[idx] if idx < len(dps) else None,
                "pressure_mmhg": round(hpa_to_mmhg(p_hpa), 2) if p_hpa is not None else None,
                "wind_speed_ms": winds[idx] if idx < len(winds) else None,
                "solar_radiation_wm2": rads[idx] if idx < len(rads) else None,
                "data_source": "HOURLY_FORECAST",
            })

    return WeatherFetchResult(
        success=True,
        fetched_at_utc=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        timezone=data.get("timezone"),
        observation_time=current.get("time"),
        weather_description=wdesc,
        weather_code=int(wcode) if wcode is not None else None,
        ambient_temp_c=float(current["temperature_2m"]) if current.get("temperature_2m") is not None else None,
        relative_humidity_pct=float(current["relative_humidity_2m"]) if current.get("relative_humidity_2m") is not None else None,
        wind_speed_ms=float(current["wind_speed_10m"]) if current.get("wind_speed_10m") is not None else None,
        pressure_hpa=round(float(pressure_hpa), 2) if pressure_hpa is not None else None,
        pressure_mmhg=round(float(pressure_mmhg), 2) if pressure_mmhg is not None else None,
        solar_radiation_wm2=float(current["shortwave_radiation_instant"])
        if current.get("shortwave_radiation_instant") is not None
        else None,
        dew_point_c=float(current["dew_point_2m"]) if current.get("dew_point_2m") is not None else None,
        hourly_series=hourly_rows,
    )


def fetch_realtime_weather(lat: float, lon: float) -> WeatherFetchResult:
    """
    Fetch real-time weather telemetry from Open-Meteo Forecast API.

    Units requested explicitly:
    - temperature_2m, dew_point_2m: Celsius
    - relative_humidity_2m: %
    - wind_speed_10m: m/s (via wind_speed_unit=ms)
    - surface_pressure: hPa (converted to mmHg)
    - shortwave_radiation_instant: instantaneous W/m^2 (not accumulated energy)
    """
    params = {
        "latitude": round(float(lat), 5),
        "longitude": round(float(lon), 5),
        "current": ",".join([
            "temperature_2m",
            "relative_humidity_2m",
            "dew_point_2m",
            "surface_pressure",
            "wind_speed_10m",
            "shortwave_radiation_instant",
            "weather_code",
        ]),
        "hourly": ",".join([
            "temperature_2m",
            "relative_humidity_2m",
            "dew_point_2m",
            "surface_pressure",
            "wind_speed_10m",
            "shortwave_radiation_instant",
        ]),
        "wind_speed_unit": "ms",
        "timezone": "auto",
        "forecast_days": 2,
    }

    try:
        resp = requests.get(OPEN_METEO_FORECAST_URL, params=params, timeout=12)
        resp.raise_for_status()
        data = resp.json()
    except requests.RequestException as exc:
        return WeatherFetchResult(
            success=False,
            error=f"Unable to reach Open-Meteo Weather API: {exc}",
        )
    except ValueError as exc:
        return WeatherFetchResult(
            success=False,
            error=f"Malformed JSON from Open-Meteo Weather API: {exc}",
        )

    return _parse_open_meteo_payload(data, max_hourly_points=24)


def fetch_batch_realtime_weather(
    coordinates: List[tuple[float, float]],
    forecast_days: int = 3,
) -> List[WeatherFetchResult]:
    """
    Fetch live current weather and hourly forecast for multiple coordinates via
    Open-Meteo batch querying. Never fabricates telemetry on network errors.
    """
    if not coordinates:
        return []

    results: List[WeatherFetchResult] = []
    chunk_size = 25
    max_hours = max(24, min(72, forecast_days * 24))

    for idx in range(0, len(coordinates), chunk_size):
        chunk = coordinates[idx:idx + chunk_size]
        params = {
            "latitude": ",".join(str(round(float(lat), 5)) for lat, _ in chunk),
            "longitude": ",".join(str(round(float(lon), 5)) for _, lon in chunk),
            "current": ",".join([
                "temperature_2m",
                "relative_humidity_2m",
                "dew_point_2m",
                "surface_pressure",
                "wind_speed_10m",
                "shortwave_radiation_instant",
                "weather_code",
            ]),
            "hourly": ",".join([
                "temperature_2m",
                "relative_humidity_2m",
                "dew_point_2m",
                "surface_pressure",
                "wind_speed_10m",
                "shortwave_radiation_instant",
            ]),
            "wind_speed_unit": "ms",
            "timezone": "auto",
            "forecast_days": forecast_days,
        }
        try:
            resp = requests.get(OPEN_METEO_FORECAST_URL, params=params, timeout=18)
            resp.raise_for_status()
            payload = resp.json()
        except requests.RequestException as exc:
            err = f"Unable to reach Open-Meteo batch API: {exc}"
            results.extend(WeatherFetchResult(success=False, error=err) for _ in chunk)
            continue
        except ValueError as exc:
            err = f"Malformed JSON from Open-Meteo batch API: {exc}"
            results.extend(WeatherFetchResult(success=False, error=err) for _ in chunk)
            continue

        items = payload if isinstance(payload, list) else [payload]
        if len(items) != len(chunk):
            err = f"Open-Meteo batch count mismatch: expected {len(chunk)}, got {len(items)}."
            results.extend(WeatherFetchResult(success=False, error=err) for _ in chunk)
            continue

        for item in items:
            results.append(_parse_open_meteo_payload(item, max_hourly_points=max_hours))

    return results
