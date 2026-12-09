"""Geocoding service using Open-Meteo Geocoding API with Geopy Nominatim reverse-lookup support."""

from dataclasses import dataclass
from typing import List, Optional
import requests

from utils.config import OPEN_METEO_GEOCODING_URL


@dataclass
class GeoLocation:
    """Structured geocoding candidate."""

    name: str
    lat: float
    lon: float
    admin1: str = ""
    country: str = ""
    country_code: str = ""
    display_name: str = ""


def search_locations(query: str, count: int = 8, india_only: bool = True) -> tuple[List[GeoLocation], Optional[str]]:
    """
    Search locations via Open-Meteo Geocoding API.
    Returns (list_of_locations, error_message_if_any).
    """
    cleaned = (query or "").strip()
    if len(cleaned) < 2:
        return [], "Enter at least 2 characters to search."

    params = {
        "name": cleaned,
        "count": count,
        "language": "en",
        "format": "json",
    }
    if india_only:
        params["countryCode"] = "IN"

    try:
        resp = requests.get(OPEN_METEO_GEOCODING_URL, params=params, timeout=10)
        resp.raise_for_status()
        payload = resp.json()
    except requests.RequestException as exc:
        return [], f"Geocoding API request failed: {exc}"
    except ValueError as exc:
        return [], f"Invalid response from Geocoding API: {exc}"

    results = payload.get("results") or []
    locations: List[GeoLocation] = []
    for item in results:
        name = item.get("name", "Unknown")
        admin1 = item.get("admin1", "")
        country = item.get("country", "")
        parts = [p for p in (name, admin1, country) if p]
        locations.append(
            GeoLocation(
                name=name,
                lat=float(item["latitude"]),
                lon=float(item["longitude"]),
                admin1=admin1,
                country=country,
                country_code=item.get("country_code", ""),
                display_name=", ".join(parts),
            )
        )
    return locations, None


def reverse_geocode_location(lat: float, lon: float) -> GeoLocation:
    """
    Resolve coordinates to a human-readable place name using Nominatim (Geopy).
    Falls back cleanly to coordinate display if offline or rate-limited.
    """
    fallback = GeoLocation(
        name=f"Selected Point ({lat:.4f}°, {lon:.4f}°)",
        lat=lat,
        lon=lon,
        display_name=f"Selected Point ({lat:.4f}°, {lon:.4f}°)",
    )
    try:
        from geopy.geocoders import Nominatim

        geolocator = Nominatim(user_agent="awg_digital_twin_india/1.0", timeout=5)
        loc = geolocator.reverse((lat, lon), language="en", zoom=10)
        if loc and getattr(loc, "raw", None):
            addr = loc.raw.get("address", {})
            city = (
                addr.get("city")
                or addr.get("town")
                or addr.get("village")
                or addr.get("county")
                or addr.get("state_district")
                or ""
            )
            state = addr.get("state", "")
            country = addr.get("country", "")
            parts = [p for p in (city, state, country) if p]
            display = ", ".join(parts) if parts else loc.address
            return GeoLocation(
                name=city or display or fallback.name,
                lat=lat,
                lon=lon,
                admin1=state,
                country=country,
                country_code=str(addr.get("country_code", "")).upper(),
                display_name=display,
            )
    except Exception:
        pass
    return fallback
