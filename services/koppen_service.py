"""
Geospatial Köppen-Geiger Climate Classification Lookup Service.

Strictly location-based using a local geospatial raster/grid dataset (e.g., Beck et al.
Köppen-Geiger climate classification). Never guesses climate classification from current
weather; returns "Climate classification unavailable" when no geospatial dataset is present.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from utils.config import KOPPEN_CANDIDATE_PATHS


# Standard Beck et al. (2018) 1-30 integer legend to Köppen-Geiger code
BECK_ID_TO_CODE: Dict[int, str] = {
    1: "Af",
    2: "Am",
    3: "Aw",
    4: "BWh",
    5: "BWk",
    6: "BSh",
    7: "BSk",
    8: "Csa",
    9: "Csb",
    10: "Csc",
    11: "Cwa",
    12: "Cwb",
    13: "Cwc",
    14: "Cfa",
    15: "Cfb",
    16: "Cfc",
    17: "Dsa",
    18: "Dsb",
    19: "Dsc",
    20: "Dsd",
    21: "Dwa",
    22: "Dwb",
    23: "Dwc",
    24: "Dwd",
    25: "Dfa",
    26: "Dfb",
    27: "Dfc",
    28: "Dfd",
    29: "ET",
    30: "EF",
}

KOPPEN_METADATA: Dict[str, Dict[str, str]] = {
    "Af": {
        "name": "Tropical Rainforest",
        "group": "Tropical (A)",
        "description": "Year-round high humidity and precipitation with consistently warm temperatures; high atmospheric moisture availability for AWG condensation.",
    },
    "Am": {
        "name": "Tropical Monsoon",
        "group": "Tropical (A)",
        "description": "Pronounced monsoon wet season and brief dry season; strong seasonal humidity spikes favorable for coastal and western-ghat AWG operation.",
    },
    "Aw": {
        "name": "Tropical Savanna (Dry Winter)",
        "group": "Tropical (A)",
        "description": "Warm tropical climate with distinct wet monsoon and dry winter seasons; AWG yield varies strongly between humid monsoon and dry winter months.",
    },
    "BWh": {
        "name": "Hot Desert",
        "group": "Arid (B)",
        "description": "Hot arid climate with low mean relative humidity and high solar irradiance; requires lower evaporator temperatures to cross the dew point.",
    },
    "BWk": {
        "name": "Cold Desert",
        "group": "Arid (B)",
        "description": "High-altitude or continental cold arid region with low absolute moisture content and large diurnal temperature swings.",
    },
    "BSh": {
        "name": "Hot Semi-Arid (Steppe)",
        "group": "Arid (B)",
        "description": "Semi-arid hot region with moderate seasonal moisture during monsoon; thermal management on Thot/Th,TEC is critical during summer.",
    },
    "BSk": {
        "name": "Cold Semi-Arid (Steppe)",
        "group": "Arid (B)",
        "description": "Cool semi-arid climate with low winter humidity and moderate summer moisture availability.",
    },
    "Csa": {
        "name": "Mediterranean Hot Summer",
        "group": "Temperate (C)",
        "description": "Dry warm summers and wetter mild winters.",
    },
    "Cwa": {
        "name": "Humid Subtropical (Dry Winter)",
        "group": "Temperate (C)",
        "description": "Dominant across the Indo-Gangetic plain and northern India: hot pre-monsoon summers, humid monsoons, and cool dry winters.",
    },
    "Cwb": {
        "name": "Subtropical Highland (Dry Winter)",
        "group": "Temperate (C)",
        "description": "Elevated Himalayan foothills and plateaus with mild summers and cool dry winters; lower atmospheric pressure affects specific humidity.",
    },
    "Cfa": {
        "name": "Humid Subtropical",
        "group": "Temperate (C)",
        "description": "Humid temperate climate without a pronounced dry season.",
    },
    "Cfb": {
        "name": "Temperate Oceanic",
        "group": "Temperate (C)",
        "description": "Mild temperatures and persistent year-round moisture.",
    },
    "Dwb": {
        "name": "Monsoon-Influenced Warm-Summer Continental",
        "group": "Continental (D)",
        "description": "High-elevation mountain valleys with cold dry winters and mild summers.",
    },
    "Dwc": {
        "name": "Subarctic (Dry Winter)",
        "group": "Continental (D)",
        "description": "Cold Himalayan subalpine zone; frost risk on evaporator coils below 0 °C.",
    },
    "Dfb": {
        "name": "Warm-Summer Humid Continental",
        "group": "Continental (D)",
        "description": "Cool continental highland climate with seasonal precipitation.",
    },
    "Dfc": {
        "name": "Subarctic",
        "group": "Continental (D)",
        "description": "Cold high-elevation climate with significant coil icing considerations.",
    },
    "ET": {
        "name": "Alpine / Polar Tundra",
        "group": "Polar / Alpine (E)",
        "description": "High Himalayan altitude zone with low ambient temperatures and low saturation vapor capacity.",
    },
    "EF": {
        "name": "Ice Cap",
        "group": "Polar / Alpine (E)",
        "description": "Perpetual freezing conditions unsuitable for standard liquid-phase condensation AWG.",
    },
}


@dataclass
class KoppenLookupResult:
    """Result of geospatial Köppen-Geiger climate lookup."""

    available: bool
    code: str
    name: str
    group: str
    description: str
    source: str
    grid_lat: Optional[float] = None
    grid_lon: Optional[float] = None


def _find_koppen_dataset() -> Optional[Path]:
    """Return the first existing local Köppen geospatial dataset path."""
    for path in KOPPEN_CANDIDATE_PATHS:
        if path.exists() and path.is_file():
            return path
    return None


def _lookup_from_npz(path: Path, lat: float, lon: float) -> Tuple[Optional[str], Optional[float], Optional[float]]:
    """Lookup nearest valid grid cell from an .npz array (lats, lons, grid)."""
    with np.load(path, allow_pickle=False) as data:
        lats = data["lats"]
        lons = data["lons"]
        grid = data["grid"]

    lat_idx = int(np.argmin(np.abs(lats - lat)))
    lon_idx = int(np.argmin(np.abs(lons - lon)))
    raw_val = int(grid[lat_idx, lon_idx])

    # If exact cell is ocean (0), search small 3x3 neighborhood for nearest land cell
    if raw_val == 0:
        best_dist = float("inf")
        best_val = 0
        best_lat_idx, best_lon_idx = lat_idx, lon_idx
        for di in range(-2, 3):
            for dj in range(-2, 3):
                ni, nj = lat_idx + di, lon_idx + dj
                if 0 <= ni < len(lats) and 0 <= nj < len(lons):
                    val = int(grid[ni, nj])
                    if val > 0:
                        dist = (float(lats[ni]) - lat) ** 2 + (float(lons[nj]) - lon) ** 2
                        if dist < best_dist:
                            best_dist = dist
                            best_val = val
                            best_lat_idx, best_lon_idx = ni, nj
        raw_val = best_val
        lat_idx, lon_idx = best_lat_idx, best_lon_idx

    code = BECK_ID_TO_CODE.get(raw_val)
    return code, float(lats[lat_idx]), float(lons[lon_idx])


def _lookup_from_csv(path: Path, lat: float, lon: float) -> Tuple[Optional[str], Optional[float], Optional[float]]:
    """Lookup nearest coordinate row from a CSV geospatial table (lat, lon, code)."""
    df = pd.read_csv(path)
    lat_col = next((c for c in df.columns if c.lower() in ("lat", "latitude")), None)
    lon_col = next((c for c in df.columns if c.lower() in ("lon", "lng", "longitude")), None)
    code_col = next((c for c in df.columns if c.lower() in ("code", "koppen", "koppen_code", "cls")), None)
    if not (lat_col and lon_col and code_col):
        return None, None, None

    dist2 = (df[lat_col] - lat) ** 2 + (df[lon_col] - lon) ** 2
    idx = int(dist2.idxmin())
    if float(dist2.loc[idx]) > 4.0:  # > 2 degrees away from any dataset point
        return None, None, None
    row = df.loc[idx]
    val = row[code_col]
    if str(val).isdigit():
        code = BECK_ID_TO_CODE.get(int(val))
    else:
        code = str(val).strip()
    return code, float(row[lat_col]), float(row[lon_col])


def _lookup_from_geotiff(path: Path, lat: float, lon: float) -> Tuple[Optional[str], Optional[float], Optional[float]]:
    """Lookup coordinate in a GeoTIFF raster if rasterio is installed."""
    try:
        import rasterio
    except ImportError:
        return None, None, None

    with rasterio.open(path) as src:
        vals = list(src.sample([(lon, lat)]))
        if not vals:
            return None, None, None
        raw_val = int(vals[0][0])
        return BECK_ID_TO_CODE.get(raw_val), lat, lon


def lookup_koppen_climate(lat: float, lon: float) -> KoppenLookupResult:
    """
    Retrieve location-based Köppen-Geiger climate classification from local geospatial data.
    Never guesses from current weather.
    """
    dataset_path = _find_koppen_dataset()
    if dataset_path is None:
        return KoppenLookupResult(
            available=False,
            code="Unavailable",
            name="Climate classification unavailable",
            group="Geospatial Dataset Missing",
            description=(
                "No geospatial Köppen-Geiger dataset found in data/. "
                "Place Beck_KG_V1_present_0p5.tif, koppen_india_0p1.npz, or koppen_geiger_0p5.csv "
                "in data/ to enable coordinate-based lookup."
            ),
            source="None",
        )

    code: Optional[str] = None
    grid_lat: Optional[float] = None
    grid_lon: Optional[float] = None

    try:
        suffix = dataset_path.suffix.lower()
        if suffix == ".npz":
            code, grid_lat, grid_lon = _lookup_from_npz(dataset_path, lat, lon)
        elif suffix == ".csv":
            code, grid_lat, grid_lon = _lookup_from_csv(dataset_path, lat, lon)
        elif suffix in (".tif", ".tiff"):
            code, grid_lat, grid_lon = _lookup_from_geotiff(dataset_path, lat, lon)
    except Exception as exc:
        return KoppenLookupResult(
            available=False,
            code="Unavailable",
            name="Climate classification unavailable",
            group="Lookup Error",
            description=f"Failed reading geospatial dataset {dataset_path.name}: {exc}",
            source=dataset_path.name,
        )

    if not code:
        return KoppenLookupResult(
            available=False,
            code="Unavailable",
            name="Climate classification unavailable",
            group="Off-Grid / Ocean",
            description="Selected coordinates do not map to a valid land climate cell in the geospatial dataset.",
            source=dataset_path.name,
            grid_lat=grid_lat,
            grid_lon=grid_lon,
        )

    meta = KOPPEN_METADATA.get(
        code,
        {
            "name": f"Köppen Class {code}",
            "group": f"Group {code[0]}",
            "description": f"Köppen-Geiger climate zone {code} from geospatial raster.",
        },
    )
    return KoppenLookupResult(
        available=True,
        code=code,
        name=meta["name"],
        group=meta["group"],
        description=meta["description"],
        source=dataset_path.name,
        grid_lat=grid_lat,
        grid_lon=grid_lon,
    )
