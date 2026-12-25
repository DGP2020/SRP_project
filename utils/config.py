"""Application-wide configuration, constants, dataset schema, and operating metadata."""

from pathlib import Path
from typing import Dict, Any, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
ASSETS_DIR = PROJECT_ROOT / "assets"
MODELS_DIR = PROJECT_ROOT / "models"
ARTIFACTS_DIR = MODELS_DIR / "artifacts"

# Candidate paths where the active reference dataset might be placed (cleaned dataset preferred)
DATASET_CANDIDATE_PATHS: List[Path] = [
    DATA_DIR / "AWG_Dataset_clean.csv",
    PROJECT_ROOT / "AWG_Dataset_clean.csv",
    DATA_DIR / "AWG_Dataset.csv",
    PROJECT_ROOT / "AWG_Dataset.csv",
]

# Default geospatial Koppen-Geiger raster/grid file locations
KOPPEN_CANDIDATE_PATHS: List[Path] = [
    DATA_DIR / "koppen_india_0p1.npz",
    DATA_DIR / "koppen_global_0p5.npz",
    DATA_DIR / "Beck_KG_V1_present_0p5.tif",
    DATA_DIR / "koppen_geiger_0p5.csv",
]

APP_TITLE = "ATMOSPHERIC WATER GENERATOR DIGITAL TWIN"
APP_SUBTITLE = "Industrial Telemetry, Thermodynamic Validation & Explainable AI Platform"

# Default initial location: New Delhi / Central India view
DEFAULT_LOCATION = {
    "name": "Nagpur, Maharashtra, India",
    "lat": 21.1458,
    "lon": 79.0882,
    "admin1": "Maharashtra",
    "country": "India",
}

INDIA_MAP_CENTER = [22.5937, 78.9629]
INDIA_MAP_ZOOM = 5

# Exact original 14 columns expected in AWG_Dataset.csv
ORIGINAL_DATASET_COLUMNS: List[str] = [
    "Month",
    "Day",
    "Solar hours",
    "Tevp",
    "Thot",
    "Tcold",
    "Th,TEC",
    "Solar Radiation, I (W/m2)",
    "Ambient Temperature, Ta (oC)",
    "Humidity, RH (%)",
    "Wind speed (m/s)",
    "Absolute pressure (mm of Hg)",
    "Dew point Temperature (oC)",
    "Water out put (litre)",
]

# Canonical clean column mapping
COLUMN_RENAME_MAP: Dict[str, str] = {
    "Month": "month",
    "Day": "day",
    "Solar hours": "solar_hours",
    "Tevp": "Tevp",
    "Thot": "Thot",
    "Tcold": "Tcold",
    "Th,TEC": "Th_TEC",
    "Solar Radiation, I (W/m2)": "solar_radiation",
    "Ambient Temperature, Ta (oC)": "ambient_temp",
    "Humidity, RH (%)": "relative_humidity",
    "Wind speed (m/s)": "wind_speed",
    "Absolute pressure (mm of Hg)": "pressure_mmhg",
    "Dew point Temperature (oC)": "dew_point",
    "Water out put (litre)": "water_output",
}

# Exact machine knob parameters required by the specification
MACHINE_PARAMETERS: Dict[str, Dict[str, Any]] = {
    "Tevp": {
        "label": "Evaporator Temperature",
        "variable": "Tevp",
        "unit": "°C",
        "default": 6.0,
        "min": -10.0,
        "max": 25.0,
        "step": 0.5,
        "color": "#0284c7",
        "glow": "rgba(2, 132, 199, 0.22)",
        "description": "Evaporator coil surface temperature where moisture condenses.",
    },
    "Thot": {
        "label": "Hot-Side Temperature",
        "variable": "Thot",
        "unit": "°C",
        "default": 42.0,
        "min": 20.0,
        "max": 75.0,
        "step": 0.5,
        "color": "#ea580c",
        "glow": "rgba(234, 88, 12, 0.22)",
        "description": "Condenser / hot-side heat rejection temperature.",
    },
    "Tcold": {
        "label": "Cold-Side Temperature",
        "variable": "Tcold",
        "unit": "°C",
        "default": 10.0,
        "min": -5.0,
        "max": 28.0,
        "step": 0.5,
        "color": "#0d9488",
        "glow": "rgba(13, 148, 136, 0.22)",
        "description": "Cold-side heat sink / cooling surface temperature.",
    },
    "Th_TEC": {
        "label": "TEC Hot-Side Temperature",
        "variable": "Th,TEC",
        "unit": "°C",
        "default": 48.0,
        "min": 25.0,
        "max": 85.0,
        "step": 0.5,
        "color": "#dc2626",
        "glow": "rgba(220, 38, 38, 0.22)",
        "description": "Thermoelectric cooler (TEC) hot-junction temperature.",
    },
}

# Physical conversion constants
HPA_TO_MMHG = 0.75006156130264  # 1 hPa = 0.75006156 mmHg (1 atm = 1013.25 hPa = 760 mmHg)
MMHG_TO_PA = 133.322387415
KMH_TO_MS = 1.0 / 3.6

# Trustworthiness & comparison configuration
DEFAULT_AGREEMENT_THRESHOLDS = {
    "high_pct": 15.0,       # <= 15% deviation -> HIGH AGREEMENT
    "moderate_pct": 35.0,   # <= 35% deviation -> MODERATE AGREEMENT
    "zero_abs_tol": 0.05,   # litre tolerance when thermodynamic prediction is near zero
}

# Open-Meteo endpoints
OPEN_METEO_GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
