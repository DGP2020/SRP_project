"""Engineering Design & Operations backend service contracts, simulated filament model, and zero-fabrication defaults."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from utils.config import ARTIFACTS_DIR, COLUMN_RENAME_MAP, DATA_DIR

PENDING_STATUS_LABEL = "ENGINEERING BACKEND INTEGRATION PENDING"
VALID_TIME_RANGES: Tuple[str, ...] = ("Hourly", "Daily", "Weekly", "Monthly")

DESIGN_PARAMETER_SPECS: Tuple[Dict[str, str], ...] = (
    {
        "key": "Tevp",
        "label": "Evaporator Temperature (Tevp)",
        "category": "thermal",
        "unit": "°C",
        "machine_key": "Tevp",
    },
    {
        "key": "Thot",
        "label": "Hot-Side Temperature (Thot)",
        "category": "thermal",
        "unit": "°C",
        "machine_key": "Thot",
    },
    {
        "key": "Tcold",
        "label": "Cold-Side Temperature (Tcold)",
        "category": "thermal",
        "unit": "°C",
        "machine_key": "Tcold",
    },
    {
        "key": "Th_TEC",
        "label": "TEC Hot-Side Temperature (Th,TEC)",
        "category": "thermal",
        "unit": "°C",
        "machine_key": "Th_TEC",
    },
    {
        "key": "ambient_temp",
        "label": "Ambient Temperature",
        "category": "environmental",
        "unit": "°C",
        "weather_key": "ambient_temp_c",
    },
    {
        "key": "relative_humidity",
        "label": "Relative Humidity",
        "category": "environmental",
        "unit": "%",
        "weather_key": "relative_humidity_pct",
    },
    {
        "key": "solar_radiation",
        "label": "Solar Radiation",
        "category": "environmental",
        "unit": "W/m²",
        "weather_key": "solar_radiation_wm2",
    },
    {
        "key": "wind_speed",
        "label": "Wind Speed",
        "category": "environmental",
        "unit": "m/s",
        "weather_key": "wind_speed_ms",
    },
    {
        "key": "pressure_mmhg",
        "label": "Barometric Pressure",
        "category": "environmental",
        "unit": "mmHg",
        "weather_key": "pressure_mmhg",
    },
)

FILAMENT_MATERIALS: Dict[str, Dict[str, Any]] = {
    "copper_c11000": {
        "material_id": "copper_c11000",
        "name": "Copper C11000 (ETP Hydrophilic)",
        "thermal_conductivity_w_mk": 388.0,
        "density_kg_m3": 8940,
        "wettability_index": 0.92,
        "corrosion_grade": "Coated Good",
        "max_temp_c": 120.0,
        "min_length_m": 0.80,
        "max_length_m": 3.20,
        "recommended_min_m": 1.20,
        "recommended_max_m": 2.10,
        "recommended_length_m": 1.60,
        "diameter_mm": 6.0,
        "step_m": 0.05,
    },
    "aluminum_6061": {
        "material_id": "aluminum_6061",
        "name": "Aluminum 6061-T6 (Anodized)",
        "thermal_conductivity_w_mk": 167.0,
        "density_kg_m3": 2700,
        "wettability_index": 0.88,
        "corrosion_grade": "Anodized Very Good",
        "max_temp_c": 110.0,
        "min_length_m": 1.10,
        "max_length_m": 4.20,
        "recommended_min_m": 1.70,
        "recommended_max_m": 2.90,
        "recommended_length_m": 2.25,
        "diameter_mm": 6.0,
        "step_m": 0.05,
    },
    "stainless_316l": {
        "material_id": "stainless_316l",
        "name": "Stainless Steel 316L (Potable-Grade)",
        "thermal_conductivity_w_mk": 16.3,
        "density_kg_m3": 8000,
        "wettability_index": 0.78,
        "corrosion_grade": "Excellent (Food-Grade)",
        "max_temp_c": 150.0,
        "min_length_m": 2.20,
        "max_length_m": 7.50,
        "recommended_min_m": 3.40,
        "recommended_max_m": 5.40,
        "recommended_length_m": 4.30,
        "diameter_mm": 6.0,
        "step_m": 0.05,
    },
    "brass_c26000": {
        "material_id": "brass_c26000",
        "name": "Brass C26000 (Antimicrobial)",
        "thermal_conductivity_w_mk": 120.0,
        "density_kg_m3": 8530,
        "wettability_index": 0.85,
        "corrosion_grade": "Very Good (Antimicrobial)",
        "max_temp_c": 125.0,
        "min_length_m": 1.30,
        "max_length_m": 4.80,
        "recommended_min_m": 2.00,
        "recommended_max_m": 3.30,
        "recommended_length_m": 2.60,
        "diameter_mm": 6.0,
        "step_m": 0.05,
    },
    "titanium_gr2": {
        "material_id": "titanium_gr2",
        "name": "Titanium Grade 2 (Marine CP-Ti)",
        "thermal_conductivity_w_mk": 21.9,
        "density_kg_m3": 4510,
        "wettability_index": 0.82,
        "corrosion_grade": "Superior (Marine-Grade)",
        "max_temp_c": 180.0,
        "min_length_m": 2.00,
        "max_length_m": 6.80,
        "recommended_min_m": 3.00,
        "recommended_max_m": 4.80,
        "recommended_length_m": 3.85,
        "diameter_mm": 6.0,
        "step_m": 0.05,
    },
}


@dataclass
class EngineeringBackendStatus:
    is_connected: bool
    status_label: str
    backend_name: str
    backend_version: str
    message: str
    capabilities: Dict[str, bool] = field(default_factory=dict)


@dataclass
class ParameterLimitSpec:
    key: str
    label: str
    category: str
    unit: str
    current_value: Optional[float]
    min_permissible: Optional[float]
    max_permissible: Optional[float]
    recommended_min: Optional[float]
    recommended_max: Optional[float]
    status: str
    source_note: str


@dataclass
class DesignParametersResult:
    available: bool
    status_label: str
    message: str
    parameters: List[ParameterLimitSpec] = field(default_factory=list)


@dataclass
class ConstraintCheck:
    constraint_id: str
    name: str
    status: str
    detail: str
    actual_value: Optional[float]
    limit_description: str


@dataclass
class ConstraintValidationResult:
    available: bool
    status_label: str
    overall_valid: Optional[bool]
    checks: List[ConstraintCheck] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


@dataclass
class EquationDetail:
    equation_name: str
    equation_expr: str
    inputs: Dict[str, Any]
    result_value: Optional[float]
    unit: str
    assumptions: str
    status: str


@dataclass
class FilamentDesignResult:
    available: bool
    status_label: str
    message: str
    material_id: str
    material_name: str
    material_properties: Dict[str, Any]
    selected_length: float
    min_length: float
    max_length: float
    recommended_min: float
    recommended_max: float
    recommended_length: float
    unit: str
    step: float
    status: str
    is_valid_config: bool
    design_conditions: Dict[str, Any]
    predicted_water_l_h: Optional[float]
    water_delta_l_h: Optional[float]
    constraints: List[ConstraintCheck] = field(default_factory=list)
    equations: List[EquationDetail] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    is_simulated_material: bool = True


@dataclass
class LSTMMetrics:
    mae: Optional[float]
    rmse: Optional[float]
    r2: Optional[float]
    prediction_horizon: str
    model_name: str
    target_unit: str


@dataclass
class LSTMPredictionResult:
    available: bool
    lstm_predictions_available: bool
    status_label: str
    message: str
    time_range: str
    historical_df: Optional[pd.DataFrame]
    predicted_df: Optional[pd.DataFrame]
    forecast_start_timestamp: Optional[str]
    metrics: Optional[LSTMMetrics]


@dataclass
class BackendSHAPResult:
    available: bool
    status_label: str
    message: str
    model_name: str
    base_value: Optional[float]
    feature_names: List[str] = field(default_factory=list)
    global_importance_df: Optional[pd.DataFrame] = None
    summary_shap_matrix: Optional[Any] = None
    summary_feature_df: Optional[pd.DataFrame] = None
    local_explanation_df: Optional[pd.DataFrame] = None
    narratives: List[str] = field(default_factory=list)
    includes_filament_length: bool = False


def classify_parameter_status(
    value: Optional[float],
    min_val: Optional[float],
    max_val: Optional[float],
    rec_min: Optional[float],
    rec_max: Optional[float],
) -> str:
    """Classify a numeric parameter against permissible and recommended bounds."""
    if value is None or min_val is None or max_val is None:
        return "PENDING"
    if value < min_val or value > max_val:
        return "CRITICAL"
    if rec_min is not None and rec_max is not None:
        return "OK" if rec_min <= value <= rec_max else "WARN"
    return "OK"


def _compute_dew_point_c(temp_c: Optional[float], rh_pct: Optional[float]) -> Optional[float]:
    """Compute Magnus dew point (°C) when ambient temperature and RH are provided."""
    if temp_c is None or rh_pct is None or rh_pct <= 0:
        return None
    a, b = 17.625, 243.04
    gamma = math.log(max(min(rh_pct, 100.0), 1e-3) / 100.0) + (a * temp_c) / (b + temp_c)
    return round((b * gamma) / (a - gamma), 2)


def _aggregate_historical_dataset(
    time_range: str,
    context: Optional[Dict[str, Any]] = None,
) -> Optional[pd.DataFrame]:
    """Load real AWG_Dataset_clean.csv (from context or disk) and aggregate by time_range."""
    ctx = context or {}
    df: Optional[pd.DataFrame] = None

    dataset_result = ctx.get("dataset_result")
    if dataset_result is not None and getattr(dataset_result, "clean_df", None) is not None:
        df = dataset_result.clean_df.copy()
    else:
        csv_path = DATA_DIR / "AWG_Dataset_clean.csv"
        if csv_path.exists() and csv_path.is_file():
            try:
                raw = pd.read_csv(csv_path)
                rename_map = {k: v for k, v in COLUMN_RENAME_MAP.items() if k in raw.columns}
                df = raw.rename(columns=rename_map)
            except Exception:
                df = None

    if df is None or df.empty:
        return None

    numeric_cols = [
        c
        for c in ("water_output", "ambient_temp", "relative_humidity", "Tevp", "Thot", "Tcold", "Th_TEC")
        if c in df.columns
    ]
    if not numeric_cols:
        return None

    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    month_map = {
        "Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4, "May": 5, "Jun": 6,
        "Jul": 7, "Aug": 8, "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12,
    }
    if "month" in df.columns and "day" in df.columns:
        month_num = df["month"].astype(str).str.strip().map(month_map).fillna(1).astype(int)
        day_num = (
            df["day"]
            .astype(str)
            .str.extract(r"(\d+)", expand=False)
            .fillna("1")
            .astype(int)
            .clip(lower=1, upper=28)
        )
        base_dates = pd.to_datetime(
            {"year": 2025, "month": month_num, "day": day_num},
            errors="coerce",
        )
    else:
        base_dates = pd.date_range("2025-01-01", periods=len(df), freq="5min")

    df = df.copy()
    df["_ts"] = base_dates
    df = df.dropna(subset=["_ts"])
    if df.empty:
        return None

    if time_range == "Hourly":
        # Group by (date, solar_hour_bucket) or index chunks if solar_hours is present
        if "solar_hours" in df.columns:
            hour_str = df["solar_hours"].astype(str).str.extract(r"^(\d+)", expand=False).fillna("8")
            df["_bucket"] = df["_ts"].dt.strftime("%Y-%m-%d") + " " + hour_str.str.zfill(2) + ":00"
        else:
            df["_bucket"] = df["_ts"].dt.strftime("%Y-%m-%d %H:00")
        grouped = df.groupby("_bucket", sort=False)[numeric_cols].mean().reset_index()
        grouped = grouped.rename(columns={"_bucket": "timestamp"}).tail(72)
    elif time_range == "Weekly":
        df["_bucket"] = df["_ts"].dt.to_period("W").apply(lambda p: p.start_time.strftime("%Y-%m-%d"))
        grouped = df.groupby("_bucket", sort=True)[numeric_cols].mean().reset_index()
        grouped = grouped.rename(columns={"_bucket": "timestamp"})
    elif time_range == "Monthly":
        df["_bucket"] = df["_ts"].dt.strftime("%Y-%m")
        grouped = df.groupby("_bucket", sort=True)[numeric_cols].mean().reset_index()
        grouped = grouped.rename(columns={"_bucket": "timestamp"})
    else:  # Daily
        df["_bucket"] = df["_ts"].dt.strftime("%Y-%m-%d")
        grouped = df.groupby("_bucket", sort=True)[numeric_cols].mean().reset_index()
        grouped = grouped.rename(columns={"_bucket": "timestamp"})

    return grouped.reset_index(drop=True)


class EngineeringBackendInterface(ABC):
    """Abstract contract for Engineering Design & Operations backend integrations."""

    @abstractmethod
    def get_status(self) -> EngineeringBackendStatus:
        """Return backend connection status and capabilities."""

    @abstractmethod
    def get_design_parameters(self, context: Optional[Dict[str, Any]] = None) -> DesignParametersResult:
        """Return current thermal and environmental parameters with permissible bounds."""

    @abstractmethod
    def get_operating_limits(self, context: Optional[Dict[str, Any]] = None) -> DesignParametersResult:
        """Return operating limits for the 9 design parameters."""

    @abstractmethod
    def validate_design_constraints(
        self,
        params: Optional[Dict[str, Any]] = None,
        filament_length: Optional[float] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> ConstraintValidationResult:
        """Validate system-level engineering design constraints."""

    @abstractmethod
    def get_inner_filament_design(self, context: Optional[Dict[str, Any]] = None) -> FilamentDesignResult:
        """Return inner filament design specification for the current context."""

    @abstractmethod
    def update_filament_length(self, length: float, context: Optional[Dict[str, Any]] = None) -> FilamentDesignResult:
        """Re-evaluate inner filament design for an updated length."""

    @abstractmethod
    def get_filament_design_results(
        self,
        length: Optional[float] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> FilamentDesignResult:
        """Compute full filament design results, constraints, and equations."""

    @abstractmethod
    def get_equation_results(self, context: Optional[Dict[str, Any]] = None) -> List[EquationDetail]:
        """Return transparent equation evaluations for the current design."""

    @abstractmethod
    def get_lstm_predictions(
        self,
        time_range: str = "Daily",
        context: Optional[Dict[str, Any]] = None,
    ) -> LSTMPredictionResult:
        """Return LSTM forecast predictions alongside historical data."""

    @abstractmethod
    def get_shap_explanations(self, context: Optional[Dict[str, Any]] = None) -> BackendSHAPResult:
        """Return backend SHAP explainability artifacts."""


class DefaultEngineeringBackend(EngineeringBackendInterface):
    """Default zero-fabrication backend with simulated filament materials and artifact auto-discovery."""

    def get_status(self) -> EngineeringBackendStatus:
        return EngineeringBackendStatus(
            is_connected=False,
            status_label=PENDING_STATUS_LABEL,
            backend_name="DefaultEngineeringBackend",
            backend_version="0.1.0",
            message=(
                "Engineering backend operating limits, LSTM forecast artifacts, and SHAP explainability "
                "are pending integration. Simulated inner filament material models are active."
            ),
            capabilities={
                "operating_limits": False,
                "inner_filament": True,
                "equations": True,
                "lstm": False,
                "shap": False,
            },
        )

    def get_design_parameters(self, context: Optional[Dict[str, Any]] = None) -> DesignParametersResult:
        ctx = context or {}
        machine_params = ctx.get("machine_params") or {}
        weather_data = ctx.get("weather_data") or {}

        params: List[ParameterLimitSpec] = []
        for spec in DESIGN_PARAMETER_SPECS:
            raw_val: Optional[Any] = None
            if "machine_key" in spec:
                raw_val = machine_params.get(spec["machine_key"])
            elif "weather_key" in spec:
                raw_val = weather_data.get(spec["weather_key"])

            current_val = float(raw_val) if raw_val is not None else None
            params.append(
                ParameterLimitSpec(
                    key=spec["key"],
                    label=spec["label"],
                    category=spec["category"],
                    unit=spec["unit"],
                    current_value=current_val,
                    min_permissible=None,
                    max_permissible=None,
                    recommended_min=None,
                    recommended_max=None,
                    status="PENDING",
                    source_note="Live value passthrough; permissible limits pending backend integration",
                )
            )

        return DesignParametersResult(
            available=False,
            status_label=PENDING_STATUS_LABEL,
            message="Operating limits are pending engineering backend integration; live telemetry values shown.",
            parameters=params,
        )

    def get_operating_limits(self, context: Optional[Dict[str, Any]] = None) -> DesignParametersResult:
        return self.get_design_parameters(context=context)

    def validate_design_constraints(
        self,
        params: Optional[Dict[str, Any]] = None,
        filament_length: Optional[float] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> ConstraintValidationResult:
        return ConstraintValidationResult(
            available=False,
            status_label=PENDING_STATUS_LABEL,
            overall_valid=None,
            checks=[],
            warnings=[],
        )

    def get_inner_filament_design(self, context: Optional[Dict[str, Any]] = None) -> FilamentDesignResult:
        return self.get_filament_design_results(length=None, context=context)

    def update_filament_length(self, length: float, context: Optional[Dict[str, Any]] = None) -> FilamentDesignResult:
        return self.get_filament_design_results(length=length, context=context)

    def get_filament_design_results(
        self,
        length: Optional[float] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> FilamentDesignResult:
        ctx = context or {}
        requested_mat = str(ctx.get("inner_filament_material") or "copper_c11000")
        material_id = requested_mat if requested_mat in FILAMENT_MATERIALS else "copper_c11000"
        mat = FILAMENT_MATERIALS[material_id]

        if length is not None:
            selected_length = float(length)
        elif ctx.get("inner_filament_length") is not None:
            selected_length = float(ctx["inner_filament_length"])
        else:
            selected_length = float(mat["recommended_length_m"])

        min_len = float(mat["min_length_m"])
        max_len = float(mat["max_length_m"])
        rec_min = float(mat["recommended_min_m"])
        rec_max = float(mat["recommended_max_m"])
        rec_len = float(mat["recommended_length_m"])
        diameter_mm = float(mat["diameter_mm"])
        k_val = float(mat["thermal_conductivity_w_mk"])
        wettability = float(mat["wettability_index"])
        max_temp_c = float(mat["max_temp_c"])

        status = classify_parameter_status(selected_length, min_len, max_len, rec_min, rec_max)
        is_valid_config = status != "CRITICAL"
        warnings: List[str] = []
        constraints: List[ConstraintCheck] = []

        if selected_length < min_len or selected_length > max_len:
            warnings.append(
                f"Selected filament length {selected_length:.2f} m is outside permissible bounds "
                f"[{min_len:.2f}, {max_len:.2f}] m for {mat['name']}."
            )
            constraints.append(
                ConstraintCheck(
                    constraint_id="filament_length_bounds",
                    name="Filament Length Permissible Bounds",
                    status="FAIL",
                    detail=f"{selected_length:.2f} m is outside [{min_len:.2f}, {max_len:.2f}] m",
                    actual_value=selected_length,
                    limit_description=f"[{min_len:.2f}, {max_len:.2f}] m",
                )
            )
        elif status == "WARN":
            warnings.append(
                f"Selected length {selected_length:.2f} m is permissible but outside recommended range "
                f"[{rec_min:.2f}, {rec_max:.2f}] m."
            )
            constraints.append(
                ConstraintCheck(
                    constraint_id="filament_length_bounds",
                    name="Filament Length Permissible Bounds",
                    status="PASS",
                    detail=f"{selected_length:.2f} m within permissible bounds (recommended [{rec_min:.2f}, {rec_max:.2f}] m)",
                    actual_value=selected_length,
                    limit_description=f"[{min_len:.2f}, {max_len:.2f}] m",
                )
            )
        else:
            constraints.append(
                ConstraintCheck(
                    constraint_id="filament_length_bounds",
                    name="Filament Length Permissible Bounds",
                    status="PASS",
                    detail=f"{selected_length:.2f} m within optimal recommended range [{rec_min:.2f}, {rec_max:.2f}] m",
                    actual_value=selected_length,
                    limit_description=f"[{min_len:.2f}, {max_len:.2f}] m",
                )
            )

        machine_params = ctx.get("machine_params") or {}
        weather_data = ctx.get("weather_data") or {}
        tevp = float(machine_params["Tevp"]) if machine_params.get("Tevp") is not None else None
        thot = float(machine_params["Thot"]) if machine_params.get("Thot") is not None else None
        th_tec = float(machine_params["Th_TEC"]) if machine_params.get("Th_TEC") is not None else None
        ambient_temp = float(weather_data["ambient_temp_c"]) if weather_data.get("ambient_temp_c") is not None else None
        rh = float(weather_data["relative_humidity_pct"]) if weather_data.get("relative_humidity_pct") is not None else None
        dew_point = (
            float(weather_data["dew_point_c"])
            if weather_data.get("dew_point_c") is not None
            else _compute_dew_point_c(ambient_temp, rh)
        )

        # Thermal limit check: Th_TEC <= max_temp_c
        if th_tec is not None:
            if th_tec > max_temp_c:
                status = "CRITICAL"
                is_valid_config = False
                warnings.append(
                    f"TEC hot-side temperature ({th_tec:.1f} °C) exceeds material limit ({max_temp_c:.1f} °C)."
                )
                constraints.append(
                    ConstraintCheck(
                        constraint_id="material_max_temp",
                        name="Material Thermal Ceiling",
                        status="FAIL",
                        detail=f"Th_TEC {th_tec:.1f} °C exceeds {max_temp_c:.1f} °C",
                        actual_value=th_tec,
                        limit_description=f"<= {max_temp_c:.1f} °C",
                    )
                )
            else:
                constraints.append(
                    ConstraintCheck(
                        constraint_id="material_max_temp",
                        name="Material Thermal Ceiling",
                        status="PASS",
                        detail=f"Th_TEC {th_tec:.1f} °C <= {max_temp_c:.1f} °C",
                        actual_value=th_tec,
                        limit_description=f"<= {max_temp_c:.1f} °C",
                    )
                )

        # Subcooling check: Tevp < dew_point
        subcooling_c: Optional[float] = None
        if tevp is not None and dew_point is not None:
            subcooling_c = round(dew_point - tevp, 3)
            if tevp < dew_point:
                constraints.append(
                    ConstraintCheck(
                        constraint_id="subcooling_condensation",
                        name="Subcooling Condensation Condition",
                        status="PASS",
                        detail=f"Tevp ({tevp:.1f} °C) < Dew Point ({dew_point:.1f} °C); ΔT = {subcooling_c:.1f} °C",
                        actual_value=subcooling_c,
                        limit_description="Tevp < Dew Point",
                    )
                )
            else:
                if status == "OK":
                    status = "WARN"
                warnings.append(
                    f"Evaporator temperature ({tevp:.1f} °C) is at or above dew point ({dew_point:.1f} °C); "
                    "condensation driving potential is zero."
                )
                constraints.append(
                    ConstraintCheck(
                        constraint_id="subcooling_condensation",
                        name="Subcooling Condensation Condition",
                        status="WARN",
                        detail=f"Tevp ({tevp:.1f} °C) >= Dew Point ({dew_point:.1f} °C)",
                        actual_value=subcooling_c,
                        limit_description="Tevp < Dew Point",
                    )
                )

        # Equations (all transparently labeled as Simulated Material Model)
        surface_area_m2 = math.pi * (diameter_mm / 1000.0) * selected_length
        conductive_index_wk = (k_val * surface_area_m2) / max(selected_length, 1e-6)

        equations: List[EquationDetail] = [
            EquationDetail(
                equation_name="Filament Condensation Surface Area",
                equation_expr="A = π × (D / 1000) × L",
                inputs={"D_mm": diameter_mm, "L_m": round(selected_length, 3)},
                result_value=round(surface_area_m2, 5),
                unit="m²",
                assumptions="Cylindrical smooth-tube approximation; Simulated Material Model",
                status="Simulated Material Model",
            ),
            EquationDetail(
                equation_name="Conductive Heat Transfer Index",
                equation_expr="G_cond = (k × A) / L",
                inputs={"k_W_mK": k_val, "A_m2": round(surface_area_m2, 5), "L_m": round(selected_length, 3)},
                result_value=round(conductive_index_wk, 4),
                unit="W/K",
                assumptions="Steady-state 1D radial-axial conduction proxy; Simulated Material Model",
                status="Simulated Material Model",
            ),
        ]

        if thot is not None and tevp is not None:
            equations.append(
                EquationDetail(
                    equation_name="Thermal Lift",
                    equation_expr="ΔT_lift = Thot - Tevp",
                    inputs={"Thot_C": thot, "Tevp_C": tevp},
                    result_value=round(thot - tevp, 2),
                    unit="°C",
                    assumptions="Bulk evaporator-to-condenser temperature span; Simulated Material Model",
                    status="Simulated Material Model",
                )
            )

        if subcooling_c is not None:
            equations.append(
                EquationDetail(
                    equation_name="Subcooling Driving Potential",
                    equation_expr="ΔT_sub = T_dew - Tevp",
                    inputs={"T_dew_C": dew_point, "Tevp_C": tevp},
                    result_value=round(subcooling_c, 2),
                    unit="°C",
                    assumptions="Positive subcooling drives vapor-to-liquid phase change; Simulated Material Model",
                    status="Simulated Material Model",
                )
            )

        # Simulated condensation yield estimate (when subcooling & length are positive)
        predicted_water_l_h: Optional[float] = None
        water_delta_l_h: Optional[float] = None
        if subcooling_c is not None:
            driving = max(0.0, subcooling_c)
            k_factor = min(1.25, 0.70 + 0.12 * math.log10(max(k_val, 1.0)))
            base_yield_at = lambda length_m: round(
                driving * (math.pi * (diameter_mm / 1000.0) * length_m) * wettability * k_factor * 1.45,
                4,
            )
            predicted_water_l_h = base_yield_at(selected_length)
            water_delta_l_h = round(predicted_water_l_h - base_yield_at(rec_len), 4)
            equations.append(
                EquationDetail(
                    equation_name="Simulated Condensation Yield Proxy",
                    equation_expr="m_w ≈ ΔT_sub × A × η_wet × f(k) × C_sim",
                    inputs={
                        "ΔT_sub_C": round(driving, 2),
                        "A_m2": round(surface_area_m2, 5),
                        "η_wet": wettability,
                        "f_k": round(k_factor, 3),
                    },
                    result_value=predicted_water_l_h,
                    unit="L/h",
                    assumptions="Simulated Material Model proxy; replaced when physical backend model connects",
                    status="Simulated Material Model",
                )
            )

        return FilamentDesignResult(
            available=True,
            status_label="SIMULATED MATERIAL MODEL",
            message=f"Simulated material model active for {mat['name']} at {selected_length:.2f} m.",
            material_id=material_id,
            material_name=mat["name"],
            material_properties=dict(mat),
            selected_length=round(selected_length, 3),
            min_length=min_len,
            max_length=max_len,
            recommended_min=rec_min,
            recommended_max=rec_max,
            recommended_length=rec_len,
            unit="m",
            step=float(mat["step_m"]),
            status=status,
            is_valid_config=is_valid_config,
            design_conditions={
                "Tevp": tevp,
                "Thot": thot,
                "Th_TEC": th_tec,
                "ambient_temp_c": ambient_temp,
                "relative_humidity_pct": rh,
                "dew_point_c": dew_point,
                "subcooling_c": subcooling_c,
            },
            predicted_water_l_h=predicted_water_l_h,
            water_delta_l_h=water_delta_l_h,
            constraints=constraints,
            equations=equations,
            warnings=warnings,
            is_simulated_material=True,
        )

    def get_equation_results(self, context: Optional[Dict[str, Any]] = None) -> List[EquationDetail]:
        return self.get_filament_design_results(length=None, context=context).equations

    def get_lstm_predictions(
        self,
        time_range: str = "Daily",
        context: Optional[Dict[str, Any]] = None,
    ) -> LSTMPredictionResult:
        resolved_range = time_range if time_range in VALID_TIME_RANGES else "Daily"
        pred_csv = ARTIFACTS_DIR / "lstm_predictions.csv"
        meta_json = ARTIFACTS_DIR / "lstm_metadata.json"

        historical_df = _aggregate_historical_dataset(resolved_range, context=context)

        if pred_csv.exists() and meta_json.exists():
            try:
                pred_df = pd.read_csv(pred_csv)
                meta = json.loads(meta_json.read_text(encoding="utf-8"))
                metrics = LSTMMetrics(
                    mae=meta.get("mae"),
                    rmse=meta.get("rmse"),
                    r2=meta.get("r2"),
                    prediction_horizon=str(meta.get("prediction_horizon", resolved_range)),
                    model_name=str(meta.get("model_name", "LSTM")),
                    target_unit=str(meta.get("target_unit", "L/h")),
                )
                forecast_start = (
                    str(pred_df["timestamp"].iloc[0])
                    if "timestamp" in pred_df.columns and not pred_df.empty
                    else meta.get("forecast_start_timestamp")
                )
                return LSTMPredictionResult(
                    available=True,
                    lstm_predictions_available=True,
                    status_label="LSTM ACTIVE",
                    message=f"Loaded LSTM forecast artifacts ({resolved_range}).",
                    time_range=resolved_range,
                    historical_df=historical_df,
                    predicted_df=pred_df,
                    forecast_start_timestamp=forecast_start,
                    metrics=metrics,
                )
            except Exception as exc:
                return LSTMPredictionResult(
                    available=historical_df is not None and not historical_df.empty,
                    lstm_predictions_available=False,
                    status_label=PENDING_STATUS_LABEL,
                    message=f"Failed to load LSTM artifacts ({exc}); showing historical dataset only.",
                    time_range=resolved_range,
                    historical_df=historical_df,
                    predicted_df=None,
                    forecast_start_timestamp=None,
                    metrics=None,
                )

        return LSTMPredictionResult(
            available=historical_df is not None and not historical_df.empty,
            lstm_predictions_available=False,
            status_label=PENDING_STATUS_LABEL,
            message=(
                "LSTM forecast artifacts (models/artifacts/lstm_predictions.csv & lstm_metadata.json) "
                "are pending backend integration. Real historical dataset trends are displayed."
            ),
            time_range=resolved_range,
            historical_df=historical_df,
            predicted_df=None,
            forecast_start_timestamp=None,
            metrics=None,
        )

    def get_shap_explanations(self, context: Optional[Dict[str, Any]] = None) -> BackendSHAPResult:
        shap_meta_path = ARTIFACTS_DIR / "lstm_shap_metadata.json"
        if shap_meta_path.exists():
            try:
                meta = json.loads(shap_meta_path.read_text(encoding="utf-8"))
                return BackendSHAPResult(
                    available=True,
                    status_label="SHAP ACTIVE",
                    message="Loaded backend SHAP explanations.",
                    model_name=str(meta.get("model_name", "LSTM-SHAP")),
                    base_value=meta.get("base_value"),
                    feature_names=list(meta.get("feature_names", [])),
                    narratives=list(meta.get("narratives", [])),
                    includes_filament_length=bool(meta.get("includes_filament_length", False)),
                )
            except Exception:
                pass

        return BackendSHAPResult(
            available=False,
            status_label=PENDING_STATUS_LABEL,
            message="Engineering backend SHAP explainability artifacts are pending integration.",
            model_name="Pending Backend SHAP",
            base_value=None,
            feature_names=[],
            includes_filament_length=False,
        )


_ACTIVE_ENGINEERING_BACKEND: EngineeringBackendInterface = DefaultEngineeringBackend()


def get_active_engineering_backend() -> EngineeringBackendInterface:
    """Return the currently active engineering backend instance."""
    return _ACTIVE_ENGINEERING_BACKEND


def set_active_engineering_backend(backend: Optional[EngineeringBackendInterface]) -> None:
    """Set the active engineering backend, or reset to DefaultEngineeringBackend when None."""
    global _ACTIVE_ENGINEERING_BACKEND
    _ACTIVE_ENGINEERING_BACKEND = backend if backend is not None else DefaultEngineeringBackend()


def get_design_parameters(context: Optional[Dict[str, Any]] = None) -> DesignParametersResult:
    return get_active_engineering_backend().get_design_parameters(context=context)


def get_operating_limits(context: Optional[Dict[str, Any]] = None) -> DesignParametersResult:
    return get_active_engineering_backend().get_operating_limits(context=context)


def validate_design_constraints(
    params: Optional[Dict[str, Any]] = None,
    filament_length: Optional[float] = None,
    context: Optional[Dict[str, Any]] = None,
) -> ConstraintValidationResult:
    return get_active_engineering_backend().validate_design_constraints(
        params=params,
        filament_length=filament_length,
        context=context,
    )


def get_inner_filament_design(context: Optional[Dict[str, Any]] = None) -> FilamentDesignResult:
    return get_active_engineering_backend().get_inner_filament_design(context=context)


def update_filament_length(length: float, context: Optional[Dict[str, Any]] = None) -> FilamentDesignResult:
    return get_active_engineering_backend().update_filament_length(length=length, context=context)


def get_filament_design_results(
    length: Optional[float] = None,
    context: Optional[Dict[str, Any]] = None,
) -> FilamentDesignResult:
    return get_active_engineering_backend().get_filament_design_results(length=length, context=context)


def get_equation_results(context: Optional[Dict[str, Any]] = None) -> List[EquationDetail]:
    return get_active_engineering_backend().get_equation_results(context=context)


def get_lstm_predictions(
    time_range: str = "Daily",
    context: Optional[Dict[str, Any]] = None,
) -> LSTMPredictionResult:
    return get_active_engineering_backend().get_lstm_predictions(time_range=time_range, context=context)


def get_shap_explanations(context: Optional[Dict[str, Any]] = None) -> BackendSHAPResult:
    return get_active_engineering_backend().get_shap_explanations(context=context)
