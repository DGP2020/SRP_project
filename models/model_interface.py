"""
Model Integration Interface for the AWG Digital Twin.

INSTRUCTIONS FOR TEAMMATE INTEGRATING THE TRAINED ML MODEL:
1. Place your trained model artifact(s) inside: models/artifacts/
   (e.g., models/artifacts/awg_model.joblib or .pkl, plus optional scaler.joblib / metadata.json)
2. Implement or update `TeammateAWGModelAdapter` below (especially `_load_artifacts` and `_predict_raw`).
3. Ensure `REQUIRED_FEATURES` matches the exact feature order expected by your trained model.
4. No frontend or UI files need to be modified!
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache
import json
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from utils.config import ARTIFACTS_DIR


# Canonical feature dictionary keys passed by the frontend
DEFAULT_MODEL_FEATURE_SCHEMA: List[Dict[str, str]] = [
    {"key": "Tevp", "dataset_col": "Tevp", "unit": "°C", "source": "Machine Knob 1"},
    {"key": "Thot", "dataset_col": "Thot", "unit": "°C", "source": "Machine Knob 2"},
    {"key": "Tcold", "dataset_col": "Tcold", "unit": "°C", "source": "Machine Knob 3"},
    {"key": "Th_TEC", "dataset_col": "Th,TEC", "unit": "°C", "source": "Machine Knob 4"},
    {"key": "solar_radiation", "dataset_col": "Solar Radiation, I (W/m2)", "unit": "W/m²", "source": "Open-Meteo API"},
    {"key": "ambient_temp", "dataset_col": "Ambient Temperature, Ta (oC)", "unit": "°C", "source": "Open-Meteo API"},
    {"key": "relative_humidity", "dataset_col": "Humidity, RH (%)", "unit": "%", "source": "Open-Meteo API"},
    {"key": "wind_speed", "dataset_col": "Wind speed (m/s)", "unit": "m/s", "source": "Open-Meteo API"},
    {"key": "pressure_mmhg", "dataset_col": "Absolute pressure (mm of Hg)", "unit": "mmHg", "source": "Open-Meteo API"},
    {"key": "dew_point", "dataset_col": "Dew point Temperature (oC)", "unit": "°C", "source": "Open-Meteo API"},
]

TARGET_VARIABLE_NAME = "Water out put (litre)"


@dataclass
class ModelStatus:
    """Reports current availability and metadata of the ML model."""

    is_connected: bool
    status_badge: str
    model_name: str
    model_version: str
    target_variable: str = TARGET_VARIABLE_NAME
    expected_features: List[str] = field(default_factory=list)
    artifact_path: Optional[str] = None
    message: str = ""
    output_semantics: str = "unknown"  # "rate_l_per_h" | "per_interval_l" | "cumulative_l" | "unknown"
    measurement_interval_hours: Optional[float] = None
    validated_feature_bounds: Dict[str, Dict[str, float]] = field(default_factory=dict)


@dataclass
class PredictionOutput:
    """Standardized response returned by any AWGModelInterface implementation."""

    success: bool
    predicted_water_litres: Optional[float]
    status_label: str
    message: str
    features_used: Dict[str, float] = field(default_factory=dict)
    raw_model_object: Any = None


@dataclass
class PredictionDiagnostics:
    """Detailed physics-residual decomposition and uncertainty bounds for a single prediction."""

    prediction_l_per_h: float
    model_mode: str
    physics_baseline_l_per_h: Optional[float] = None
    raw_residual_l_per_h: Optional[float] = None
    applied_residual_l_per_h: Optional[float] = None
    psychro_cap_l_per_h: Optional[float] = None
    conformal_q90_l_per_h: Optional[float] = None
    interval_low_l_per_h: Optional[float] = None
    interval_high_l_per_h: Optional[float] = None
    is_ood: bool = False
    ood_features: List[str] = field(default_factory=list)


class AWGModelInterface(ABC):
    """Abstract contract that any AWG ML model adapter must satisfy."""

    @abstractmethod
    def get_status(self) -> ModelStatus:
        """Return model connection status, expected features, and diagnostics."""

    @abstractmethod
    def predict_single(self, features: Dict[str, float]) -> PredictionOutput:
        """Predict 'Water out put (litre)' for one operating & environmental state."""

    @abstractmethod
    def predict_batch(self, features_df: pd.DataFrame) -> np.ndarray:
        """Vectorized batch prediction for candidate optimization & SHAP background."""

    def get_estimator_and_feature_frame(
        self, features: Dict[str, float]
    ) -> tuple[Any, Optional[pd.DataFrame]]:
        """Optional hook returning (fitted_estimator, single_row_DataFrame) for SHAP."""
        return None, None

    def get_validated_bounds(self) -> Dict[str, Dict[str, float]]:
        """Return validated operating bounds for features if exposed by the model."""
        return {}

    def get_prediction_diagnostics(
        self, features: Dict[str, float]
    ) -> Optional[PredictionDiagnostics]:
        """Return optional physics-residual decomposition and uncertainty diagnostics."""
        return None

    def get_trust_metadata(self) -> Dict[str, Any]:
        """Return optional offline calibration and surrogate fidelity metadata."""
        return {}

    def prepare_background_frame(self, background_df: pd.DataFrame) -> Optional[pd.DataFrame]:
        """Convert a cleaned dataset DataFrame into the adapter's expected feature frame."""
        return None

    def predict_rate_l_per_h(self, features_df: pd.DataFrame) -> Optional[np.ndarray]:
        """
        Convert model predictions to litres per hour ONLY when output semantics
        and measurement interval are explicitly verified by the active adapter.
        """
        status = self.get_status()
        if not status.is_connected:
            return None
        semantics = status.output_semantics
        if semantics == "rate_l_per_h":
            return self.predict_batch(features_df)
        if (
            semantics == "per_interval_l"
            and status.measurement_interval_hours is not None
            and status.measurement_interval_hours > 0
        ):
            return self.predict_batch(features_df) / float(status.measurement_interval_hours)
        return None


class PlaceholderAWGModelAdapter(AWGModelInterface):
    """
    Placeholder adapter used before the teammate's trained model is connected.

    Never fabricates predictions; clearly signals PHYSICS-BASED MODEL INTEGRATION PENDING.
    """

    def get_status(self) -> ModelStatus:
        return ModelStatus(
            is_connected=False,
            status_badge="PHYSICS-BASED MODEL INTEGRATION PENDING",
            model_name="Awaiting Teammate Physics-Based Model",
            model_version="—",
            target_variable=TARGET_VARIABLE_NAME,
            expected_features=[f["key"] for f in DEFAULT_MODEL_FEATURE_SCHEMA],
            artifact_path=str(ARTIFACTS_DIR),
            message=(
                "Physics-based ML model artifacts are not connected yet. "
                "Place the trained model in models/artifacts/ or wire TeammateAWGModelAdapter."
            ),
            output_semantics="unknown",
            measurement_interval_hours=None,
        )

    def predict_single(self, features: Dict[str, float]) -> PredictionOutput:
        return PredictionOutput(
            success=False,
            predicted_water_litres=None,
            status_label="PHYSICS-BASED MODEL INTEGRATION PENDING",
            message="Awaiting teammate's physics-based ML model integration. No prediction generated.",
            features_used=dict(features),
        )

    def predict_batch(self, features_df: pd.DataFrame) -> np.ndarray:
        raise RuntimeError("ML model is not connected; batch prediction cannot run.")


class TeammateAWGModelAdapter(AWGModelInterface):
    """
    Ready-to-use adapter that auto-discovers standard scikit-learn / XGBoost / joblib
    model artifacts placed in `models/artifacts/`.

    Supported default filenames in `models/artifacts/`:
      - `awg_model.joblib` or `awg_model.pkl`
      - optional `scaler.joblib` or `scaler.pkl`
      - optional `model_metadata.json` with `{"feature_order": [...], "model_name": "...", "version": "..."}`
    """

    CANDIDATE_MODEL_FILES = ("awg_model.joblib", "awg_model.pkl", "model.joblib", "model.pkl")
    CANDIDATE_SCALER_FILES = ("scaler.joblib", "scaler.pkl")
    METADATA_FILE = "model_metadata.json"

    def __init__(self, artifacts_dir: Path = ARTIFACTS_DIR) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.model: Any = None
        self.scaler: Any = None
        self.metadata: Dict[str, Any] = {}
        self.model_path: Optional[Path] = None
        self.load_error: Optional[str] = None
        self._load_artifacts()

    def _load_artifacts(self) -> None:
        if not self.artifacts_dir.exists():
            return

        meta_path = self.artifacts_dir / self.METADATA_FILE
        if meta_path.exists():
            try:
                self.metadata = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception as exc:
                self.load_error = f"Failed to parse {self.METADATA_FILE}: {exc}"

        for fname in self.CANDIDATE_MODEL_FILES:
            candidate = self.artifacts_dir / fname
            if candidate.exists() and candidate.is_file():
                self.model_path = candidate
                break

        if self.model_path is None:
            return

        try:
            import joblib

            self.model = joblib.load(self.model_path)
            for sname in self.CANDIDATE_SCALER_FILES:
                sp = self.artifacts_dir / sname
                if sp.exists() and sp.is_file():
                    self.scaler = joblib.load(sp)
                    break
        except Exception as exc:
            self.model = None
            self.load_error = f"Error loading {self.model_path.name}: {exc}"

    @property
    def feature_order(self) -> List[str]:
        if "feature_order" in self.metadata and isinstance(self.metadata["feature_order"], list):
            return list(self.metadata["feature_order"])
        if self.model is not None and hasattr(self.model, "feature_names_in_"):
            return [str(c) for c in self.model.feature_names_in_]
        return [f["key"] for f in DEFAULT_MODEL_FEATURE_SCHEMA]

    def is_ready(self) -> bool:
        return self.model is not None

    def get_validated_bounds(self) -> Dict[str, Dict[str, float]]:
        raw = self.metadata.get("feature_bounds")
        return dict(raw) if isinstance(raw, dict) else {}

    def get_trust_metadata(self) -> Dict[str, Any]:
        return dict(self.metadata) if self.is_ready() else {}

    def get_status(self) -> ModelStatus:
        if not self.is_ready():
            msg = self.load_error or (
                f"No trained model file found in {self.artifacts_dir}. "
                "Add awg_model.joblib (or .pkl) to activate ML predictions."
            )
            return ModelStatus(
                is_connected=False,
                status_badge="PHYSICS-BASED MODEL INTEGRATION PENDING",
                model_name="Awaiting Teammate Physics-Based Model",
                model_version="—",
                target_variable=TARGET_VARIABLE_NAME,
                expected_features=self.feature_order,
                artifact_path=str(self.artifacts_dir),
                message=msg,
                output_semantics="unknown",
                measurement_interval_hours=None,
            )

        interval_h = self.metadata.get("measurement_interval_hours")
        if interval_h is None and self.metadata.get("measurement_interval_minutes") is not None:
            interval_h = float(self.metadata["measurement_interval_minutes"]) / 60.0
        semantics = str(self.metadata.get("output_semantics", "rate_l_per_h"))
        return ModelStatus(
            is_connected=True,
            status_badge="MODEL STATUS: CONNECTED",
            model_name=str(self.metadata.get("model_name", type(self.model).__name__)),
            model_version=str(self.metadata.get("version", "1.0")),
            target_variable=TARGET_VARIABLE_NAME,
            expected_features=self.feature_order,
            artifact_path=str(self.model_path),
            message=f"Connected to {self.model_path.name}.",
            output_semantics=semantics,
            measurement_interval_hours=float(interval_h) if interval_h is not None else 1.0,
            validated_feature_bounds=self.get_validated_bounds(),
        )

    def _build_dataframe(self, features: Dict[str, float]) -> pd.DataFrame:
        # Map canonical keys and dataset column aliases seamlessly
        alias_lookup = dict(features)
        for item in DEFAULT_MODEL_FEATURE_SCHEMA:
            k = item["key"]
            ds_col = item["dataset_col"]
            if k in features and ds_col not in alias_lookup:
                alias_lookup[ds_col] = features[k]
            elif ds_col in features and k not in alias_lookup:
                alias_lookup[k] = features[ds_col]

        row = {}
        for col in self.feature_order:
            if col not in alias_lookup or alias_lookup[col] is None:
                raise ValueError(f"Missing required model feature: '{col}'")
            row[col] = float(alias_lookup[col])
        return pd.DataFrame([row], columns=self.feature_order)

    def predict_single(self, features: Dict[str, float]) -> PredictionOutput:
        if not self.is_ready():
            return PlaceholderAWGModelAdapter().predict_single(features)

        try:
            df = self._build_dataframe(features)
            x_in = self.scaler.transform(df) if self.scaler is not None else df
            pred = float(np.asarray(self.model.predict(x_in)).ravel()[0])
            pred = max(0.0, pred)
            return PredictionOutput(
                success=True,
                predicted_water_litres=round(pred, 4),
                status_label="ML PREDICTION ACTIVE",
                message="Prediction generated from integrated ML model.",
                features_used={k: float(v) for k, v in df.iloc[0].items()},
                raw_model_object=self.model,
            )
        except Exception as exc:
            return PredictionOutput(
                success=False,
                predicted_water_litres=None,
                status_label="ML PREDICTION ERROR",
                message=f"Model inference failed: {exc}",
                features_used=dict(features),
            )

    def predict_batch(self, features_df: pd.DataFrame) -> np.ndarray:
        if not self.is_ready():
            raise RuntimeError("ML model is not connected.")
        ordered = features_df[self.feature_order]
        x_in = self.scaler.transform(ordered) if self.scaler is not None else ordered
        preds = np.asarray(self.model.predict(x_in), dtype=float).ravel()
        return np.clip(preds, 0.0, None)

    def get_estimator_and_feature_frame(
        self, features: Dict[str, float]
    ) -> tuple[Any, Optional[pd.DataFrame]]:
        if not self.is_ready():
            return None, None
        df = self._build_dataframe(features)
        if self.scaler is not None:
            scaled = self.scaler.transform(df)
            df = pd.DataFrame(scaled, columns=self.feature_order)
        return self.model, df

    def prepare_background_frame(self, background_df: pd.DataFrame) -> Optional[pd.DataFrame]:
        if not self.is_ready() or background_df is None or background_df.empty:
            return None
        renamed = background_df.copy()
        for item in DEFAULT_MODEL_FEATURE_SCHEMA:
            k, ds_col = item["key"], item["dataset_col"]
            if k in renamed.columns and ds_col not in renamed.columns:
                renamed[ds_col] = renamed[k]
            elif ds_col in renamed.columns and k not in renamed.columns:
                renamed[k] = renamed[ds_col]
        if any(col not in renamed.columns for col in self.feature_order):
            return None
        clean = renamed[self.feature_order].dropna()
        if clean.empty:
            return None
        if self.scaler is not None:
            return pd.DataFrame(self.scaler.transform(clean), columns=self.feature_order)
        return clean


class SRPModelAdapter(AWGModelInterface):
    """
    Adapter for the SRP physics-residual XGBoost model (`xgb_water_yield.json` + `scaler_metadata.json`).

    Maps the 10 frontend features (plus current Month/Day/Solar_Hours and mmHg->kPa pressure
    conversion) to the 13 canonical SRP inputs, attenuates residuals to 0 outside training bounds,
    adds the first-principles physics baseline, and enforces condensation gating & psychrometric cap.
    """

    MODEL_FILE = "xgb_water_yield.json"
    METADATA_FILE = "scaler_metadata.json"
    PREDICTION_MESSAGE = "Prediction generated from integrated SRP physics-residual XGBoost model."
    fallback_note: str = ""
    _MMHG_TO_KPA = 0.13332236842105263
    _DEFAULT_AIRFLOW_CFM = 115.0
    _OOD_IGNORED = frozenset({"Month", "Day", "Solar_Hours", "Solar_Radiation"})
    _OOD_UPPER_ONLY = frozenset({"Thot", "Th_TEC"})

    def __init__(self, artifacts_dir: Path = ARTIFACTS_DIR) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.model: Any = None
        self.metadata: Dict[str, Any] = {}
        self.model_path: Optional[Path] = None
        self.load_error: Optional[str] = None
        self._load_artifacts()

    def _load_artifacts(self) -> None:
        model_path = self.artifacts_dir / self.MODEL_FILE
        meta_path = self.artifacts_dir / self.METADATA_FILE
        if not model_path.exists() or not meta_path.exists():
            return

        try:
            self.metadata = json.loads(meta_path.read_text(encoding="utf-8"))
            import xgboost as xgb

            reg = xgb.XGBRegressor()
            reg.load_model(str(model_path))
            self.model = reg
            self.model_path = model_path
        except Exception as exc:
            self.model = None
            self.load_error = f"Error loading {self.MODEL_FILE}: {exc}"

    @property
    def feature_order(self) -> List[str]:
        return list(
            self.metadata.get(
                "feature_order",
                [
                    "Month",
                    "Day",
                    "Solar_Hours",
                    "Solar_Radiation",
                    "Tevp",
                    "Thot",
                    "Tcold",
                    "Th_TEC",
                    "Ambient_Temp",
                    "Relative_Humidity",
                    "Wind_Speed",
                    "Absolute_Pressure",
                    "Dew_Point_Temp",
                ],
            )
        )

    def is_ready(self) -> bool:
        return self.model is not None

    _MONTH_MAP = {
        "jan": 1.0, "feb": 2.0, "mar": 3.0, "apr": 4.0, "may": 5.0, "jun": 6.0,
        "jul": 7.0, "aug": 8.0, "sep": 9.0, "oct": 10.0, "nov": 11.0, "dec": 12.0,
    }

    def get_validated_bounds(self) -> Dict[str, Dict[str, float]]:
        raw = self.metadata.get("feature_bounds", {})
        bounds: Dict[str, Dict[str, float]] = dict(raw) if isinstance(raw, dict) else {}
        alias_map = {
            "ambient_temp": "Ambient_Temp",
            "relative_humidity": "Relative_Humidity",
            "wind_speed": "Wind_Speed",
            "solar_radiation": "Solar_Radiation",
            "dew_point": "Dew_Point_Temp",
        }
        for canonical, srp_key in alias_map.items():
            if srp_key in bounds and canonical not in bounds:
                bounds[canonical] = dict(bounds[srp_key])
        if "Absolute_Pressure" in bounds and "pressure_mmhg" not in bounds:
            p_b = bounds["Absolute_Pressure"]
            bounds["pressure_mmhg"] = {
                "min": float(p_b["min"]) / self._MMHG_TO_KPA,
                "max": float(p_b["max"]) / self._MMHG_TO_KPA,
            }
        return bounds

    def get_status(self) -> ModelStatus:
        if not self.is_ready():
            return PlaceholderAWGModelAdapter().get_status()
        return ModelStatus(
            is_connected=True,
            status_badge="MODEL STATUS: CONNECTED",
            model_name="XGBoost Physics-Residual AWG Regressor",
            model_version="1.0",
            target_variable=TARGET_VARIABLE_NAME,
            expected_features=self.feature_order,
            artifact_path=str(self.model_path),
            message=(
                f"Connected to {self.MODEL_FILE} ({self.metadata.get('model_mode', 'physics_residual')})."
                + (f" XGBoost fallback in use: {self.fallback_note}" if self.fallback_note else "")
            ),
            output_semantics="rate_l_per_h",
            measurement_interval_hours=1.0,
            validated_feature_bounds=self.get_validated_bounds(),
        )

    def _to_srp_dataframe(self, df_in: pd.DataFrame) -> pd.DataFrame:
        now = datetime.now()
        n = len(df_in)

        def _pick(keys: tuple[str, ...], default: Optional[float] = None) -> np.ndarray:
            for k in keys:
                if k in df_in.columns:
                    return df_in[k].astype(float).to_numpy()
            if default is not None:
                return np.full(n, float(default), dtype=float)
            raise ValueError(f"Missing required model feature (tried {keys})")

        if "Absolute_Pressure" in df_in.columns:
            abs_press_kpa = df_in["Absolute_Pressure"].astype(float).to_numpy()
        else:
            abs_press_kpa = _pick(("pressure_mmhg", "Absolute pressure (mm of Hg)")) * self._MMHG_TO_KPA

        data = {
            "Month": _pick(("Month", "month"), float(now.month)),
            "Day": _pick(("Day", "day"), float(now.day)),
            "Solar_Hours": _pick(("Solar_Hours", "solar_hours"), now.hour + now.minute / 60.0),
            "Solar_Radiation": _pick(("Solar_Radiation", "solar_radiation", "Solar Radiation, I (W/m2)")),
            "Tevp": _pick(("Tevp",)),
            "Thot": _pick(("Thot",)),
            "Tcold": _pick(("Tcold",)),
            "Th_TEC": _pick(("Th_TEC", "Th,TEC")),
            "Ambient_Temp": _pick(("Ambient_Temp", "ambient_temp", "Ambient Temperature, Ta (oC)")),
            "Relative_Humidity": _pick(("Relative_Humidity", "relative_humidity", "Humidity, RH (%)")),
            "Wind_Speed": _pick(("Wind_Speed", "wind_speed", "Wind speed (m/s)")),
            "Absolute_Pressure": abs_press_kpa,
            "Dew_Point_Temp": _pick(("Dew_Point_Temp", "dew_point", "Dew point Temperature (oC)")),
        }
        return pd.DataFrame(data, columns=self.feature_order)

    @staticmethod
    def _sat_vp_kpa(t_c: float) -> float:
        return 0.61121 * math.exp((18.678 - t_c / 234.5) * (t_c / (257.14 + t_c)))

    @classmethod
    def _humidity_ratio(cls, t_c: float, rh_pct: float, p_kpa: float) -> float:
        if rh_pct <= 0.0:
            return 0.0
        ea = (rh_pct / 100.0) * cls._sat_vp_kpa(t_c)
        if p_kpa <= ea:
            return 0.0
        return 0.62198 * ea / (p_kpa - ea)

    @classmethod
    def _physics_baseline_and_cap(cls, row: pd.Series) -> tuple[float, float]:
        t_amb = float(row["Ambient_Temp"])
        rh = min(100.0, max(0.0, float(row["Relative_Humidity"])))
        t_evp = float(row["Tevp"])
        t_dp = float(row["Dew_Point_Temp"])
        p_kpa = max(1.0, float(row["Absolute_Pressure"]))
        wind = max(0.0, float(row["Wind_Speed"]))
        t_htec = float(row["Th_TEC"])

        if t_evp >= t_dp or rh <= 0.0:
            return 0.0, 0.0

        ea = (rh / 100.0) * cls._sat_vp_kpa(t_amb)
        rho_dry = ((p_kpa - ea) * 1000.0) / (287.058 * (t_amb + 273.15))
        airflow_kg_s = cls._DEFAULT_AIRFLOW_CFM * 0.00047194745 * max(0.1, rho_dry)

        w_in = cls._humidity_ratio(t_amb, rh, p_kpa)
        w_out = cls._humidity_ratio(t_evp, 100.0, p_kpa)
        psychro_max = max(0.0, airflow_kg_s * 3600.0 * max(0.0, w_in - w_out))

        subcooling = max(0.0, t_dp - t_evp)
        thermal_penalty = max(0.0, t_htec - 52.0)
        coil_eff = min(0.55, max(0.14, 0.23 + 0.014 * subcooling + 0.014 * wind - 0.0025 * thermal_penalty))
        y_phys = min(psychro_max, max(0.0, psychro_max * coil_eff))
        return y_phys, psychro_max

    @classmethod
    def _physics_baseline_and_cap_vectorized(cls, srp_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized physics baseline and psychrometric ceiling matching scalar equations."""
        t_amb = srp_df["Ambient_Temp"].to_numpy(dtype=float)
        rh = np.clip(srp_df["Relative_Humidity"].to_numpy(dtype=float), 0.0, 100.0)
        t_evp = srp_df["Tevp"].to_numpy(dtype=float)
        t_dp = srp_df["Dew_Point_Temp"].to_numpy(dtype=float)
        p_kpa = np.maximum(1.0, srp_df["Absolute_Pressure"].to_numpy(dtype=float))
        wind = np.maximum(0.0, srp_df["Wind_Speed"].to_numpy(dtype=float))
        t_htec = srp_df["Th_TEC"].to_numpy(dtype=float)

        sat_amb = 0.61121 * np.exp((18.678 - t_amb / 234.5) * (t_amb / (257.14 + t_amb)))
        ea_amb = (rh / 100.0) * sat_amb
        rho_dry = ((p_kpa - ea_amb) * 1000.0) / (287.058 * (t_amb + 273.15))
        airflow_kg_s = cls._DEFAULT_AIRFLOW_CFM * 0.00047194745 * np.maximum(0.1, rho_dry)

        w_in = np.where((rh <= 0.0) | (p_kpa <= ea_amb), 0.0, 0.62198 * ea_amb / np.maximum(p_kpa - ea_amb, 1e-9))

        sat_evp = 0.61121 * np.exp((18.678 - t_evp / 234.5) * (t_evp / (257.14 + t_evp)))
        w_out = np.where(p_kpa <= sat_evp, 0.0, 0.62198 * sat_evp / np.maximum(p_kpa - sat_evp, 1e-9))

        psychro_max = np.maximum(0.0, airflow_kg_s * 3600.0 * np.maximum(0.0, w_in - w_out))
        subcooling = np.maximum(0.0, t_dp - t_evp)
        thermal_penalty = np.maximum(0.0, t_htec - 52.0)
        coil_eff = np.clip(0.23 + 0.014 * subcooling + 0.014 * wind - 0.0025 * thermal_penalty, 0.14, 0.55)
        y_phys = np.minimum(psychro_max, np.maximum(0.0, psychro_max * coil_eff))

        cond_mask = (t_evp < t_dp) & (rh > 0.0)
        return np.where(cond_mask, y_phys, 0.0), np.where(cond_mask, psychro_max, 0.0)

    def get_trust_metadata(self) -> Dict[str, Any]:
        return dict(self.metadata) if self.is_ready() else {}

    def _get_ood_feature_names(self, srp_df: pd.DataFrame) -> List[str]:
        """Return SRP feature names from row 0 that fall outside training bounds."""
        bounds = self.metadata.get("feature_bounds", {})
        ood_features: List[str] = []
        if srp_df.empty:
            return ood_features
        row = srp_df.iloc[0]
        for feat in self.feature_order:
            if feat in self._OOD_IGNORED or feat not in bounds:
                continue
            val = float(row[feat])
            b = bounds[feat]
            below = feat not in self._OOD_UPPER_ONLY and val < float(b["min"])
            above = val > float(b["max"])
            if below or above:
                ood_features.append(feat)
        return ood_features

    def _is_ood_mask(self, srp_df: pd.DataFrame) -> np.ndarray:
        bounds = self.metadata.get("feature_bounds", {})
        ood = np.zeros(len(srp_df), dtype=bool)
        for feat in self.feature_order:
            if feat in self._OOD_IGNORED or feat not in bounds:
                continue
            col = srp_df[feat].to_numpy(dtype=float)
            b = bounds[feat]
            if feat not in self._OOD_UPPER_ONLY:
                ood |= col < float(b["min"])
            ood |= col > float(b["max"])
        return ood

    def _model_output(self, x_arr: np.ndarray) -> np.ndarray:
        """Raw regressor output for a float32 (rows, features) matrix."""
        if hasattr(self.model, "get_booster"):
            return np.asarray(self.model.get_booster().inplace_predict(x_arr), dtype=float).ravel()
        return np.asarray(self.model.predict(x_arr), dtype=float).ravel()

    def _raw_residuals(self, srp_df: pd.DataFrame) -> np.ndarray:
        """Model output with explicit NaN/inf checks. Never substitutes values."""
        x_arr = np.ascontiguousarray(srp_df.to_numpy(dtype=np.float32))
        finite = np.isfinite(x_arr).all(axis=0)
        if not finite.all():
            bad = [c for c, ok in zip(srp_df.columns, finite) if not ok]
            raise ValueError(f"Non-finite model input in: {', '.join(bad)}")
        out = self._model_output(x_arr)
        if len(out) != len(x_arr) or not np.isfinite(out).all():
            raise ValueError("Model returned a non-finite or wrongly shaped output.")
        return out

    def _predict_srp_df(self, srp_df: pd.DataFrame) -> np.ndarray:
        residuals = self._raw_residuals(srp_df)
        if self.metadata.get("model_mode") == "physics_residual":
            ood = self._is_ood_mask(srp_df)
            residuals = np.where(ood, 0.0, residuals)
            y_phys, cap = self._physics_baseline_and_cap_vectorized(srp_df)
            return np.where(cap <= 0.0, 0.0, np.minimum(cap, np.maximum(0.0, y_phys + residuals)))
        return np.clip(residuals, 0.0, None)

    @classmethod
    def _parse_solar_hour(cls, val: Any) -> float:
        if val is None or (isinstance(val, float) and math.isnan(val)):
            return float("nan")
        s = str(val).strip().lower()
        match = re.search(r"(\d{1,2})\.(\d{2})\s*(am|pm)", s)
        if match:
            hr = int(match.group(1))
            mins = int(match.group(2))
            ampm = match.group(3)
            if ampm == "pm" and hr < 12:
                hr += 12
            elif ampm == "am" and hr == 12:
                hr = 0
            return hr + mins / 60.0
        try:
            return float(s)
        except ValueError:
            return float("nan")

    def prepare_background_frame(self, background_df: pd.DataFrame) -> Optional[pd.DataFrame]:
        if not self.is_ready() or background_df is None or background_df.empty:
            return None
        df = (
            background_df.sample(n=min(250, len(background_df)), random_state=42).copy()
            if len(background_df) > 250
            else background_df.copy()
        )

        def _parse_month(series: pd.Series) -> pd.Series:
            def _one(v: Any) -> float:
                if v is None or pd.isna(v):
                    return float("nan")
                key = str(v).strip().lower()[:3]
                if key in self._MONTH_MAP:
                    return self._MONTH_MAP[key]
                try:
                    return float(v)
                except ValueError:
                    return float("nan")
            return series.map(_one)

        def _parse_day(series: pd.Series) -> pd.Series:
            def _one(v: Any) -> float:
                if v is None or pd.isna(v):
                    return float("nan")
                m = re.search(r"\d+", str(v))
                return float(m.group(0)) if m else float("nan")
            return series.map(_one)

        month_col = "Month" if "Month" in df.columns else ("month" if "month" in df.columns else None)
        day_col = "Day" if "Day" in df.columns else ("day" if "day" in df.columns else None)
        sh_col = "Solar_Hours" if "Solar_Hours" in df.columns else ("solar_hours" if "solar_hours" in df.columns else None)

        if month_col:
            df["Month"] = _parse_month(df[month_col])
        if day_col:
            df["Day"] = _parse_day(df[day_col])
        if sh_col:
            df["Solar_Hours"] = df[sh_col].map(self._parse_solar_hour)

        try:
            srp_df = self._to_srp_dataframe(df)
        except Exception:
            return None
        srp_df = srp_df.dropna()
        return srp_df if not srp_df.empty else None

    def predict_single(self, features: Dict[str, float]) -> PredictionOutput:
        if not self.is_ready():
            return PlaceholderAWGModelAdapter().predict_single(features)
        try:
            srp_df = self._to_srp_dataframe(pd.DataFrame([features]))
            pred = float(self._predict_srp_df(srp_df)[0])
            return PredictionOutput(
                success=True,
                predicted_water_litres=round(pred, 4),
                status_label="ML PREDICTION ACTIVE",
                message=self.PREDICTION_MESSAGE,
                features_used={k: float(v) for k, v in srp_df.iloc[0].items()},
                raw_model_object=self.model,
            )
        except Exception as exc:
            return PredictionOutput(
                success=False,
                predicted_water_litres=None,
                status_label="ML PREDICTION ERROR",
                message=f"Model inference failed: {exc}",
                features_used=dict(features),
            )

    def predict_batch(self, features_df: pd.DataFrame) -> np.ndarray:
        if not self.is_ready():
            raise RuntimeError("ML model is not connected.")
        srp_df = self._to_srp_dataframe(features_df)
        return self._predict_srp_df(srp_df)

    def get_estimator_and_feature_frame(
        self, features: Dict[str, float]
    ) -> tuple[Any, Optional[pd.DataFrame]]:
        if not self.is_ready():
            return None, None
        return self.model, self._to_srp_dataframe(pd.DataFrame([features]))

    def get_prediction_diagnostics(
        self, features: Dict[str, float]
    ) -> Optional[PredictionDiagnostics]:
        """Expose physics baseline, model residual, OOD attenuation, cap, and 90% conformal bounds."""
        if not self.is_ready():
            return None
        try:
            srp_df = self._to_srp_dataframe(pd.DataFrame([features]))
            raw_res = float(self._raw_residuals(srp_df)[0])

            ood_feats = self._get_ood_feature_names(srp_df)
            is_ood = bool(ood_feats)
            model_mode = str(self.metadata.get("model_mode", "physics_residual"))

            y_phys_arr, cap_arr = self._physics_baseline_and_cap_vectorized(srp_df)
            y_phys = float(y_phys_arr[0])
            cap = float(cap_arr[0])

            if model_mode == "physics_residual":
                applied_res = 0.0 if is_ood else raw_res
                pred = 0.0 if cap <= 0.0 else min(cap, max(0.0, y_phys + applied_res))
            else:
                applied_res = raw_res
                pred = max(0.0, raw_res)

            q90_raw = self.metadata.get("conformal_q90")
            q90: Optional[float] = float(q90_raw) if q90_raw is not None else None
            low: Optional[float] = None
            high: Optional[float] = None
            if q90 is not None:
                if model_mode == "physics_residual" and cap <= 0.0:
                    low, high = 0.0, 0.0
                else:
                    low = max(0.0, pred - q90)
                    high = min(cap, pred + q90) if cap > 0.0 else pred + q90

            return PredictionDiagnostics(
                prediction_l_per_h=round(pred, 4),
                model_mode=model_mode,
                physics_baseline_l_per_h=round(y_phys, 4),
                raw_residual_l_per_h=round(raw_res, 4),
                applied_residual_l_per_h=round(applied_res, 4),
                psychro_cap_l_per_h=round(cap, 4),
                conformal_q90_l_per_h=round(q90, 4) if q90 is not None else None,
                interval_low_l_per_h=round(low, 4) if low is not None else None,
                interval_high_l_per_h=round(high, 4) if high is not None else None,
                is_ood=is_ood,
                ood_features=ood_feats,
            )
        except (ValueError, KeyError, TypeError):
            return None


@lru_cache(maxsize=2)
def _load_keras_model(path: str, mtime_ns: int) -> Any:
    """Load a Keras model once per file version (Streamlit reruns build new adapters)."""
    import keras

    return keras.models.load_model(path, compile=False)


class LSTMModelAdapter(SRPModelAdapter):
    """
    Physics-residual LSTM adapter.

    Reuses the SRP feature mapping, OOD attenuation, physics baseline, condensation gate
    and psychrometric cap; only the residual regressor differs.

    Live requests carry a single operating state and no time-stamped history, so every row
    is repeated `sequence_length` times. The LSTM therefore has NO temporal memory in live
    use, and each row of a batch is predicted independently of the others.
    """

    MODEL_FILE = "lstm_awg_model.keras"
    SCALER_FILE = "lstm_scaler.joblib"
    METADATA_FILE = "lstm_metadata.json"
    PREDICTION_MESSAGE = (
        "Prediction generated from the physics-residual LSTM "
        "(current state repeated across the sequence window; no history)."
    )
    _BATCH_SIZE = 4096

    def _load_artifacts(self) -> None:
        self.scaler: Any = None
        self.sequence_length = 0
        paths = [self.artifacts_dir / n for n in (self.MODEL_FILE, self.SCALER_FILE, self.METADATA_FILE)]
        missing = [p.name for p in paths if not p.is_file()]
        self.artifacts_present = len(missing) < len(paths)
        if missing:
            self.load_error = (
                f"Missing LSTM artifact(s): {', '.join(missing)}. Run: python models/train_lstm_model.py"
            )
            return
        model_path, scaler_path, meta_path = paths
        try:
            import joblib

            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
            sequence_length = int(metadata["sequence_length"])
            n_features = len(metadata["feature_order"])
            scaler = joblib.load(scaler_path)
            if sequence_length < 1 or scaler.n_features_in_ != n_features:
                raise ValueError("Metadata and scaler disagree.")
            model = _load_keras_model(str(model_path), model_path.stat().st_mtime_ns)
            if tuple(model.input_shape[1:]) != (sequence_length, n_features):
                raise ValueError(f"Unexpected model input shape {model.input_shape}.")
            self.metadata, self.scaler, self.model = metadata, scaler, model
            self.sequence_length = sequence_length
            self.model_path = model_path
        except Exception as exc:
            self.model = None
            self.load_error = f"Error loading LSTM artifacts: {exc}"

    def _model_output(self, x_arr: np.ndarray) -> np.ndarray:
        scaled = np.asarray(
            self.scaler.transform(pd.DataFrame(x_arr, columns=self.feature_order)), dtype=np.float32
        )
        outputs = []
        for start in range(0, len(scaled), self._BATCH_SIZE):
            chunk = scaled[start : start + self._BATCH_SIZE]
            windows = np.repeat(chunk[:, None, :], self.sequence_length, axis=1)
            outputs.append(np.asarray(self.model(windows, training=False), dtype=float).ravel())
        return np.concatenate(outputs) if outputs else np.empty(0)

    def get_status(self) -> ModelStatus:
        if not self.is_ready():
            status = PlaceholderAWGModelAdapter().get_status()
            status.message = self.load_error or status.message
            return status
        return ModelStatus(
            is_connected=True,
            status_badge="MODEL STATUS: CONNECTED",
            model_name=str(self.metadata.get("model_name", "LSTM Physics-Residual AWG Regressor")),
            model_version=str(self.metadata.get("version", "1.0")),
            target_variable=TARGET_VARIABLE_NAME,
            expected_features=self.feature_order,
            artifact_path=str(self.model_path),
            message=f"Connected to {self.MODEL_FILE} (physics_residual, no live history).",
            output_semantics="rate_l_per_h",
            measurement_interval_hours=1.0,
            validated_feature_bounds=self.get_validated_bounds(),
        )


def get_active_model_adapter() -> AWGModelInterface:
    """
    Priority: LSTM -> XGBoost (fallback) -> generic joblib adapter -> placeholder.
    """
    lstm = LSTMModelAdapter()
    if lstm.is_ready():
        return lstm
    xgb_adapter = SRPModelAdapter()
    if xgb_adapter.is_ready():
        xgb_adapter.fallback_note = lstm.load_error or ""
        return xgb_adapter
    adapter = TeammateAWGModelAdapter()
    if adapter.is_ready():
        return adapter
    return lstm if lstm.artifacts_present else PlaceholderAWGModelAdapter()
