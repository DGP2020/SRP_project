"""Hybrid Physics + XGBoost water-yield predictor with lazy-loaded SHAP attribution.

Follows ADR-0002: heavy ML dependencies (xgboost, shap, sklearn) are imported lazily
so module import and fast batch/hot-path predictions incur minimal startup overhead.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.physics import (
    apply_condensation_gate,
    calc_psychrometric_max_yield_l,
    calc_specific_energy_kwh_per_l,
    estimate_tec_energy_kwh,
    estimate_tec_power_kw,
)
from src.schemas import (
    CANONICAL_FEATURES,
    CONTEXT_COLUMN_ALIASES,
    TelemetryPacket,
    TwinPrediction,
)

_TEVP_IDX = CANONICAL_FEATURES.index("Tevp")
_DEW_POINT_IDX = CANONICAL_FEATURES.index("Dew_Point_Temp")


def normalize_dataframe_columns(
    df: pd.DataFrame,
    target_col: str | None = "Actual_Yield_L",
) -> pd.DataFrame:
    """Normalize spaced column aliases to canonical schema names and verify required columns."""
    renamed = df.copy()
    renamed.columns = [str(col).strip() for col in renamed.columns]
    renamed = renamed.rename(columns=CONTEXT_COLUMN_ALIASES)

    required = list(CANONICAL_FEATURES)
    if target_col is not None:
        required.append(target_col)

    missing = [col for col in required if col not in renamed.columns]
    if missing:
        raise ValueError(f"Dataset missing required columns: {missing}")
    return renamed


def compute_conformal_q90(abs_residuals: np.ndarray) -> float:
    """Compute finite-sample 90% split-conformal quantile from calibration absolute errors."""
    residuals = np.asarray(abs_residuals, dtype=np.float64)
    if residuals.size == 0:
        raise ValueError("Calibration residuals must be non-empty.")
    n_cal = residuals.size
    level = min(1.0, math.ceil((n_cal + 1) * 0.90) / n_cal)
    return float(np.quantile(residuals, level))


def apply_hybrid_gate_batch(
    raw_preds: np.ndarray,
    X_features: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply the gray-box thermodynamic condensation gate across a 2D feature batch."""
    preds = np.asarray(raw_preds, dtype=np.float64).reshape(-1)
    X_arr = np.asarray(X_features, dtype=np.float64)
    gated = np.empty_like(preds)
    active = np.empty(preds.shape[0], dtype=bool)
    for idx in range(preds.shape[0]):
        val, is_active = apply_condensation_gate(
            float(preds[idx]),
            float(X_arr[idx, _TEVP_IDX]),
            float(X_arr[idx, _DEW_POINT_IDX]),
        )
        gated[idx] = val
        active[idx] = is_active
    return gated, active


def train_and_save_model(
    csv_path: Path | str,
    out_dir: Path | str,
    target_col: str = "Actual_Yield_L",
    random_state: int = 42,
) -> dict[str, Any]:
    """Train lightweight XGBoost regressor on 13 canonical features and export artifacts."""
    import xgboost as xgb
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.model_selection import train_test_split

    csv_file = Path(csv_path)
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_csv(csv_file)
    df = normalize_dataframe_columns(raw_df, target_col=target_col)

    X = df[list(CANONICAL_FEATURES)].to_numpy(dtype=np.float32)
    y = df[target_col].to_numpy(dtype=np.float64)

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.20, random_state=random_state
    )
    X_train, X_cal, y_train, y_cal = train_test_split(
        X_train_full, y_train_full, test_size=0.25, random_state=random_state
    )

    model = xgb.XGBRegressor(
        n_estimators=150,
        max_depth=5,
        learning_rate=0.06,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=random_state,
        n_jobs=1,
        objective="reg:squarederror",
    )
    model.fit(X_train, y_train)

    booster = model.get_booster()
    cal_raw = booster.inplace_predict(X_cal)
    cal_hybrid, _ = apply_hybrid_gate_batch(cal_raw, X_cal)
    conformal_q90 = compute_conformal_q90(np.abs(y_cal - cal_hybrid))

    test_raw = booster.inplace_predict(X_test)
    test_hybrid, _ = apply_hybrid_gate_batch(test_raw, X_test)

    mae = float(mean_absolute_error(y_test, test_hybrid))
    rmse = float(math.sqrt(mean_squared_error(y_test, test_hybrid)))
    r2 = float(r2_score(y_test, test_hybrid))

    feature_bounds = {
        feat: {
            "min": float(np.min(X_train[:, idx])),
            "max": float(np.max(X_train[:, idx])),
        }
        for idx, feat in enumerate(CANONICAL_FEATURES)
    }

    model_path = target_dir / "xgb_water_yield.json"
    metadata_path = target_dir / "scaler_metadata.json"

    booster.save_model(str(model_path))

    metadata: dict[str, Any] = {
        "feature_order": list(CANONICAL_FEATURES),
        "feature_bounds": feature_bounds,
        "conformal_q90": conformal_q90,
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "n_train": int(X_train.shape[0]),
        "n_cal": int(X_cal.shape[0]),
        "n_test": int(X_test.shape[0]),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return {
        "model_path": str(model_path),
        "metadata_path": str(metadata_path),
        **metadata,
    }


class HybridPredictor:
    """Lazy-loaded gray-box XGBoost predictor with optional live TreeExplainer SHAP."""

    __slots__ = (
        "model_path",
        "metadata_path",
        "feature_order",
        "feature_bounds",
        "conformal_q90",
        "_booster",
        "_explainer",
    )

    def __init__(self, model_path: Path | str, metadata_path: Path | str) -> None:
        self.model_path = Path(model_path)
        self.metadata_path = Path(metadata_path)

        metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        self.feature_order: tuple[str, ...] = tuple(
            metadata.get("feature_order", CANONICAL_FEATURES)
        )
        if self.feature_order != CANONICAL_FEATURES:
            raise ValueError(
                f"Feature order mismatch: expected {CANONICAL_FEATURES}, got {self.feature_order}"
            )
        self.feature_bounds: dict[str, dict[str, float]] = metadata["feature_bounds"]
        self.conformal_q90: float = float(metadata["conformal_q90"])

        self._booster: Any = None
        self._explainer: Any = None

    def _ensure_booster(self) -> Any:
        """Lazy-load XGBoost Booster with single-thread inference configuration."""
        if self._booster is None:
            import xgboost as xgb

            booster = xgb.Booster()
            booster.load_model(str(self.model_path))
            booster.set_param({"nthread": 1})
            self._booster = booster
        return self._booster

    def _ensure_explainer(self) -> Any:
        """Lazy-load shap.TreeExplainer only when live SHAP explanations are requested."""
        booster = self._ensure_booster()
        if self._explainer is None:
            import shap

            self._explainer = shap.TreeExplainer(booster)
        return self._explainer

    def is_ood(self, packet: TelemetryPacket) -> bool:
        """Return True if any canonical telemetry feature exceeds training feature bounds."""
        for feat in self.feature_order:
            bounds = self.feature_bounds[feat]
            val = float(getattr(packet, feat))
            if val < float(bounds["min"]) or val > float(bounds["max"]):
                return True
        return False

    def predict_raw_batch(self, X: np.ndarray) -> np.ndarray:
        """Run fast batch XGBoost inference without physics gating or SHAP."""
        X_arr = np.asarray(X, dtype=np.float32)
        if X_arr.ndim != 2 or X_arr.shape[1] != len(self.feature_order):
            raise ValueError(
                f"Expected 2D array with {len(self.feature_order)} columns, got shape {X_arr.shape}"
            )
        booster = self._ensure_booster()
        preds = booster.inplace_predict(X_arr)
        return np.asarray(preds, dtype=np.float64).reshape(-1)

    def _build_prediction(
        self,
        packet: TelemetryPacket,
        raw_yield_l: float,
        dt_hours: float,
        shap_top_features: dict[str, float],
    ) -> TwinPrediction:
        """Combine raw ML yield with psychrometric physics gate, energy, CI, and OOD status."""
        gated_yield, condensation_active = apply_condensation_gate(
            raw_yield_l, packet.Tevp, packet.Dew_Point_Temp
        )
        psychro_max = (
            0.0
            if not condensation_active
            else calc_psychrometric_max_yield_l(
                ambient_temp_c=packet.Ambient_Temp,
                rh_pct=packet.Relative_Humidity,
                tevp_c=packet.Tevp,
                pressure_kpa=packet.Absolute_Pressure,
                dt_hours=dt_hours,
            )
        )
        power_kw = estimate_tec_power_kw(
            thot=packet.Thot,
            tcold=packet.Tcold,
            th_tec=packet.Th_TEC,
            ambient_temp=packet.Ambient_Temp,
        )
        energy_kwh = estimate_tec_energy_kwh(
            thot=packet.Thot,
            tcold=packet.Tcold,
            th_tec=packet.Th_TEC,
            ambient_temp=packet.Ambient_Temp,
            dt_hours=dt_hours,
        )
        specific_energy = calc_specific_energy_kwh_per_l(energy_kwh, gated_yield)

        q90_scaled = self.conformal_q90 * dt_hours
        ci_lower = max(0.0, gated_yield - q90_scaled)
        ci_upper = 0.0 if not condensation_active else gated_yield + q90_scaled

        return TwinPrediction(
            predicted_yield_l=gated_yield,
            psychrometric_max_l=psychro_max,
            condensation_active=condensation_active,
            estimated_power_kw=power_kw,
            estimated_energy_kwh=energy_kwh,
            specific_energy_kwh_per_l=specific_energy,
            shap_top_features=shap_top_features,
            yield_ci_lower=ci_lower,
            yield_ci_upper=ci_upper,
            is_ood=self.is_ood(packet),
        )

    def predict_fast(
        self,
        packet: TelemetryPacket,
        dt_hours: float = 1.0,
    ) -> TwinPrediction:
        """Execute fast single-row physics-gated inference without loading or running SHAP."""
        if dt_hours < 0.0:
            raise ValueError(f"dt_hours must be non-negative, got {dt_hours}")
        features = packet.to_feature_array().reshape(1, -1)
        raw_yield = float(self.predict_raw_batch(features)[0]) * dt_hours
        return self._build_prediction(
            packet=packet,
            raw_yield_l=raw_yield,
            dt_hours=dt_hours,
            shap_top_features={},
        )

    def predict(
        self,
        packet: TelemetryPacket,
        include_shap: bool = True,
        dt_hours: float = 1.0,
    ) -> TwinPrediction:
        """Execute single-row physics-gated inference with optional top-5 SHAP attribution."""
        if not include_shap:
            return self.predict_fast(packet=packet, dt_hours=dt_hours)
        if dt_hours < 0.0:
            raise ValueError(f"dt_hours must be non-negative, got {dt_hours}")

        features = packet.to_feature_array().reshape(1, -1)
        raw_yield = float(self.predict_raw_batch(features)[0]) * dt_hours

        explainer = self._ensure_explainer()
        shap_matrix = np.asarray(explainer.shap_values(features), dtype=np.float64)
        shap_row = shap_matrix.reshape(-1)

        top_indices = np.argsort(np.abs(shap_row))[::-1][:5]
        top_features = {
            self.feature_order[int(idx)]: float(shap_row[int(idx)])
            for idx in top_indices
        }

        return self._build_prediction(
            packet=packet,
            raw_yield_l=raw_yield,
            dt_hours=dt_hours,
            shap_top_features=top_features,
        )
