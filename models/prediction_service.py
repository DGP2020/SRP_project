"""
Prediction and Parameter Optimization Service for AWG Digital Twin.

Handles feature assembly from weather telemetry + machine knobs, calls the active
AWGModelInterface, and runs candidate parameter optimization ONLY when an actual
trained model is connected.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from models.model_interface import (
    AWGModelInterface,
    ModelStatus,
    PredictionOutput,
    get_active_model_adapter,
)


@dataclass
class OptimizationResult:
    """Result of evaluating candidate (Tevp, Thot, Tcold, Th_TEC) combinations."""

    available: bool
    status_label: str
    message: str
    best_params: Optional[Dict[str, float]] = None
    best_predicted_litres: Optional[float] = None
    current_predicted_litres: Optional[float] = None
    improvement_litres: Optional[float] = None
    improvement_pct: Optional[float] = None
    candidates_df: Optional[pd.DataFrame] = None


def assemble_feature_dict(
    weather_data: Optional[Dict[str, Any]],
    machine_params: Dict[str, float],
    solar_hours: Optional[float] = None,
) -> tuple[Dict[str, float], List[str]]:
    """
    Combine machine knob settings and live weather telemetry into model input features.
    Returns (feature_dict, missing_feature_names).
    """
    features: Dict[str, float] = {
        "Tevp": float(machine_params["Tevp"]),
        "Thot": float(machine_params["Thot"]),
        "Tcold": float(machine_params["Tcold"]),
        "Th_TEC": float(machine_params["Th_TEC"]),
    }
    if solar_hours is not None:
        features["solar_hours"] = float(solar_hours)

    missing: List[str] = []
    if not weather_data:
        missing.extend([
            "ambient_temp",
            "relative_humidity",
            "wind_speed",
            "pressure_mmhg",
            "solar_radiation",
            "dew_point",
        ])
        return features, missing

    mapping = {
        "ambient_temp": "ambient_temp_c",
        "relative_humidity": "relative_humidity_pct",
        "wind_speed": "wind_speed_ms",
        "pressure_mmhg": "pressure_mmhg",
        "solar_radiation": "solar_radiation_wm2",
        "dew_point": "dew_point_c",
    }
    for feat_key, weather_key in mapping.items():
        val = weather_data.get(weather_key)
        if val is None:
            missing.append(feat_key)
        else:
            features[feat_key] = float(val)

    return features, missing


def run_ml_prediction(
    weather_data: Optional[Dict[str, Any]],
    machine_params: Dict[str, float],
    adapter: Optional[AWGModelInterface] = None,
) -> tuple[ModelStatus, PredictionOutput]:
    """Run ML prediction if model is connected and inputs are available."""
    active_adapter = adapter or get_active_model_adapter()
    status = active_adapter.get_status()
    features, missing = assemble_feature_dict(weather_data, machine_params)

    if not status.is_connected:
        return status, active_adapter.predict_single(features)

    if missing:
        return status, PredictionOutput(
            success=False,
            predicted_water_litres=None,
            status_label="AWAITING ENVIRONMENTAL TELEMETRY",
            message=f"Fetch environmental data first. Missing inputs: {', '.join(missing)}.",
            features_used=features,
        )

    return status, active_adapter.predict_single(features)


def optimize_machine_parameters(
    weather_data: Optional[Dict[str, Any]],
    current_params: Dict[str, float],
    machine_bounds: Dict[str, Dict[str, Any]],
    grid_points_per_axis: int = 5,
    adapter: Optional[AWGModelInterface] = None,
) -> OptimizationResult:
    """
    Generate candidate machine parameter combinations within valid operating bounds
    and evaluate them with the connected ML model. Never claims an optimal config
    before the model is integrated.
    """
    active_adapter = adapter or get_active_model_adapter()
    status = active_adapter.get_status()

    if not status.is_connected:
        return OptimizationResult(
            available=False,
            status_label="ML MODEL NOT CONNECTED",
            message=(
                "Optimal AWG configuration search requires the trained ML model. "
                "No optimal parameters are claimed until model integration is complete."
            ),
        )

    base_features, missing = assemble_feature_dict(weather_data, current_params)
    if missing:
        return OptimizationResult(
            available=False,
            status_label="ENVIRONMENTAL DATA REQUIRED",
            message=f"Fetch live environmental data for the selected region before optimizing ({', '.join(missing)} missing).",
        )

    # Evaluate current configuration first
    current_out = active_adapter.predict_single(base_features)
    if not current_out.success or current_out.predicted_water_litres is None:
        return OptimizationResult(
            available=False,
            status_label="PREDICTION FAILED",
            message=current_out.message,
        )

    # Build structured candidate grid across the 4 machine parameters
    axes: Dict[str, np.ndarray] = {}
    for key in ("Tevp", "Thot", "Tcold", "Th_TEC"):
        b = machine_bounds[key]
        axes[key] = np.linspace(float(b["min"]), float(b["max"]), grid_points_per_axis)

    grid = np.meshgrid(axes["Tevp"], axes["Thot"], axes["Tcold"], axes["Th_TEC"], indexing="ij")
    n_candidates = grid[0].size

    candidate_df = pd.DataFrame({
        "Tevp": np.round(grid[0].ravel(), 2),
        "Thot": np.round(grid[1].ravel(), 2),
        "Tcold": np.round(grid[2].ravel(), 2),
        "Th_TEC": np.round(grid[3].ravel(), 2),
    })

    # Attach environmental features uniformly
    for k, v in base_features.items():
        if k not in ("Tevp", "Thot", "Tcold", "Th_TEC"):
            candidate_df[k] = v

    # Also add dataset column aliases if model expects original dataset headers
    from models.model_interface import DEFAULT_MODEL_FEATURE_SCHEMA
    for item in DEFAULT_MODEL_FEATURE_SCHEMA:
        if item["key"] in candidate_df.columns and item["dataset_col"] not in candidate_df.columns:
            candidate_df[item["dataset_col"]] = candidate_df[item["key"]]

    preds = active_adapter.predict_batch(candidate_df)
    candidate_df["predicted_water_litres"] = np.round(preds, 4)

    best_idx = int(candidate_df["predicted_water_litres"].idxmax())
    best_row = candidate_df.loc[best_idx]
    best_params = {
        "Tevp": float(best_row["Tevp"]),
        "Thot": float(best_row["Thot"]),
        "Tcold": float(best_row["Tcold"]),
        "Th_TEC": float(best_row["Th_TEC"]),
    }
    best_pred = float(best_row["predicted_water_litres"])
    cur_pred = float(current_out.predicted_water_litres)
    diff = best_pred - cur_pred
    diff_pct = ((diff / cur_pred) * 100.0) if cur_pred > 1e-9 else None

    top_df = candidate_df.sort_values("predicted_water_litres", ascending=False).head(15).reset_index(drop=True)

    return OptimizationResult(
        available=True,
        status_label="OPTIMIZATION COMPLETE",
        message=f"Evaluated {n_candidates} candidate operating configurations using {status.model_name}.",
        best_params=best_params,
        best_predicted_litres=round(best_pred, 4),
        current_predicted_litres=round(cur_pred, 4),
        improvement_litres=round(diff, 4),
        improvement_pct=round(diff_pct, 2) if diff_pct is not None else None,
        candidates_df=top_df,
    )
