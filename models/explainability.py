"""
Explainable AI (SHAP) Integration Service for the AWG Digital Twin.

Produces genuine SHAP feature importances, summary distributions, local contribution
breakdowns, and natural-language explanations ONLY when a trained model and SHAP
values are available. Displays PHYSICS-BASED MODEL INTEGRATION PENDING otherwise.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from models.model_interface import AWGModelInterface, SRPModelAdapter, get_active_model_adapter
from models.prediction_service import assemble_feature_dict


FEATURE_HUMAN_LABELS: Dict[str, str] = {
    "Tevp": "Evaporator Temperature (Tevp)",
    "Thot": "Hot-Side Temperature (Thot)",
    "Tcold": "Cold-Side Temperature (Tcold)",
    "Th_TEC": "TEC Hot-Side Temperature (Th,TEC)",
    "solar_radiation": "Solar Radiation (W/m²)",
    "Solar_Radiation": "Solar Radiation (W/m²)",
    "Solar Radiation, I (W/m2)": "Solar Radiation (W/m²)",
    "ambient_temp": "Ambient Temperature (°C)",
    "Ambient_Temp": "Ambient Temperature (°C)",
    "Ambient Temperature, Ta (oC)": "Ambient Temperature (°C)",
    "relative_humidity": "Relative Humidity (%)",
    "Relative_Humidity": "Relative Humidity (%)",
    "Humidity, RH (%)": "Relative Humidity (%)",
    "wind_speed": "Wind Speed (m/s)",
    "Wind_Speed": "Wind Speed (m/s)",
    "Wind speed (m/s)": "Wind Speed (m/s)",
    "pressure_mmhg": "Atmospheric Pressure (mmHg)",
    "Absolute_Pressure": "Atmospheric Pressure (kPa)",
    "Absolute pressure (mm of Hg)": "Atmospheric Pressure (mmHg)",
    "dew_point": "Dew Point Temperature (°C)",
    "Dew_Point_Temp": "Dew Point Temperature (°C)",
    "Dew point Temperature (oC)": "Dew Point Temperature (°C)",
    "Solar_Hours": "Solar Time of Day (h)",
    "Month": "Calendar Month",
    "Day": "Day of Month",
}

MACHINE_FEATURE_KEYS = frozenset({"Tevp", "Thot", "Tcold", "Th_TEC"})
TEMPORAL_FEATURE_KEYS = frozenset({"Month", "Day", "Solar_Hours", "month", "day", "solar_hours"})


def _categorize_feature(feat_name: str) -> str:
    if feat_name in MACHINE_FEATURE_KEYS:
        return "machine"
    if feat_name in TEMPORAL_FEATURE_KEYS:
        return "temporal"
    return "environmental"


@dataclass
class ExplainabilityResult:
    """Container for SHAP explanations and narrative insights."""

    available: bool
    status_label: str
    message: str
    base_value: Optional[float] = None
    feature_names: List[str] = field(default_factory=list)
    local_shap_values: Optional[np.ndarray] = None
    local_feature_values: Optional[np.ndarray] = None
    global_importance_df: Optional[pd.DataFrame] = None
    env_importance_df: Optional[pd.DataFrame] = None
    machine_importance_df: Optional[pd.DataFrame] = None
    summary_shap_matrix: Optional[np.ndarray] = None
    summary_feature_df: Optional[pd.DataFrame] = None
    narratives: List[str] = field(default_factory=list)
    location_suitability_reasons: List[str] = field(default_factory=list)
    config_preference_reasons: List[str] = field(default_factory=list)
    limiting_factor_reasons: List[str] = field(default_factory=list)


def compute_shap_explanations(
    weather_data: Optional[Dict[str, Any]],
    machine_params: Dict[str, float],
    background_df: Optional[pd.DataFrame] = None,
    adapter: Optional[AWGModelInterface] = None,
) -> ExplainabilityResult:
    """
    Compute local and global SHAP explanations for the active ML model.
    Never fabricates SHAP values when the model or SHAP library is unavailable.
    """
    active_adapter = adapter or get_active_model_adapter()
    status = active_adapter.get_status()

    if not status.is_connected:
        return ExplainabilityResult(
            available=False,
            status_label="PHYSICS-BASED MODEL INTEGRATION PENDING",
            message=(
                "Explainable AI (SHAP) requires the connected physics-based ML model. "
                "No SHAP values or factor rankings are fabricated while model integration is pending."
            ),
        )

    try:
        import shap
    except ImportError:
        return ExplainabilityResult(
            available=False,
            status_label="SHAP LIBRARY MISSING",
            message="The `shap` Python package is not installed in this environment. Install `shap` to compute feature attributions.",
        )

    features, missing = assemble_feature_dict(weather_data, machine_params)
    if missing:
        return ExplainabilityResult(
            available=False,
            status_label="AWAITING ENVIRONMENTAL DATA",
            message=f"Fetch live environmental data before computing SHAP attributions (missing: {', '.join(missing)}).",
        )

    estimator, single_df = active_adapter.get_estimator_and_feature_frame(features)
    if estimator is None or single_df is None:
        return ExplainabilityResult(
            available=False,
            status_label="EXPLAINER NOT AVAILABLE",
            message="Active model adapter did not expose a SHAP-compatible estimator and feature matrix.",
        )

    feature_cols = list(single_df.columns)

    # Prepare clean background sample from AWG_Dataset_clean.csv via adapter mapping
    bg_sample = single_df
    if background_df is not None and not background_df.empty:
        mapped_bg = active_adapter.prepare_background_frame(background_df)
        if mapped_bg is not None and not mapped_bg.empty:
            bg_sample = mapped_bg[feature_cols].sample(
                n=min(40, len(mapped_bg)),
                random_state=42,
            )
        else:
            avail_cols = [c for c in feature_cols if c in background_df.columns]
            if len(avail_cols) == len(feature_cols):
                candidate_bg = background_df[feature_cols].dropna()
                if len(candidate_bg) > 0:
                    bg_sample = candidate_bg.sample(n=min(60, len(candidate_bg)), random_state=42)

    try:
        if isinstance(active_adapter, SRPModelAdapter):
            # Explain the complete SRP physics-residual prediction pipeline
            def _predict_np(arr: np.ndarray) -> np.ndarray:
                frame = pd.DataFrame(arr, columns=feature_cols)
                return active_adapter._predict_srp_df(frame)

            bg_arr = bg_sample.to_numpy(dtype=float)
            single_arr = single_df.to_numpy(dtype=float)
            bg_summary = (
                shap.kmeans(bg_arr, min(6, len(bg_arr)))
                if len(bg_arr) > 6
                else bg_arr
            )
            explainer = shap.KernelExplainer(_predict_np, bg_summary)
            local_vals = np.asarray(
                explainer.shap_values(single_arr, nsamples=80, silent=True),
                dtype=float,
            ).ravel()
            base_val = float(np.asarray(explainer.expected_value, dtype=float).ravel()[0])
            summ_rows = min(20, len(bg_arr))
            summary_vals = np.asarray(
                explainer.shap_values(bg_arr[:summ_rows], nsamples=80, silent=True),
                dtype=float,
            )
            summary_feat_df = bg_sample.iloc[:summ_rows].reset_index(drop=True)
        else:
            explainer = shap.Explainer(estimator, bg_sample)
            local_exp = explainer(single_df)
            summary_exp = explainer(bg_sample)
            local_vals = np.asarray(local_exp.values, dtype=float)[0]
            base_val = float(np.asarray(local_exp.base_values, dtype=float).ravel()[0])
            summary_vals = np.asarray(summary_exp.values, dtype=float)
            summary_feat_df = bg_sample.reset_index(drop=True)
    except Exception as exc:
        return ExplainabilityResult(
            available=False,
            status_label="SHAP COMPUTATION ERROR",
            message=f"Failed to compute SHAP values for {status.model_name}: {exc}",
        )
    mean_abs = np.mean(np.abs(summary_vals), axis=0)

    importance_df = pd.DataFrame({
        "feature": feature_cols,
        "label": [FEATURE_HUMAN_LABELS.get(c, c) for c in feature_cols],
        "category": [_categorize_feature(c) for c in feature_cols],
        "mean_abs_shap": mean_abs,
        "local_shap": local_vals,
        "feature_value": single_df.iloc[0].values.astype(float),
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    env_df = importance_df[importance_df["category"] == "environmental"].reset_index(drop=True)
    mach_df = importance_df[importance_df["category"] == "machine"].reset_index(drop=True)

    narratives, loc_reasons, cfg_reasons, lim_reasons = _generate_supported_narratives(
        importance_df=importance_df,
        env_df=env_df,
        mach_df=mach_df,
        base_value=base_val,
    )

    return ExplainabilityResult(
        available=True,
        status_label="SHAP EXPLANATIONS ACTIVE",
        message=f"Computed SHAP attributions across {len(bg_sample)} reference samples using {status.model_name}.",
        base_value=base_val,
        feature_names=feature_cols,
        local_shap_values=local_vals,
        local_feature_values=single_df.iloc[0].values.astype(float),
        global_importance_df=importance_df,
        env_importance_df=env_df,
        machine_importance_df=mach_df,
        summary_shap_matrix=summary_vals,
        summary_feature_df=summary_feat_df,
        narratives=narratives,
        location_suitability_reasons=loc_reasons,
        config_preference_reasons=cfg_reasons,
        limiting_factor_reasons=lim_reasons,
    )


def _generate_supported_narratives(
    importance_df: pd.DataFrame,
    env_df: pd.DataFrame,
    mach_df: pd.DataFrame,
    base_value: float,
) -> tuple[List[str], List[str], List[str], List[str]]:
    """Generate factual explanations strictly grounded in computed SHAP values."""
    notes: List[str] = []
    loc_reasons: List[str] = []
    cfg_reasons: List[str] = []
    lim_reasons: List[str] = []

    if importance_df.empty:
        return notes, loc_reasons, cfg_reasons, lim_reasons

    top_global = importance_df.iloc[0]
    notes.append(
        f"**{top_global['label']}** has the strongest overall influence across reference states "
        f"(mean |SHAP| = {top_global['mean_abs_shap']:.4f} L/h; baseline = {base_value:.4f} L/h)."
    )

    if not env_df.empty:
        top_env = env_df.iloc[0]
        notes.append(
            f"Top environmental driver: **{top_env['label']}** "
            f"(mean |SHAP| = {top_env['mean_abs_shap']:.4f} L/h, local = {top_env['local_shap']:+.4f} L/h)."
        )
        for _, row in env_df[env_df["local_shap"] > 1e-4].sort_values("local_shap", ascending=False).head(3).iterrows():
            loc_reasons.append(
                f"{row['label']} at {row['feature_value']:.2f} adds {row['local_shap']:+.4f} L/h relative to baseline."
            )

    if not mach_df.empty:
        top_mach = mach_df.iloc[0]
        notes.append(
            f"Top machine parameter: **{top_mach['label']}** "
            f"(mean |SHAP| = {top_mach['mean_abs_shap']:.4f} L/h, local = {top_mach['local_shap']:+.4f} L/h)."
        )
        for _, row in mach_df[mach_df["local_shap"] > 1e-4].sort_values("local_shap", ascending=False).head(3).iterrows():
            cfg_reasons.append(
                f"{row['label']} = {row['feature_value']:.1f} °C contributes {row['local_shap']:+.4f} L/h to predicted output."
            )
        if not cfg_reasons:
            best_m = mach_df.sort_values("local_shap", ascending=False).iloc[0]
            cfg_reasons.append(
                f"{best_m['label']} = {best_m['feature_value']:.1f} °C provides the most favorable machine attribution ({best_m['local_shap']:+.4f} L/h)."
            )

    negatives = importance_df[importance_df["local_shap"] < -1e-4].sort_values("local_shap", ascending=True)
    for _, row in negatives.head(4).iterrows():
        lim_reasons.append(
            f"{row['label']} ({row['feature_value']:.2f}) reduces predicted output by {row['local_shap']:.4f} L/h."
        )

    if not loc_reasons:
        loc_reasons.append("No environmental feature currently yields a positive SHAP contribution over baseline.")
    if not lim_reasons:
        lim_reasons.append("No active negative SHAP penalties detected for the selected state.")

    return notes, loc_reasons, cfg_reasons, lim_reasons
