"""
Explainable AI (TimeSHAP) Integration Service for the AWG Digital Twin.

Produces genuine TimeSHAP temporal (event-level), feature-level, cell-level
(Feature x Time-Step), and global attributions ONLY when the trained LSTM model
and TimeSHAP library are available.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import warnings

import numpy as np
import pandas as pd

from models.model_interface import (
    AWGModelInterface,
    SRPLSTMModelAdapter,
    get_active_model_adapter,
)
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
    """Container for TimeSHAP / SHAP explanations and narrative insights."""

    available: bool
    status_label: str
    message: str
    explainer_method: str = "TimeSHAP"
    base_value: Optional[float] = None
    predicted_value: Optional[float] = None
    sequence_length: int = 0
    pruning_index: Optional[int] = None
    pruning_df: Optional[pd.DataFrame] = None
    feature_names: List[str] = field(default_factory=list)
    local_shap_values: Optional[np.ndarray] = None
    local_feature_values: Optional[np.ndarray] = None
    global_importance_df: Optional[pd.DataFrame] = None
    env_importance_df: Optional[pd.DataFrame] = None
    machine_importance_df: Optional[pd.DataFrame] = None
    event_importance_df: Optional[pd.DataFrame] = None
    cell_importance_df: Optional[pd.DataFrame] = None
    summary_shap_matrix: Optional[np.ndarray] = None
    summary_feature_df: Optional[pd.DataFrame] = None
    narratives: List[str] = field(default_factory=list)
    location_suitability_reasons: List[str] = field(default_factory=list)
    config_preference_reasons: List[str] = field(default_factory=list)
    limiting_factor_reasons: List[str] = field(default_factory=list)
    temporal_reasons: List[str] = field(default_factory=list)


def _map_event_to_label(event_name: str, step_labels: List[str]) -> str:
    """Map TimeSHAP event token (e.g. 'Event -1') to a readable timestamp/step label."""
    name = str(event_name).strip()
    if name.startswith("Event "):
        try:
            offset = int(name.replace("Event", "").strip())
            if offset < 0 and abs(offset) <= len(step_labels):
                return step_labels[offset]
        except ValueError:
            pass
    return name


def _extract_feature_vector(feat_df: pd.DataFrame, feature_cols: List[str]) -> np.ndarray:
    """Align TimeSHAP local_feat output rows strictly to `feature_cols`."""
    val_map: Dict[str, float] = {}
    if feat_df is not None and not feat_df.empty:
        for _, row in feat_df.iterrows():
            fname = str(row["Feature"]).strip()
            val_map[fname] = float(row["Shapley Value"])
    return np.array([val_map.get(col, 0.0) for col in feature_cols], dtype=float)


def compute_timeshap_explanations(
    weather_data: Optional[Dict[str, Any]],
    machine_params: Dict[str, float],
    background_df: Optional[pd.DataFrame] = None,
    adapter: Optional[AWGModelInterface] = None,
) -> ExplainabilityResult:
    """
    Compute local & global TimeSHAP explanations (temporal pruning, event-level,
    feature-level, and cell-level) for the active LSTM model, with fallback to
    standard SHAP for non-sequential adapters.
    """
    active_adapter = adapter or get_active_model_adapter()
    status = active_adapter.get_status()

    if not status.is_connected:
        return ExplainabilityResult(
            available=False,
            status_label="PHYSICS-BASED MODEL INTEGRATION PENDING",
            message=(
                "Explainable AI (TimeSHAP) requires the connected physics-based LSTM model. "
                "No attribution values or factor rankings are fabricated while model integration is pending."
            ),
        )

    features, missing = assemble_feature_dict(weather_data, machine_params)
    if missing:
        return ExplainabilityResult(
            available=False,
            status_label="AWAITING ENVIRONMENTAL DATA",
            message=f"Fetch live environmental data before computing TimeSHAP attributions (missing: {', '.join(missing)}).",
        )

    if isinstance(active_adapter, SRPLSTMModelAdapter):
        return _compute_lstm_timeshap(
            active_adapter=active_adapter,
            status_model_name=status.model_name,
            weather_data=weather_data or {},
            machine_params=machine_params,
            background_df=background_df,
        )

    return _compute_generic_shap(
        active_adapter=active_adapter,
        status_model_name=status.model_name,
        features=features,
        background_df=background_df,
    )


def _compute_lstm_timeshap(
    active_adapter: SRPLSTMModelAdapter,
    status_model_name: str,
    weather_data: Dict[str, Any],
    machine_params: Dict[str, float],
    background_df: Optional[pd.DataFrame],
) -> ExplainabilityResult:
    try:
        from timeshap.explainer import local_cell_level, local_event, local_feat, local_pruning
    except ImportError:
        return ExplainabilityResult(
            available=False,
            status_label="TIMESHAP LIBRARY MISSING",
            message="The `timeshap` Python package is not installed. Install `timeshap>=1.0.5` to compute LSTM explanations.",
        )

    feature_cols = list(active_adapter.feature_order)
    inst_seq, step_labels = active_adapter.build_sequence_from_weather(weather_data, machine_params)
    seq_len = int(inst_seq.shape[1])

    bg_seqs, baseline_event = active_adapter.prepare_background_sequences(background_df, max_sequences=12)

    def f_timeshap(arr: np.ndarray) -> np.ndarray:
        return active_adapter.predict_sequences_2d(np.asarray(arr, dtype=float))

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            # 1. Temporal coalition pruning (convert negative coalition index to positive slice index)
            pruning_df, coal_prun_idx = local_pruning(
                f_timeshap,
                inst_seq,
                {"tol": 0.025},
                baseline=baseline_event,
            )
            pruned_idx = max(0, min(seq_len - 1, int(seq_len + int(coal_prun_idx))))

            # 2. Event-level (temporal) attributions
            event_raw = local_event(
                f_timeshap,
                inst_seq,
                {"rs": 42, "nsamples": 96},
                entity_uuid=None,
                entity_col=None,
                baseline=baseline_event,
                pruned_idx=pruned_idx,
            )

            # 3. Feature-level attributions
            feat_raw = local_feat(
                f_timeshap,
                inst_seq,
                {"rs": 42, "nsamples": 96, "feature_names": feature_cols},
                entity_uuid=None,
                entity_col=None,
                baseline=baseline_event,
                pruned_idx=pruned_idx,
            )

            # 4. Cell-level (Feature x Time-Step) attributions
            cell_raw = local_cell_level(
                f_timeshap,
                inst_seq,
                {"rs": 42, "nsamples": 96, "top_x_feats": 6, "top_x_events": seq_len},
                event_raw,
                feat_raw,
                entity_uuid=None,
                entity_col=None,
                baseline=baseline_event,
                pruned_idx=pruned_idx,
            )

            local_vals = _extract_feature_vector(feat_raw, feature_cols)

            # 5. Global TimeSHAP summary across reference sequences
            summary_seqs = bg_seqs[: min(6, len(bg_seqs))] if bg_seqs is not None and len(bg_seqs) > 0 else inst_seq
            summary_rows: List[np.ndarray] = []
            for idx in range(len(summary_seqs)):
                seq_i = summary_seqs[idx : idx + 1]
                f_i = local_feat(
                    f_timeshap,
                    seq_i,
                    {"rs": 42, "nsamples": 48, "feature_names": feature_cols},
                    entity_uuid=None,
                    entity_col=None,
                    baseline=baseline_event,
                    pruned_idx=0,
                )
                summary_rows.append(_extract_feature_vector(f_i, feature_cols))

            summary_vals = np.vstack(summary_rows)
            summary_feat_df = pd.DataFrame(summary_seqs[:, -1, :], columns=feature_cols)

        baseline_seq = np.repeat(baseline_event[None, :, :], seq_len, axis=1)
        base_val = float(f_timeshap(baseline_seq)[0, 0])
        pred_val = float(f_timeshap(inst_seq)[0, 0])
    except Exception as exc:
        return ExplainabilityResult(
            available=False,
            status_label="TIMESHAP COMPUTATION ERROR",
            message=f"Failed to compute TimeSHAP attributions for {status_model_name}: {exc}",
        )

    # Parse event-level DataFrame
    event_rows: List[Dict[str, Any]] = []
    if event_raw is not None and not event_raw.empty:
        for _, row in event_raw.iterrows():
            ev_name = str(row["Feature"]).strip()
            s_val = float(row["Shapley Value"])
            event_rows.append({
                "event": ev_name,
                "step_label": _map_event_to_label(ev_name, step_labels),
                "shap_value": s_val,
                "abs_shap": abs(s_val),
            })
    event_importance_df = pd.DataFrame(event_rows)

    # Parse cell-level DataFrame
    cell_rows: List[Dict[str, Any]] = []
    if cell_raw is not None and not cell_raw.empty:
        for _, row in cell_raw.iterrows():
            ev_name = str(row["Event"]).strip()
            f_name = str(row["Feature"]).strip()
            cell_rows.append({
                "feature": f_name,
                "label": FEATURE_HUMAN_LABELS.get(f_name, f_name),
                "event": ev_name,
                "step_label": _map_event_to_label(ev_name, step_labels),
                "shap_value": float(row["Shapley Value"]),
            })
    cell_importance_df = pd.DataFrame(cell_rows)

    last_step_vals = inst_seq[0, -1, :].astype(float)
    mean_abs = np.mean(np.abs(summary_vals), axis=0)

    importance_df = pd.DataFrame({
        "feature": feature_cols,
        "label": [FEATURE_HUMAN_LABELS.get(c, c) for c in feature_cols],
        "category": [_categorize_feature(c) for c in feature_cols],
        "mean_abs_shap": mean_abs,
        "local_shap": local_vals,
        "feature_value": last_step_vals,
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    env_df = importance_df[importance_df["category"] == "environmental"].reset_index(drop=True)
    mach_df = importance_df[importance_df["category"] == "machine"].reset_index(drop=True)

    narratives, loc_reasons, cfg_reasons, lim_reasons, temp_reasons = _generate_supported_narratives(
        importance_df=importance_df,
        env_df=env_df,
        mach_df=mach_df,
        base_value=base_val,
        event_df=event_importance_df,
        pruned_idx=pruned_idx,
        seq_len=seq_len,
    )

    return ExplainabilityResult(
        available=True,
        status_label="TIMESHAP EXPLANATIONS ACTIVE",
        message=(
            f"Computed TimeSHAP temporal & feature attributions (T={seq_len} steps, "
            f"{len(summary_seqs)} reference sequences) using {status_model_name}."
        ),
        explainer_method="TimeSHAP",
        base_value=base_val,
        predicted_value=pred_val,
        sequence_length=seq_len,
        pruning_index=pruned_idx,
        pruning_df=pruning_df,
        feature_names=feature_cols,
        local_shap_values=local_vals,
        local_feature_values=last_step_vals,
        global_importance_df=importance_df,
        env_importance_df=env_df,
        machine_importance_df=mach_df,
        event_importance_df=event_importance_df,
        cell_importance_df=cell_importance_df,
        summary_shap_matrix=summary_vals,
        summary_feature_df=summary_feat_df,
        narratives=narratives,
        location_suitability_reasons=loc_reasons,
        config_preference_reasons=cfg_reasons,
        limiting_factor_reasons=lim_reasons,
        temporal_reasons=temp_reasons,
    )


def _compute_generic_shap(
    active_adapter: AWGModelInterface,
    status_model_name: str,
    features: Dict[str, float],
    background_df: Optional[pd.DataFrame],
) -> ExplainabilityResult:
    """Fallback standard SHAP path for generic non-sequential TeammateAWGModelAdapter."""
    try:
        import shap
    except ImportError:
        return ExplainabilityResult(
            available=False,
            status_label="SHAP LIBRARY MISSING",
            message="The `shap` Python package is not installed in this environment.",
        )

    estimator, single_df = active_adapter.get_estimator_and_feature_frame(features)
    if estimator is None or single_df is None:
        return ExplainabilityResult(
            available=False,
            status_label="EXPLAINER NOT AVAILABLE",
            message="Active model adapter did not expose a SHAP-compatible estimator and feature matrix.",
        )

    feature_cols = list(single_df.columns)
    bg_sample = single_df
    if background_df is not None and not background_df.empty:
        mapped_bg = active_adapter.prepare_background_frame(background_df)
        if mapped_bg is not None and not mapped_bg.empty:
            bg_sample = mapped_bg[feature_cols].sample(n=min(40, len(mapped_bg)), random_state=42)

    try:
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
            message=f"Failed to compute SHAP values for {status_model_name}: {exc}",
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

    narratives, loc_reasons, cfg_reasons, lim_reasons, temp_reasons = _generate_supported_narratives(
        importance_df=importance_df,
        env_df=env_df,
        mach_df=mach_df,
        base_value=base_val,
    )

    return ExplainabilityResult(
        available=True,
        status_label="SHAP EXPLANATIONS ACTIVE",
        message=f"Computed SHAP attributions across {len(bg_sample)} reference samples using {status_model_name}.",
        explainer_method="SHAP",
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
        temporal_reasons=temp_reasons,
    )


def _generate_supported_narratives(
    importance_df: pd.DataFrame,
    env_df: pd.DataFrame,
    mach_df: pd.DataFrame,
    base_value: float,
    event_df: Optional[pd.DataFrame] = None,
    pruned_idx: Optional[int] = None,
    seq_len: int = 0,
) -> tuple[List[str], List[str], List[str], List[str], List[str]]:
    """Generate factual explanations strictly grounded in computed TimeSHAP/SHAP values."""
    notes: List[str] = []
    loc_reasons: List[str] = []
    cfg_reasons: List[str] = []
    lim_reasons: List[str] = []
    temp_reasons: List[str] = []

    if importance_df.empty:
        return notes, loc_reasons, cfg_reasons, lim_reasons, temp_reasons

    top_global = importance_df.iloc[0]
    notes.append(
        f"**{top_global['label']}** has the strongest overall influence across reference sequences "
        f"(mean |TimeSHAP| = {top_global['mean_abs_shap']:.4f} L/h; baseline = {base_value:.4f} L/h)."
    )

    if not env_df.empty:
        top_env = env_df.iloc[0]
        notes.append(
            f"Top environmental driver: **{top_env['label']}** "
            f"(mean |TimeSHAP| = {top_env['mean_abs_shap']:.4f} L/h, local = {top_env['local_shap']:+.4f} L/h)."
        )
        for _, row in env_df[env_df["local_shap"] > 1e-4].sort_values("local_shap", ascending=False).head(3).iterrows():
            loc_reasons.append(
                f"{row['label']} at {row['feature_value']:.2f} adds {row['local_shap']:+.4f} L/h relative to baseline."
            )

    if not mach_df.empty:
        top_mach = mach_df.iloc[0]
        notes.append(
            f"Top machine parameter: **{top_mach['label']}** "
            f"(mean |TimeSHAP| = {top_mach['mean_abs_shap']:.4f} L/h, local = {top_mach['local_shap']:+.4f} L/h)."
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

    if event_df is not None and not event_df.empty:
        top_ev = event_df.sort_values("abs_shap", ascending=False).iloc[0]
        temp_reasons.append(
            f"Dominant time step: **{top_ev['step_label']}** ({top_ev['shap_value']:+.4f} L/h TimeSHAP impact)."
        )
        if pruned_idx is not None and seq_len > 0:
            if pruned_idx > 0:
                temp_reasons.append(
                    f"Temporal coalition pruning coalesced {pruned_idx} earlier step(s) while retaining {seq_len - pruned_idx} recent step(s)."
                )
            else:
                temp_reasons.append(f"All {seq_len} temporal steps in the LSTM window contributed without pruning.")

    if not loc_reasons:
        loc_reasons.append("No environmental feature currently yields a positive TimeSHAP contribution over baseline.")
    if not lim_reasons:
        lim_reasons.append("No active negative TimeSHAP penalties detected for the selected state.")

    return notes, loc_reasons, cfg_reasons, lim_reasons, temp_reasons


# Backward-compatible alias for existing callers
compute_shap_explanations = compute_timeshap_explanations
