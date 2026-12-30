"""
Reverse AWG Optimization & Time-Step Production Simulation Engine.

All water production evaluations, location suitability classifications, optimal
(Tevp, Thot, Tcold, Th_TEC) parameter recommendations, and time-step production
integrations are driven EXCLUSIVELY by the active AWGModelInterface adapter.
When the physics-based ML model is disconnected, this module never fabricates
predictions, rankings, or production times.
"""

from dataclasses import dataclass, field
from datetime import datetime
import math
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from models.model_interface import AWGModelInterface, get_active_model_adapter
from models.prediction_service import assemble_feature_dict
from services.india_locations import IndianCandidateLocation


TIME_ESTIMATE_DISCLAIMER = (
    "Estimated production time is derived from the physics-based ML model evaluated across "
    "hourly Open-Meteo weather forecasts (or verified model output rates). It is an engineering "
    "estimate subject to real-world ambient drift and is NOT a guaranteed completion time."
)


@dataclass
class MachineConfigRecommendation:
    """Recommended 4-parameter machine configuration with physical & domain validation."""

    params: Optional[Dict[str, float]]
    current_params: Dict[str, float]
    deltas: Dict[str, Optional[float]]
    valid_ranges: Dict[str, Dict[str, float]]
    dataset_ranges: Dict[str, Dict[str, float]]
    within_validated_domain: bool
    extrapolated_params: List[str] = field(default_factory=list)
    extrapolation_warnings: List[str] = field(default_factory=list)
    physical_constraints_passed: bool = False
    rejection_reasons: List[str] = field(default_factory=list)


@dataclass
class ProductionTimeEstimate:
    """Time-step integrated production trajectory and completion time estimate."""

    available: bool
    target_litres: float
    current_rate_l_per_h: Optional[float]
    effective_avg_rate_l_per_h: Optional[float]
    estimated_hours: Optional[float]
    formatted_duration: str
    calculation_method: str  # HOURLY_FORECAST_INTEGRATION | FORECAST_PLUS_RATE_EXTRAPOLATION | CONSTANT_RATE_ESTIMATE | ZERO_TARGET | NOT_FEASIBLE | MODEL_PENDING
    reaches_target_within_horizon: bool
    horizon_hours: int
    horizon_cumulative_litres: Optional[float]
    trajectory_df: Optional[pd.DataFrame] = None
    disclaimer: str = TIME_ESTIMATE_DISCLAIMER


@dataclass
class LocationOptimizationResult:
    """Complete reverse-optimization result for one Indian candidate location."""

    location: IndianCandidateLocation
    weather_data: Optional[Dict[str, Any]]
    koppen: Dict[str, Any]
    suitability_tier: str  # SUITABLE | MODERATELY_SUITABLE | UNSUITABLE | MODEL_PENDING
    marker_color: str      # green | orange | red | gray
    rank: Optional[int]
    composite_score: Optional[float]
    score_breakdown: Dict[str, Optional[float]] = field(default_factory=dict)
    can_achieve_target: bool = False
    best_config: Optional[MachineConfigRecommendation] = None
    estimated_hourly_rate_l_h: Optional[float] = None
    estimated_horizon_output_l: Optional[float] = None
    time_estimate: Optional[ProductionTimeEstimate] = None
    limiting_factors: List[str] = field(default_factory=list)
    suitability_reasons: List[str] = field(default_factory=list)
    feasibility_warnings: List[str] = field(default_factory=list)
    evaluated_candidates_count: int = 0


@dataclass
class ReverseOptimizationReport:
    """Aggregated reverse-optimization report across all Indian candidate locations."""

    model_connected: bool
    status_label: str
    target_litres: float
    horizon_hours: int
    domain_mode: str
    all_locations: List[LocationOptimizationResult]
    top_five: List[LocationOptimizationResult]
    any_feasible: bool
    infeasibility_explanation: Optional[str] = None
    alternative_suggestions: List[str] = field(default_factory=list)
    evaluated_candidates_per_location: int = 0
    model_name: str = ""
    weather_fetched_at_utc: Optional[str] = None


def format_hours_minutes(hours: Optional[float]) -> str:
    """Format fractional hours as 'Xh Ym' (e.g., 4.5 -> '4h 30m')."""
    if hours is None or math.isnan(hours) or math.isinf(hours):
        return "N/A"
    clamped = max(0.0, float(hours))
    total_minutes = int(round(clamped * 60.0))
    hrs, mins = divmod(total_minutes, 60)
    return f"{hrs}h {mins:02d}m"


def validate_physical_machine_candidates(
    candidates_df: pd.DataFrame,
    ambient_temp_c: float,
) -> np.ndarray:
    """
    Return boolean mask of physically feasible AWG parameter combinations.

    Rejects physically impossible operating states:
    - Tevp < 0.5 °C (evaporator coil icing prevents liquid collection)
    - Thot <= ambient_temp + 1.0 °C (non-positive condenser heat-rejection gradient)
    - Th_TEC <= Tcold + 1.0 °C (inverted thermoelectric cooler gradient)
    - Thot <= Tcold or Th_TEC <= Tevp (thermodynamic loop inversion)
    - Tcold < Tevp - 1.0 °C (cold sink colder than evaporator beyond tolerance)
    """
    tevp = candidates_df["Tevp"].to_numpy(dtype=float)
    thot = candidates_df["Thot"].to_numpy(dtype=float)
    tcold = candidates_df["Tcold"].to_numpy(dtype=float)
    th_tec = candidates_df["Th_TEC"].to_numpy(dtype=float)

    return (
        (tevp >= 0.5)
        & (thot > float(ambient_temp_c) + 1.0)
        & (th_tec > tcold + 1.0)
        & (thot > tcold)
        & (th_tec > tevp)
        & (tcold >= tevp - 1.0)
    )


def _extract_validated_machine_bounds(
    adapter: AWGModelInterface,
    dataset_ranges: Optional[Dict[str, Dict[str, float]]],
    machine_bounds: Dict[str, Dict[str, Any]],
) -> Dict[str, Dict[str, float]]:
    """Build validated operating bounds from model metadata and AWG_Dataset_clean.csv."""
    adapter_bounds = adapter.get_validated_bounds()
    resolved: Dict[str, Dict[str, float]] = {}
    for key in ("Tevp", "Thot", "Tcold", "Th_TEC"):
        if key in adapter_bounds:
            resolved[key] = {
                "min": float(adapter_bounds[key]["min"]),
                "max": float(adapter_bounds[key]["max"]),
            }
        elif dataset_ranges and key in dataset_ranges:
            resolved[key] = {
                "min": float(dataset_ranges[key]["min"]),
                "max": float(dataset_ranges[key]["max"]),
            }
        elif key in machine_bounds and "dataset_min" in machine_bounds[key]:
            resolved[key] = {
                "min": float(machine_bounds[key]["dataset_min"]),
                "max": float(machine_bounds[key]["dataset_max"]),
            }
        else:
            b = machine_bounds[key]
            resolved[key] = {"min": float(b["min"]), "max": float(b["max"])}
    return resolved


def _build_candidate_grid(
    machine_bounds: Dict[str, Dict[str, Any]],
    validated_bounds: Dict[str, Dict[str, float]],
    allow_extended_cooling: bool,
) -> pd.DataFrame:
    """
    Construct structured 4D candidate grid across (Tevp, Thot, Tcold, Th_TEC).

    Always covers the validated dataset domain; optionally includes sub-dew-point
    extended cooling points (Tevp down to 2 °C, Tcold down to 6 °C) tagged with
    `is_validated_domain = False`.
    """
    tevp_val = np.linspace(validated_bounds["Tevp"]["min"], validated_bounds["Tevp"]["max"], 5)
    thot_val = np.linspace(validated_bounds["Thot"]["min"], validated_bounds["Thot"]["max"], 3)
    tcold_val = np.linspace(validated_bounds["Tcold"]["min"], validated_bounds["Tcold"]["max"], 4)
    thtec_val = np.linspace(validated_bounds["Th_TEC"]["min"], validated_bounds["Th_TEC"]["max"], 3)

    grids: List[pd.DataFrame] = []
    g_v = np.meshgrid(tevp_val, thot_val, tcold_val, thtec_val, indexing="ij")
    df_val = pd.DataFrame({
        "Tevp": np.round(g_v[0].ravel(), 2),
        "Thot": np.round(g_v[1].ravel(), 2),
        "Tcold": np.round(g_v[2].ravel(), 2),
        "Th_TEC": np.round(g_v[3].ravel(), 2),
        "is_validated_domain": True,
    })
    grids.append(df_val)

    if allow_extended_cooling:
        ext_tevp_min = max(2.0, float(machine_bounds["Tevp"]["min"]))
        ext_tevp_max = max(ext_tevp_min + 1.0, validated_bounds["Tevp"]["min"] - 1.0)
        tevp_ext = np.linspace(ext_tevp_min, ext_tevp_max, 5)
        tcold_ext_min = max(6.0, float(machine_bounds["Tcold"]["min"]))
        tcold_ext = np.linspace(tcold_ext_min, validated_bounds["Tcold"]["max"], 4)
        g_e = np.meshgrid(tevp_ext, thot_val, tcold_ext, thtec_val, indexing="ij")
        df_ext = pd.DataFrame({
            "Tevp": np.round(g_e[0].ravel(), 2),
            "Thot": np.round(g_e[1].ravel(), 2),
            "Tcold": np.round(g_e[2].ravel(), 2),
            "Th_TEC": np.round(g_e[3].ravel(), 2),
            "is_validated_domain": False,
        })
        grids.append(df_ext)

    combined = pd.concat(grids, ignore_index=True)
    return combined.drop_duplicates(subset=["Tevp", "Thot", "Tcold", "Th_TEC"], keep="first").reset_index(drop=True)


def _attach_environmental_features(
    cand_df: pd.DataFrame,
    env_features: Dict[str, float],
) -> pd.DataFrame:
    """Attach environmental telemetry and dataset column aliases onto candidate DataFrame."""
    from models.model_interface import DEFAULT_MODEL_FEATURE_SCHEMA

    df = cand_df.copy()
    for key, val in env_features.items():
        if key not in ("Tevp", "Thot", "Tcold", "Th_TEC"):
            df[key] = float(val)
    for item in DEFAULT_MODEL_FEATURE_SCHEMA:
        k, ds_col = item["key"], item["dataset_col"]
        if k in df.columns and ds_col not in df.columns:
            df[ds_col] = df[k]
    return df


def _parse_iso_temporal(time_str: str) -> tuple[float, float, float]:
    """Extract (month, day, decimal_hour) from an Open-Meteo ISO timestamp."""
    try:
        dt = datetime.fromisoformat(str(time_str))
        return float(dt.month), float(dt.day), float(dt.hour + dt.minute / 60.0)
    except ValueError:
        now = datetime.now()
        return float(now.month), float(now.day), float(now.hour + now.minute / 60.0)


def simulate_production_trajectory(
    weather_data: Optional[Dict[str, Any]],
    machine_params: Dict[str, float],
    target_litres: float,
    horizon_hours: int = 24,
    start_hour_offset: int = 0,
    adapter: Optional[AWGModelInterface] = None,
) -> ProductionTimeEstimate:
    """
    Perform hourly time-step simulation using the active physics-based ML model
    over Open-Meteo's hourly forecast and integrate cumulative water accumulation.
    """
    active_adapter = adapter or get_active_model_adapter()
    status = active_adapter.get_status()

    if not status.is_connected:
        return ProductionTimeEstimate(
            available=False,
            target_litres=target_litres,
            current_rate_l_per_h=None,
            effective_avg_rate_l_per_h=None,
            estimated_hours=None,
            formatted_duration="MODEL INTEGRATION PENDING",
            calculation_method="MODEL_PENDING",
            reaches_target_within_horizon=False,
            horizon_hours=horizon_hours,
            horizon_cumulative_litres=None,
        )

    base_features, missing = assemble_feature_dict(weather_data, machine_params)
    if not weather_data or missing:
        return ProductionTimeEstimate(
            available=False,
            target_litres=target_litres,
            current_rate_l_per_h=None,
            effective_avg_rate_l_per_h=None,
            estimated_hours=None,
            formatted_duration="N/A",
            calculation_method="NOT_FEASIBLE",
            reaches_target_within_horizon=False,
            horizon_hours=horizon_hours,
            horizon_cumulative_litres=None,
        )

    cur_df = _attach_environmental_features(pd.DataFrame([machine_params]), base_features)
    cur_rates = active_adapter.predict_rate_l_per_h(cur_df)
    if cur_rates is None:
        return ProductionTimeEstimate(
            available=False,
            target_litres=target_litres,
            current_rate_l_per_h=None,
            effective_avg_rate_l_per_h=None,
            estimated_hours=None,
            formatted_duration="RATE SEMANTICS UNVERIFIED",
            calculation_method="NOT_FEASIBLE",
            reaches_target_within_horizon=False,
            horizon_hours=horizon_hours,
            horizon_cumulative_litres=None,
        )
    current_rate = float(cur_rates[0])

    hourly_series = weather_data.get("hourly_series") or []
    valid_slice: List[Dict[str, Any]] = []
    for row in hourly_series[start_hour_offset:start_hour_offset + horizon_hours]:
        if (
            row.get("ambient_temp_c") is not None
            and row.get("relative_humidity_pct") is not None
            and row.get("dew_point_c") is not None
            and row.get("pressure_mmhg") is not None
        ):
            valid_slice.append(row)

    if valid_slice:
        feat_rows: List[Dict[str, float]] = []
        times: List[str] = []
        for row in valid_slice:
            month_v, day_v, solar_hr_v = _parse_iso_temporal(str(row.get("time", "")))
            feat_rows.append({
                "Tevp": float(machine_params["Tevp"]),
                "Thot": float(machine_params["Thot"]),
                "Tcold": float(machine_params["Tcold"]),
                "Th_TEC": float(machine_params["Th_TEC"]),
                "Month": month_v,
                "Day": day_v,
                "Solar_Hours": solar_hr_v,
                "ambient_temp": float(row["ambient_temp_c"]),
                "relative_humidity": float(row["relative_humidity_pct"]),
                "dew_point": float(row["dew_point_c"]),
                "pressure_mmhg": float(row["pressure_mmhg"]),
                "wind_speed": float(row.get("wind_speed_ms") or 0.0),
                "solar_radiation": float(row.get("solar_radiation_wm2") or 0.0),
            })
            times.append(str(row.get("time", "")))

        traj_in_df = _attach_environmental_features(pd.DataFrame(feat_rows), {})
        if hasattr(active_adapter, "predict_trajectory_df"):
            rates = active_adapter.predict_trajectory_df(traj_in_df)
        else:
            rates = active_adapter.predict_rate_l_per_h(traj_in_df)
        if rates is None:
            rates = np.full(len(valid_slice), current_rate, dtype=float)
        calc_method_base = "HOURLY_FORECAST_INTEGRATION"
    else:
        rates = np.full(horizon_hours, current_rate, dtype=float)
        times = [f"+{h + 1}h" for h in range(horizon_hours)]
        traj_in_df = pd.DataFrame([
            {
                "ambient_temp": base_features["ambient_temp"],
                "relative_humidity": base_features["relative_humidity"],
                "dew_point": base_features["dew_point"],
            }
            for _ in range(horizon_hours)
        ])
        calc_method_base = "CONSTANT_RATE_ESTIMATE"

    cum_litres = np.cumsum(rates)
    horizon_cum = float(cum_litres[-1]) if len(cum_litres) > 0 else 0.0
    avg_rate = float(np.mean(rates)) if len(rates) > 0 else 0.0

    traj_df = pd.DataFrame({
        "hour_index": np.arange(1, len(rates) + 1, dtype=int),
        "timestamp": times,
        "hourly_rate_l_h": np.round(rates, 4),
        "cumulative_litres": np.round(cum_litres, 4),
        "ambient_temp_c": np.round(traj_in_df["ambient_temp"].to_numpy(dtype=float), 2),
        "relative_humidity_pct": np.round(traj_in_df["relative_humidity"].to_numpy(dtype=float), 1),
        "dew_point_c": np.round(traj_in_df["dew_point"].to_numpy(dtype=float), 2),
    })

    if target_litres <= 0.0:
        return ProductionTimeEstimate(
            available=True,
            target_litres=0.0,
            current_rate_l_per_h=round(current_rate, 4),
            effective_avg_rate_l_per_h=round(avg_rate, 4),
            estimated_hours=0.0,
            formatted_duration="0h 00m",
            calculation_method="ZERO_TARGET",
            reaches_target_within_horizon=avg_rate > 1e-4,
            horizon_hours=len(rates),
            horizon_cumulative_litres=round(horizon_cum, 4),
            trajectory_df=traj_df,
        )

    # Integrate exact crossing hour when cumulative water meets target_litres
    crossing_hours: Optional[float] = None
    prev_cum = 0.0
    for idx, (r_val, c_val) in enumerate(zip(rates, cum_litres)):
        if c_val >= target_litres - 1e-9:
            if r_val > 1e-9:
                frac = max(0.0, min(1.0, (target_litres - prev_cum) / float(r_val)))
            else:
                frac = 1.0
            crossing_hours = float(idx) + frac
            break
        prev_cum = float(c_val)

    if crossing_hours is not None:
        return ProductionTimeEstimate(
            available=True,
            target_litres=target_litres,
            current_rate_l_per_h=round(current_rate, 4),
            effective_avg_rate_l_per_h=round(avg_rate, 4),
            estimated_hours=round(crossing_hours, 2),
            formatted_duration=format_hours_minutes(crossing_hours),
            calculation_method=calc_method_base,
            reaches_target_within_horizon=True,
            horizon_hours=len(rates),
            horizon_cumulative_litres=round(horizon_cum, 4),
            trajectory_df=traj_df,
        )

    if avg_rate > 1e-4:
        est_hours = target_litres / avg_rate
        return ProductionTimeEstimate(
            available=True,
            target_litres=target_litres,
            current_rate_l_per_h=round(current_rate, 4),
            effective_avg_rate_l_per_h=round(avg_rate, 4),
            estimated_hours=round(est_hours, 2),
            formatted_duration=format_hours_minutes(est_hours),
            calculation_method="FORECAST_PLUS_RATE_EXTRAPOLATION",
            reaches_target_within_horizon=False,
            horizon_hours=len(rates),
            horizon_cumulative_litres=round(horizon_cum, 4),
            trajectory_df=traj_df,
        )

    return ProductionTimeEstimate(
        available=True,
        target_litres=target_litres,
        current_rate_l_per_h=round(current_rate, 4),
        effective_avg_rate_l_per_h=round(avg_rate, 4),
        estimated_hours=None,
        formatted_duration="N/A",
        calculation_method="NOT_FEASIBLE",
        reaches_target_within_horizon=False,
        horizon_hours=len(rates),
        horizon_cumulative_litres=round(horizon_cum, 4),
        trajectory_df=traj_df,
    )


def _check_domain_boundaries(
    best_params: Dict[str, float],
    weather_data: Dict[str, Any],
    validated_machine_bounds: Dict[str, Dict[str, float]],
    adapter: AWGModelInterface,
) -> tuple[bool, List[str], List[str]]:
    """Check whether recommended machine parameters & live weather lie inside validated bounds."""
    extrap_params: List[str] = []
    warnings: List[str] = []

    for key in ("Tevp", "Thot", "Tcold", "Th_TEC"):
        b = validated_machine_bounds[key]
        val = float(best_params[key])
        if val < b["min"] - 1e-6 or val > b["max"] + 1e-6:
            extrap_params.append(key)
            warnings.append(
                f"{key} = {val:.1f} °C is outside the dataset/model validated range "
                f"[{b['min']:.1f}, {b['max']:.1f}] °C (extrapolated via physics equations)."
            )

    adapter_bounds = adapter.get_validated_bounds()
    env_checks = [
        ("ambient_temp", "ambient_temp_c", "Ambient Temperature", "°C"),
        ("relative_humidity", "relative_humidity_pct", "Relative Humidity", "%"),
        ("dew_point", "dew_point_c", "Dew Point", "°C"),
        ("pressure_mmhg", "pressure_mmhg", "Atmospheric Pressure", "mmHg"),
        ("wind_speed", "wind_speed_ms", "Wind Speed", "m/s"),
    ]
    for b_key, w_key, label, unit in env_checks:
        val = weather_data.get(w_key)
        if val is not None and b_key in adapter_bounds:
            b = adapter_bounds[b_key]
            if float(val) < b["min"] - 1e-6 or float(val) > b["max"] + 1e-6:
                warnings.append(
                    f"Live {label} ({float(val):.1f} {unit}) is outside training domain "
                    f"[{b['min']:.1f}, {b['max']:.1f}] {unit}; residual correction is gated."
                )

    return len(extrap_params) == 0, extrap_params, warnings


def run_reverse_awg_optimization(
    target_litres: float,
    location_weather_records: Sequence[tuple[IndianCandidateLocation, Optional[Dict[str, Any]], Dict[str, Any]]],
    current_machine_params: Dict[str, float],
    machine_bounds: Dict[str, Dict[str, Any]],
    dataset_ranges: Optional[Dict[str, Dict[str, float]]] = None,
    horizon_hours: int = 24,
    allow_extended_cooling: bool = True,
    start_hour_offset: int = 0,
    adapter: Optional[AWGModelInterface] = None,
) -> ReverseOptimizationReport:
    """
    Evaluate all candidate Indian locations & valid machine configurations using
    EXCLUSIVELY the active physics-based ML model.

    Returns a complete ReverseOptimizationReport. Never fabricates predictions,
    suitability colors, optimal knobs, or times when the model is disconnected.
    """
    active_adapter = adapter or get_active_model_adapter()
    status = active_adapter.get_status()
    domain_mode = "EXTENDED_COOLING" if allow_extended_cooling else "STRICT_DATASET"

    fetched_ts = next(
        (w.get("fetched_at_utc") for _, w, _ in location_weather_records if w and w.get("fetched_at_utc")),
        None,
    )

    if not status.is_connected:
        pending_results = [
            LocationOptimizationResult(
                location=loc,
                weather_data=w_data,
                koppen=koppen,
                suitability_tier="MODEL_PENDING",
                marker_color="gray",
                rank=None,
                composite_score=None,
                feasibility_warnings=[
                    "PHYSICS-BASED MODEL INTEGRATION PENDING: Connect teammate's model to evaluate suitability."
                ],
            )
            for loc, w_data, koppen in location_weather_records
        ]
        return ReverseOptimizationReport(
            model_connected=False,
            status_label="PHYSICS-BASED MODEL INTEGRATION PENDING",
            target_litres=target_litres,
            horizon_hours=horizon_hours,
            domain_mode=domain_mode,
            all_locations=pending_results,
            top_five=pending_results[:5],
            any_feasible=False,
            model_name=status.model_name,
            weather_fetched_at_utc=fetched_ts,
        )

    validated_machine_bounds = _extract_validated_machine_bounds(
        active_adapter, dataset_ranges, machine_bounds
    )
    base_grid = _build_candidate_grid(
        machine_bounds=machine_bounds,
        validated_bounds=validated_machine_bounds,
        allow_extended_cooling=allow_extended_cooling,
    )

    results: List[LocationOptimizationResult] = []
    for loc, w_data, koppen in location_weather_records:
        base_features, missing = assemble_feature_dict(w_data, current_machine_params)
        if not w_data or missing:
            results.append(
                LocationOptimizationResult(
                    location=loc,
                    weather_data=w_data,
                    koppen=koppen,
                    suitability_tier="UNSUITABLE",
                    marker_color="red",
                    rank=None,
                    composite_score=0.0,
                    limiting_factors=[f"Missing live weather telemetry: {', '.join(missing) or 'API unreachable'}."],
                    feasibility_warnings=["Weather API telemetry unavailable for this location."],
                )
            )
            continue

        ta = float(w_data["ambient_temp_c"])
        rh = float(w_data["relative_humidity_pct"])
        dp = float(w_data["dew_point_c"])

        phys_mask = validate_physical_machine_candidates(base_grid, ta)
        valid_grid = base_grid[phys_mask].reset_index(drop=True)

        if valid_grid.empty:
            results.append(
                LocationOptimizationResult(
                    location=loc,
                    weather_data=w_data,
                    koppen=koppen,
                    suitability_tier="UNSUITABLE",
                    marker_color="red",
                    rank=None,
                    composite_score=0.0,
                    limiting_factors=["No candidate machine configuration satisfied physical thermal constraints."],
                    feasibility_warnings=[f"Ambient temp {ta:.1f} °C prevented valid heat rejection states."],
                )
            )
            continue

        eval_df = _attach_environmental_features(valid_grid, base_features)
        rates = active_adapter.predict_rate_l_per_h(eval_df)
        if rates is None:
            results.append(
                LocationOptimizationResult(
                    location=loc,
                    weather_data=w_data,
                    koppen=koppen,
                    suitability_tier="MODEL_PENDING",
                    marker_color="gray",
                    rank=None,
                    composite_score=None,
                    feasibility_warnings=["Connected model does not declare verified hourly rate semantics."],
                )
            )
            continue

        valid_grid = valid_grid.copy()
        valid_grid["pred_rate_l_h"] = rates

        # Prefer validated-domain candidates whenever they meet target or produce positive yield
        val_only = valid_grid[valid_grid["is_validated_domain"]]
        val_achieves = val_only[
            (val_only["pred_rate_l_h"] * float(horizon_hours) >= max(target_litres, 1e-4))
            if target_litres > 0
            else (val_only["pred_rate_l_h"] > 1e-4)
        ]

        if not val_achieves.empty:
            pool = val_achieves
        elif not val_only.empty and float(val_only["pred_rate_l_h"].max()) > 0.05 and not allow_extended_cooling:
            pool = val_only
        else:
            pool = valid_grid

        pool = pool.sort_values(
            by=["pred_rate_l_h", "is_validated_domain", "Tevp", "Th_TEC"],
            ascending=[False, False, False, True],
        )
        best_row = pool.iloc[0]
        best_params = {
            "Tevp": round(float(best_row["Tevp"]), 2),
            "Thot": round(float(best_row["Thot"]), 2),
            "Tcold": round(float(best_row["Tcold"]), 2),
            "Th_TEC": round(float(best_row["Th_TEC"]), 2),
        }

        within_val, extrap_params, domain_warnings = _check_domain_boundaries(
            best_params=best_params,
            weather_data=w_data,
            validated_machine_bounds=validated_machine_bounds,
            adapter=active_adapter,
        )

        deltas = {
            k: round(best_params[k] - float(current_machine_params[k]), 2)
            for k in ("Tevp", "Thot", "Tcold", "Th_TEC")
        }

        sim_ranges = {
            k: {"min": float(machine_bounds[k]["min"]), "max": float(machine_bounds[k]["max"])}
            for k in ("Tevp", "Thot", "Tcold", "Th_TEC")
        }

        rec_config = MachineConfigRecommendation(
            params=best_params,
            current_params={k: round(float(current_machine_params[k]), 2) for k in ("Tevp", "Thot", "Tcold", "Th_TEC")},
            deltas=deltas,
            valid_ranges=sim_ranges,
            dataset_ranges=validated_machine_bounds,
            within_validated_domain=within_val,
            extrapolated_params=extrap_params,
            extrapolation_warnings=domain_warnings,
            physical_constraints_passed=True,
        )

        time_est = simulate_production_trajectory(
            weather_data=w_data,
            machine_params=best_params,
            target_litres=target_litres,
            horizon_hours=horizon_hours,
            start_hour_offset=start_hour_offset,
            adapter=active_adapter,
        )

        avg_rate = float(time_est.effective_avg_rate_l_per_h or 0.0)
        horizon_out = float(time_est.horizon_cumulative_litres or 0.0)
        reaches_target = bool(time_est.reaches_target_within_horizon)

        if target_litres <= 0.0:
            can_achieve = avg_rate > 0.01
            tier = "SUITABLE" if avg_rate > 0.05 else ("MODERATELY_SUITABLE" if avg_rate > 0.01 else "UNSUITABLE")
        elif reaches_target:
            can_achieve = True
            tier = "SUITABLE"
        elif avg_rate > 0.01 and horizon_out >= 0.35 * target_litres:
            can_achieve = False
            tier = "MODERATELY_SUITABLE"
        else:
            can_achieve = False
            tier = "UNSUITABLE"

        color_map = {"SUITABLE": "green", "MODERATELY_SUITABLE": "orange", "UNSUITABLE": "red"}

        # Grounded limiting factors and suitability notes from model & live physics
        limiting: List[str] = []
        suit_notes: List[str] = []
        if avg_rate <= 0.01:
            limiting.append(
                f"Low ambient dew point ({dp:.1f} °C) limits moisture condensation even at Tevp = {best_params['Tevp']:.1f} °C."
            )
        if rh < 45.0:
            limiting.append(f"Low relative humidity ({rh:.0f}%) reduces intake vapor partial pressure.")
        if ta > 35.0:
            limiting.append(f"Elevated ambient temperature ({ta:.1f} °C) increases condenser heat-rejection burden.")
        if not reaches_target and target_litres > 0.0:
            limiting.append(
                f"Predicted {horizon_hours}h yield ({horizon_out:.2f} L) falls short of {target_litres:.1f} L target."
            )

        if avg_rate > 0.01:
            suit_notes.append(
                f"Model predicts {avg_rate:.3f} L/h average production across forecast window (dew point {dp:.1f} °C, RH {rh:.0f}%)."
            )
        if reaches_target and time_est.estimated_hours is not None:
            suit_notes.append(
                f"Meets {target_litres:.1f} L requirement in ~{time_est.formatted_duration} under physically valid setpoints."
            )

        # Transparent 4-component score computed strictly from model predictions & physical checks
        if target_litres <= 0.0:
            target_score = 40.0 if avg_rate > 0.01 else 0.0
        else:
            target_score = min(1.0, horizon_out / max(target_litres, 1e-6)) * 40.0

        if time_est.estimated_hours is not None and avg_rate > 0.01:
            time_score = 30.0 * (1.0 / (1.0 + time_est.estimated_hours / max(float(horizon_hours), 1.0)))
        else:
            time_score = 0.0

        phys_score = 15.0 if within_val else 10.5
        dp_margin = max(0.0, dp - best_params["Tevp"])
        env_score = min(15.0, (rh / 100.0) * 9.0 + min(6.0, dp_margin * 0.4)) if avg_rate > 0.01 else (rh / 100.0) * 5.0
        composite = round(target_score + time_score + phys_score + env_score, 2)

        results.append(
            LocationOptimizationResult(
                location=loc,
                weather_data=w_data,
                koppen=koppen,
                suitability_tier=tier,
                marker_color=color_map[tier],
                rank=None,
                composite_score=composite,
                score_breakdown={
                    "target_achievement": round(target_score, 2),
                    "production_time": round(time_score, 2),
                    "physical_feasibility": round(phys_score, 2),
                    "environmental_suitability": round(env_score, 2),
                },
                can_achieve_target=can_achieve,
                best_config=rec_config,
                estimated_hourly_rate_l_h=round(avg_rate, 4),
                estimated_horizon_output_l=round(horizon_out, 3),
                time_estimate=time_est,
                limiting_factors=limiting,
                suitability_reasons=suit_notes,
                feasibility_warnings=domain_warnings,
                evaluated_candidates_count=len(valid_grid),
            )
        )

    # Rank all locations strictly by target feasibility, composite score, and shortest production time
    results.sort(
        key=lambda r: (
            1 if r.can_achieve_target else 0,
            float(r.composite_score or 0.0),
            -(float(r.time_estimate.estimated_hours) if (r.time_estimate and r.time_estimate.estimated_hours is not None) else 1e9),
        ),
        reverse=True,
    )
    for idx, res in enumerate(results, start=1):
        res.rank = idx

    top_five = results[:5]
    any_feasible = any(r.can_achieve_target for r in results)

    infeasibility_explanation: Optional[str] = None
    alternative_suggestions: List[str] = []
    if target_litres > 0.0 and not any_feasible:
        best_avail = results[0] if results else None
        max_yield = best_avail.estimated_horizon_output_l if best_avail else 0.0
        best_city = best_avail.location.name if best_avail else "available locations"
        infeasibility_explanation = (
            f"None of the {len(results)} evaluated Indian locations can generate {target_litres:.1f} L "
            f"within the {horizon_hours}-hour evaluation window under current weather conditions "
            f"(highest predicted {horizon_hours}h yield is {max_yield or 0.0:.2f} L in {best_city})."
        )
        alternative_suggestions = [
            f"Increase evaluation horizon beyond {horizon_hours} hours (e.g., 48h) or reduce water target below {max_yield or 0.0:.1f} L.",
            "Enable extended sub-dew-point evaporator cooling (Tevp < 21 °C) if strict dataset bounds are active.",
            "Prioritize coastal/monsoon stations (e.g., Kochi, Thiruvananthapuram, Mangaluru, Port Blair) with higher dew points.",
        ]

    status_label = (
        "OPTIMIZATION COMPLETE"
        if (any_feasible or target_litres == 0.0)
        else "TARGET WATER OUTPUT NOT FEASIBLE UNDER CURRENT CONDITIONS"
    )

    return ReverseOptimizationReport(
        model_connected=True,
        status_label=status_label,
        target_litres=target_litres,
        horizon_hours=horizon_hours,
        domain_mode=domain_mode,
        all_locations=results,
        top_five=top_five,
        any_feasible=any_feasible,
        infeasibility_explanation=infeasibility_explanation,
        alternative_suggestions=alternative_suggestions,
        evaluated_candidates_per_location=len(base_grid),
        model_name=status.model_name,
        weather_fetched_at_utc=fetched_ts,
    )
