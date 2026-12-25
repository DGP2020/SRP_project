"""Trustworthiness evaluation, agreement scoring, sensitivity sweeps, and physical law checks."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from models.model_interface import AWGModelInterface, SRPModelAdapter
from models.prediction_service import assemble_feature_dict
from physics.thermodynamics import (
    calculate_awg_thermodynamics,
    dew_point_from_vapor_pressure_c,
    saturation_vapor_pressure_pa,
)


TRUSTWORTHINESS_DISCLAIMER = (
    "Agreement between the ML model and thermodynamic calculations indicates physical "
    "consistency under the evaluated conditions. It does not independently establish "
    "model accuracy or real-world reliability."
)

HARDWARE_REFERENCE_PRESETS: Dict[str, Dict[str, Any]] = {
    "srp_bench": {
        "label": "SRP Bench (115 CFM)",
        "subtitle": "195.4 m³/h · η=0.35",
        "volumetric_airflow_m3_h": 195.39,
        "air_mass_flow_kg_s": None,
        "cooling_capacity_kw": None,
        "system_efficiency": 0.35,
        "operation_hours": 1.0,
    },
    "compact": {
        "label": "Compact Unit",
        "subtitle": "100 m³/h · η=0.45",
        "volumetric_airflow_m3_h": 100.0,
        "air_mass_flow_kg_s": None,
        "cooling_capacity_kw": None,
        "system_efficiency": 0.45,
        "operation_hours": 1.0,
    },
    "industrial": {
        "label": "Industrial Unit",
        "subtitle": "500 m³/h · η=0.55",
        "volumetric_airflow_m3_h": 500.0,
        "air_mass_flow_kg_s": None,
        "cooling_capacity_kw": None,
        "system_efficiency": 0.55,
        "operation_hours": 1.0,
    },
    "clear": {
        "label": "Clear Specs",
        "subtitle": "Intensive psychrometrics only",
        "volumetric_airflow_m3_h": None,
        "air_mass_flow_kg_s": None,
        "cooling_capacity_kw": None,
        "system_efficiency": None,
        "operation_hours": 1.0,
    },
}

_SRP_TO_CANONICAL_FEATURE: Dict[str, str] = {
    "Ambient_Temp": "ambient_temp",
    "Relative_Humidity": "relative_humidity",
    "Dew_Point_Temp": "dew_point",
    "Absolute_Pressure": "pressure_mmhg",
    "Wind_Speed": "wind_speed",
    "Solar_Radiation": "solar_radiation",
    "Tevp": "Tevp",
    "Thot": "Thot",
    "Tcold": "Tcold",
    "Th_TEC": "Th_TEC",
}


@dataclass
class PhysicalLawCheck:
    """Structured outcome for a single physical invariant verification check."""

    law_id: str
    title: str
    status: str  # PASS | WARN | FAIL | PENDING
    summary: str
    detail: str


@dataclass
class TrustworthinessAssessment:
    """Structured result comparing ML prediction against thermodynamic calculation."""

    agreement_status: str  # HIGH AGREEMENT | MODERATE AGREEMENT | LOW AGREEMENT | INSUFFICIENT DATA
    compatibility_score: Optional[float]  # 0-100 scale when both outputs exist
    absolute_difference_l: Optional[float]
    percentage_deviation: Optional[float]
    warnings: List[str] = field(default_factory=list)
    out_of_range_features: List[Dict[str, Any]] = field(default_factory=list)
    disclaimer: str = TRUSTWORTHINESS_DISCLAIMER


def evaluate_trustworthiness(
    ml_output_l: Optional[float],
    thermo_output_l: Optional[float],
    thermo_status: str,
    thermo_missing_params: List[str],
    weather_data: Optional[Dict[str, Any]],
    machine_params: Dict[str, float],
    dataset_ranges: Optional[Dict[str, Dict[str, float]]] = None,
    high_threshold_pct: float = 15.0,
    moderate_threshold_pct: float = 35.0,
    zero_abs_tol_l: float = 0.05,
) -> TrustworthinessAssessment:
    """
    Compare ML and thermodynamic predictions, check dataset range boundaries,
    and produce transparent agreement status and warnings.
    """
    warnings: List[str] = []
    out_of_range: List[Dict[str, Any]] = []

    # Check environmental and machine parameters against AWG_Dataset_clean.csv observed ranges
    if dataset_ranges:
        checks = [
            ("ambient_temp", (weather_data or {}).get("ambient_temp_c"), "Ambient Temperature (°C)"),
            ("relative_humidity", (weather_data or {}).get("relative_humidity_pct"), "Relative Humidity (%)"),
            ("wind_speed", (weather_data or {}).get("wind_speed_ms"), "Wind Speed (m/s)"),
            ("pressure_mmhg", (weather_data or {}).get("pressure_mmhg"), "Pressure (mmHg)"),
            ("solar_radiation", (weather_data or {}).get("solar_radiation_wm2"), "Solar Radiation (W/m²)"),
            ("dew_point", (weather_data or {}).get("dew_point_c"), "Dew Point (°C)"),
            ("Tevp", machine_params.get("Tevp"), "Evaporator Temp Tevp (°C)"),
            ("Thot", machine_params.get("Thot"), "Hot-Side Temp Thot (°C)"),
            ("Tcold", machine_params.get("Tcold"), "Cold-Side Temp Tcold (°C)"),
            ("Th_TEC", machine_params.get("Th_TEC"), "TEC Hot-Side Temp Th,TEC (°C)"),
        ]
        for col, val, label in checks:
            if val is not None and col in dataset_ranges:
                r = dataset_ranges[col]
                if float(val) < r["min"] or float(val) > r["max"]:
                    out_of_range.append({
                        "Parameter": label,
                        "Current Value": round(float(val), 2),
                        "Dataset Min": round(r["min"], 2),
                        "Dataset Max": round(r["max"], 2),
                    })
                    warnings.append(
                        f"{label} ({float(val):.2f}) is outside the observed AWG_Dataset_clean.csv range "
                        f"[{r['min']:.2f}, {r['max']:.2f}]."
                    )

    if thermo_status == "INCOMPLETE_SPECS" or thermo_missing_params:
        warnings.append(
            "Thermodynamic hardware specifications are incomplete: "
            + ", ".join(thermo_missing_params)
            + "."
        )
    if not weather_data:
        warnings.append("Live environmental telemetry has not been fetched yet.")
    if ml_output_l is None:
        warnings.append("ML model prediction is unavailable (model not integrated yet).")

    if ml_output_l is None or thermo_output_l is None:
        return TrustworthinessAssessment(
            agreement_status="INSUFFICIENT DATA",
            compatibility_score=None,
            absolute_difference_l=None,
            percentage_deviation=None,
            warnings=warnings,
            out_of_range_features=out_of_range,
        )

    abs_diff = abs(float(ml_output_l) - float(thermo_output_l))

    # Safe handling when thermodynamic prediction is 0 or near-zero
    if abs(float(thermo_output_l)) <= 1e-6:
        pct_dev: Optional[float] = 0.0 if abs_diff <= zero_abs_tol_l else None
        if abs_diff <= zero_abs_tol_l:
            status = "HIGH AGREEMENT"
            score = 100.0
        elif abs_diff <= 0.25:
            status = "MODERATE AGREEMENT"
            score = 65.0
        else:
            status = "LOW AGREEMENT"
            score = max(0.0, 40.0 - abs_diff * 10.0)
            warnings.append(
                f"Thermodynamic engine predicts 0.000 L (non-condensing state), while ML model predicts "
                f"{ml_output_l:.3f} L — physical violation check triggered."
            )
    else:
        pct_dev = (abs_diff / abs(float(thermo_output_l))) * 100.0
        score = max(0.0, min(100.0, 100.0 - pct_dev))
        if pct_dev <= high_threshold_pct:
            status = "HIGH AGREEMENT"
        elif pct_dev <= moderate_threshold_pct:
            status = "MODERATE AGREEMENT"
        else:
            status = "LOW AGREEMENT"
            warnings.append(
                f"ML prediction ({ml_output_l:.3f} L) deviates by {pct_dev:.1f}% from thermodynamic "
                f"calculation ({thermo_output_l:.3f} L)."
            )

    return TrustworthinessAssessment(
        agreement_status=status,
        compatibility_score=round(score, 1),
        absolute_difference_l=round(abs_diff, 4),
        percentage_deviation=round(pct_dev, 2) if pct_dev is not None else None,
        warnings=warnings,
        out_of_range_features=out_of_range,
    )


def scale_ml_output_for_duration(
    raw_ml_output: Optional[float],
    output_semantics: str,
    measurement_interval_hours: Optional[float],
    operation_hours: float,
) -> tuple[Optional[float], Optional[float]]:
    """
    Scale raw ML prediction to `(period_litres, hourly_rate_l_per_h)` matching Page 1 semantics.
    """
    if raw_ml_output is None:
        return None, None
    op_hrs = max(float(operation_hours), 1e-6)
    val = float(raw_ml_output)
    if output_semantics == "rate_l_per_h":
        hourly_rate = val
        period_litres = round(hourly_rate * op_hrs, 4)
    elif output_semantics == "per_interval_l" and measurement_interval_hours and measurement_interval_hours > 0:
        hourly_rate = round(val / float(measurement_interval_hours), 4)
        period_litres = round(hourly_rate * op_hrs, 4)
    else:
        period_litres = round(val, 4)
        hourly_rate = round(period_litres / op_hrs, 4)
    return period_litres, hourly_rate


def build_domain_audit_rows(
    weather_data: Optional[Dict[str, Any]],
    machine_params: Dict[str, float],
    dataset_ranges: Optional[Dict[str, Dict[str, float]]],
    model_bounds: Optional[Dict[str, Dict[str, float]]],
    model_ood_features: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """
    Build a 10-feature domain audit comparing current values against both
    `AWG_Dataset_clean.csv` observed ranges and model-validated bounds.
    """
    w = weather_data or {}
    ds_r = dataset_ranges or {}
    m_b = model_bounds or {}
    canonical_ood = {
        _SRP_TO_CANONICAL_FEATURE.get(name, name) for name in (model_ood_features or [])
    }

    specs = [
        ("ambient_temp", w.get("ambient_temp_c"), "Ambient Temperature", "°C"),
        ("relative_humidity", w.get("relative_humidity_pct"), "Relative Humidity", "%"),
        ("dew_point", w.get("dew_point_c"), "Dew Point Temperature", "°C"),
        ("pressure_mmhg", w.get("pressure_mmhg"), "Atmospheric Pressure", "mmHg"),
        ("wind_speed", w.get("wind_speed_ms"), "Wind Speed", "m/s"),
        ("solar_radiation", w.get("solar_radiation_wm2"), "Solar Radiation", "W/m²"),
        ("Tevp", machine_params.get("Tevp"), "Evaporator Temp (Tevp)", "°C"),
        ("Thot", machine_params.get("Thot"), "Hot-Side Temp (Thot)", "°C"),
        ("Tcold", machine_params.get("Tcold"), "Cold-Side Temp (Tcold)", "°C"),
        ("Th_TEC", machine_params.get("Th_TEC"), "TEC Hot-Side (Th,TEC)", "°C"),
    ]

    rows: List[Dict[str, Any]] = []
    for key, raw_val, label, unit in specs:
        val = float(raw_val) if raw_val is not None else None
        ds_entry = ds_r.get(key)
        mb_entry = m_b.get(key)

        ds_str = f"{ds_entry['min']:.1f} – {ds_entry['max']:.1f}" if ds_entry else "—"
        mb_str = f"{mb_entry['min']:.1f} – {mb_entry['max']:.1f}" if mb_entry else "—"

        if val is None:
            status = "No Data"
        else:
            in_ds = ds_entry is None or (float(ds_entry["min"]) <= val <= float(ds_entry["max"]))
            in_mb = mb_entry is None or (float(mb_entry["min"]) <= val <= float(mb_entry["max"]))
            if key in canonical_ood or not in_mb:
                status = "Model OOD"
            elif not in_ds:
                status = "Dataset OOD"
            else:
                status = "In-Domain"

        rows.append({
            "Parameter": label,
            "Unit": unit,
            "Current": round(val, 2) if val is not None else None,
            "Dataset Range": ds_str,
            "Model Bounds": mb_str,
            "Status": status,
        })
    return rows


def compute_sensitivity_sweep(
    sweep_axis: str,
    weather_data: Optional[Dict[str, Any]],
    machine_params: Dict[str, float],
    thermo_specs: Dict[str, Any],
    machine_bounds: Dict[str, Dict[str, Any]],
    adapter: Optional[AWGModelInterface] = None,
    n_points: int = 25,
) -> pd.DataFrame:
    """
    Sweep either `Tevp` or `RH` across operating range, returning hourly rates (L/h)
    from both the thermodynamic engine and the active ML adapter.
    """
    if not weather_data:
        return pd.DataFrame()

    w_base = dict(weather_data)
    if sweep_axis == "Tevp":
        dp = w_base.get("dew_point_c")
        b = machine_bounds.get("Tevp", {"min": -10.0, "max": 25.0})
        b_min, b_max = float(b["min"]), float(b["max"])
        if dp is not None:
            lo = max(-5.0, min(b_min, float(dp) - 10.0))
            hi = min(35.0, max(b_max, float(dp) + 6.0))
        else:
            lo, hi = -2.0, 30.0
        axis_vals = np.round(np.linspace(lo, hi, n_points), 2)
    elif sweep_axis == "RH":
        axis_vals = np.round(np.linspace(15.0, 95.0, n_points), 1)
    else:
        raise ValueError(f"Unsupported sweep_axis: {sweep_axis}")

    records: List[Dict[str, Any]] = []
    feature_rows: List[Dict[str, float]] = []

    for x_val in axis_vals:
        w_pt = dict(w_base)
        m_pt = dict(machine_params)
        if sweep_axis == "Tevp":
            m_pt["Tevp"] = float(x_val)
        else:
            rh_val = float(x_val)
            w_pt["relative_humidity_pct"] = rh_val
            ta_val = w_pt.get("ambient_temp_c")
            if ta_val is not None:
                ea_pa = (rh_val / 100.0) * saturation_vapor_pressure_pa(float(ta_val))
                w_pt["dew_point_c"] = dew_point_from_vapor_pressure_c(ea_pa)

        t_res = calculate_awg_thermodynamics(
            ambient_temp_c=w_pt.get("ambient_temp_c"),
            relative_humidity_pct=w_pt.get("relative_humidity_pct"),
            pressure_mmhg=w_pt.get("pressure_mmhg"),
            tevp_c=m_pt["Tevp"],
            thot_c=m_pt["Thot"],
            tcold_c=m_pt["Tcold"],
            th_tec_c=m_pt["Th_TEC"],
            dew_point_c=w_pt.get("dew_point_c"),
            air_mass_flow_kg_s=thermo_specs.get("air_mass_flow_kg_s"),
            volumetric_airflow_m3_h=thermo_specs.get("volumetric_airflow_m3_h"),
            cooling_capacity_kw=thermo_specs.get("cooling_capacity_kw"),
            system_efficiency=thermo_specs.get("system_efficiency"),
            operation_hours=1.0,
        )
        records.append({
            sweep_axis: float(x_val),
            "dew_point_c": w_pt.get("dew_point_c"),
            "thermo_rate_l_h": t_res.water_rate_l_per_h,
            "extractable_g_kg": t_res.psychrometrics.get("extractable_moisture_g_kg"),
        })
        feat_dict, _ = assemble_feature_dict(w_pt, m_pt)
        feature_rows.append(feat_dict)

    sweep_df = pd.DataFrame(records)
    if adapter is not None and adapter.get_status().is_connected and feature_rows:
        feat_df = pd.DataFrame(feature_rows)
        ml_rates = adapter.predict_rate_l_per_h(feat_df)
        if ml_rates is None:
            ml_rates = adapter.predict_batch(feat_df)
        sweep_df["ml_rate_l_h"] = np.round(np.asarray(ml_rates, dtype=float), 4)

        if isinstance(adapter, SRPModelAdapter):
            srp_df = adapter._to_srp_dataframe(feat_df)
            _, cap_arr = adapter._physics_baseline_and_cap_vectorized(srp_df)
            cap_arr = np.round(cap_arr, 4)
            sweep_df["psychro_cap_l_h"] = cap_arr
            q90 = adapter.get_trust_metadata().get("conformal_q90")
            if q90 is not None:
                q_val = float(q90)
                ml_arr = sweep_df["ml_rate_l_h"].to_numpy(dtype=float)
                low = np.where(cap_arr <= 0.0, 0.0, np.maximum(0.0, ml_arr - q_val))
                high = np.where(cap_arr <= 0.0, 0.0, np.minimum(cap_arr, ml_arr + q_val))
                sweep_df["conformal_low_l_h"] = np.round(low, 4)
                sweep_df["conformal_high_l_h"] = np.round(high, 4)

    return sweep_df


def run_physical_law_checks(
    weather_data: Optional[Dict[str, Any]],
    machine_params: Dict[str, float],
    thermo_specs: Dict[str, Any],
    machine_bounds: Dict[str, Dict[str, Any]],
    adapter: Optional[AWGModelInterface],
    zero_abs_tol_l: float = 0.05,
    tevp_sweep_df: Optional[pd.DataFrame] = None,
    rh_sweep_df: Optional[pd.DataFrame] = None,
) -> List[PhysicalLawCheck]:
    """
    Evaluate 5 physical invariance laws against the active ML model using live sweeps.
    Returns explicit PENDING states if weather telemetry or the ML model is unavailable.
    """
    law_titles = [
        ("condensation_gate", "Condensation Gate (Tevp ≥ Td ⇒ 0)"),
        ("mass_conservation", "Mass-Conservation Ceiling"),
        ("non_negativity", "Output Non-Negativity (Y ≥ 0)"),
        ("subcooling_monotonicity", "Subcooling Monotonicity (∂Y/∂Tevp ≤ 0)"),
        ("humidity_monotonicity", "Humidity Monotonicity (∂Y/∂RH ≥ 0)"),
    ]
    if not weather_data or adapter is None or not adapter.get_status().is_connected:
        reason = "Awaiting live weather telemetry." if not weather_data else "ML model is not connected."
        return [
            PhysicalLawCheck(law_id=lid, title=title, status="PENDING", summary="Pending", detail=reason)
            for lid, title in law_titles
        ]

    t_df = tevp_sweep_df if tevp_sweep_df is not None else compute_sensitivity_sweep(
        "Tevp", weather_data, machine_params, thermo_specs, machine_bounds, adapter=adapter
    )
    r_df = rh_sweep_df if rh_sweep_df is not None else compute_sensitivity_sweep(
        "RH", weather_data, machine_params, thermo_specs, machine_bounds, adapter=adapter
    )

    checks: List[PhysicalLawCheck] = []
    dp = weather_data.get("dew_point_c")

    # 1. Condensation Gate
    if dp is not None and "ml_rate_l_h" in t_df.columns:
        non_cond = t_df[t_df["Tevp"] >= float(dp) + 0.5]
        if non_cond.empty:
            checks.append(PhysicalLawCheck(
                "condensation_gate", law_titles[0][1], "PASS",
                "No sweep points above dew point",
                f"Dew point ({float(dp):.1f} °C) lies above tested Tevp range.",
            ))
        else:
            max_nc = float(non_cond["ml_rate_l_h"].max())
            if max_nc <= zero_abs_tol_l:
                checks.append(PhysicalLawCheck(
                    "condensation_gate", law_titles[0][1], "PASS",
                    f"Max above Td: {max_nc:.4f} L/h",
                    f"All {len(non_cond)} states with Tevp ≥ {float(dp) + 0.5:.1f} °C stay within ±{zero_abs_tol_l:.2f} L/h.",
                ))
            else:
                checks.append(PhysicalLawCheck(
                    "condensation_gate", law_titles[0][1], "FAIL",
                    f"Violation: {max_nc:.4f} L/h above Td",
                    f"ML predicted {max_nc:.4f} L/h when Tevp ≥ dew point ({float(dp):.1f} °C).",
                ))
    else:
        checks.append(PhysicalLawCheck(
            "condensation_gate", law_titles[0][1], "PENDING",
            "Dew point unavailable", "Cannot evaluate condensation gate without dew point.",
        ))

    # 2. Mass-Conservation Ceiling
    if "ml_rate_l_h" in t_df.columns and "psychro_cap_l_h" in t_df.columns:
        excess = (t_df["ml_rate_l_h"] - t_df["psychro_cap_l_h"]).to_numpy(dtype=float)
        max_excess = float(np.max(excess))
        if max_excess <= 1e-4:
            checks.append(PhysicalLawCheck(
                "mass_conservation", law_titles[1][1], "PASS",
                "0 ceiling violations",
                f"All {len(t_df)} Tevp sweep states remain ≤ psychrometric saturation cap.",
            ))
        else:
            checks.append(PhysicalLawCheck(
                "mass_conservation", law_titles[1][1], "FAIL",
                f"Exceeds cap by {max_excess:.4f} L/h",
                "ML prediction exceeded 100% theoretical moisture extraction.",
            ))
    else:
        checks.append(PhysicalLawCheck(
            "mass_conservation", law_titles[1][1], "PENDING",
            "Psychrometric cap unavailable",
            "Active adapter does not expose a reference airflow ceiling.",
        ))

    # 3. Non-Negativity
    all_ml = np.concatenate([
        t_df["ml_rate_l_h"].to_numpy(dtype=float) if "ml_rate_l_h" in t_df.columns else np.array([]),
        r_df["ml_rate_l_h"].to_numpy(dtype=float) if "ml_rate_l_h" in r_df.columns else np.array([]),
    ])
    if all_ml.size > 0:
        min_ml = float(np.min(all_ml))
        if min_ml >= -1e-6:
            checks.append(PhysicalLawCheck(
                "non_negativity", law_titles[2][1], "PASS",
                f"Min output: {min_ml:.4f} L/h",
                f"All {all_ml.size} evaluated sweep states are non-negative.",
            ))
        else:
            checks.append(PhysicalLawCheck(
                "non_negativity", law_titles[2][1], "FAIL",
                f"Negative output: {min_ml:.4f} L/h",
                "ML model returned a physically impossible negative water yield.",
            ))
    else:
        checks.append(PhysicalLawCheck(
            "non_negativity", law_titles[2][1], "PENDING", "No sweep data", "No ML sweep values available."
        ))

    # 4. Subcooling Monotonicity (below Td, rising Tevp should not increase yield)
    if dp is not None and "ml_rate_l_h" in t_df.columns:
        cond_t = t_df[t_df["Tevp"] < float(dp) - 0.5].sort_values("Tevp")
        if len(cond_t) >= 3:
            vals = cond_t["ml_rate_l_h"].to_numpy(dtype=float)
            diffs = np.diff(vals)
            violations = int(np.sum(diffs > 0.03))
            net_drop = float(vals[0] - vals[-1])
            if violations == 0:
                checks.append(PhysicalLawCheck(
                    "subcooling_monotonicity", law_titles[3][1], "PASS",
                    "Strictly non-increasing",
                    f"Across {len(cond_t)} condensing Tevp steps, yield decreases cleanly as Tevp approaches Td.",
                ))
            elif violations <= max(1, int(0.2 * len(diffs))) and net_drop >= 0.0:
                checks.append(PhysicalLawCheck(
                    "subcooling_monotonicity", law_titles[3][1], "WARN",
                    f"{violations} minor tree-step ripple(s)",
                    f"Net yield drops by {net_drop:.3f} L/h overall, with minor local tree-split step ripples.",
                ))
            else:
                checks.append(PhysicalLawCheck(
                    "subcooling_monotonicity", law_titles[3][1], "FAIL",
                    f"{violations} monotonic inversion(s)",
                    "Predicted yield rises significantly with warmer Tevp in the condensing regime.",
                ))
        else:
            checks.append(PhysicalLawCheck(
                "subcooling_monotonicity", law_titles[3][1], "PENDING",
                "Insufficient condensing range", "Fewer than 3 points lie below dew point.",
            ))
    else:
        checks.append(PhysicalLawCheck(
            "subcooling_monotonicity", law_titles[3][1], "PENDING",
            "Dew point unavailable", "Cannot evaluate subcooling monotonicity without dew point.",
        ))

    # 5. Humidity Monotonicity (rising RH should increase or maintain yield)
    if "ml_rate_l_h" in r_df.columns and len(r_df) >= 3:
        r_sorted = r_df.sort_values("RH")
        active_r = r_sorted[r_sorted["ml_rate_l_h"] > 0.0]
        target_r = active_r if len(active_r) >= 3 else r_sorted
        vals = target_r["ml_rate_l_h"].to_numpy(dtype=float)
        diffs = np.diff(vals)
        violations = int(np.sum(diffs < -0.03))
        net_gain = float(vals[-1] - vals[0])
        if violations == 0:
            checks.append(PhysicalLawCheck(
                "humidity_monotonicity", law_titles[4][1], "PASS",
                "Strictly non-decreasing",
                f"Across {len(target_r)} RH steps, yield rises monotonically with humidity (+{net_gain:.3f} L/h).",
            ))
        elif violations <= max(1, int(0.2 * len(diffs))) and net_gain >= 0.0:
            checks.append(PhysicalLawCheck(
                "humidity_monotonicity", law_titles[4][1], "WARN",
                f"{violations} minor ripple(s)",
                f"Net yield rises by +{net_gain:.3f} L/h with RH, with minor local step ripples.",
            ))
        else:
            checks.append(PhysicalLawCheck(
                "humidity_monotonicity", law_titles[4][1], "FAIL",
                f"{violations} monotonic drop(s)",
                "Predicted yield drops significantly as relative humidity increases.",
            ))
    else:
        checks.append(PhysicalLawCheck(
            "humidity_monotonicity", law_titles[4][1], "PENDING",
            "Insufficient RH sweep", "Fewer than 3 RH sweep points available.",
        ))

    return checks
