"""Dataset loading, cleaning, audit logging, and statistical summary for AWG_Dataset_clean.csv."""

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from utils.config import (
    COLUMN_RENAME_MAP,
    DATASET_CANDIDATE_PATHS,
    MACHINE_PARAMETERS,
    ORIGINAL_DATASET_COLUMNS,
)


@dataclass
class DatasetLoadResult:
    """Container for raw & cleaned AWG dataset along with transparent audit records."""

    available: bool
    source_path: Optional[Path]
    status_message: str
    raw_df: Optional[pd.DataFrame] = None
    clean_df: Optional[pd.DataFrame] = None
    cleaning_log: List[Dict[str, Any]] = field(default_factory=list)
    missing_summary: Optional[pd.DataFrame] = None
    outlier_summary: Optional[pd.DataFrame] = None
    parameter_ranges: Dict[str, Dict[str, float]] = field(default_factory=dict)
    total_records: int = 0
    valid_records: int = 0


def find_dataset_path() -> Optional[Path]:
    """Locate AWG_Dataset_clean.csv (or raw fallback) in standard project paths."""
    for path in DATASET_CANDIDATE_PATHS:
        if path.exists() and path.is_file():
            return path
    return None


def load_and_clean_dataset(csv_path: Optional[Path] = None) -> DatasetLoadResult:
    """
    Load AWG_Dataset_clean.csv (or raw fallback), preserve raw copy, clean consistently, and log all decisions.

    Never fabricates data or silently drops records without recording cleaning flags.
    """
    resolved_path = csv_path or find_dataset_path()
    if resolved_path is None or not resolved_path.exists():
        expected = ", ".join(str(p) for p in DATASET_CANDIDATE_PATHS)
        return DatasetLoadResult(
            available=False,
            source_path=None,
            status_message=(
                f"AWG_Dataset_clean.csv not found. Place the dataset at: {expected}. "
                "Historical charts and dataset-derived parameter bounds will activate automatically once added."
            ),
        )

    cleaning_log: List[Dict[str, Any]] = []

    try:
        raw_df = pd.read_csv(resolved_path, dtype=str, keep_default_na=True)
    except Exception as exc:
        return DatasetLoadResult(
            available=False,
            source_path=resolved_path,
            status_message=f"Failed to read {resolved_path.name}: {exc}",
        )

    # Preserve original raw DataFrame unmodified
    original_raw = raw_df.copy(deep=True)
    df = raw_df.copy(deep=True)

    # 1. Clean column names consistently (collapse embedded newlines/whitespace)
    stripped_cols = {c: re.sub(r"\s+", " ", str(c)).strip() for c in df.columns}
    df.rename(columns=stripped_cols, inplace=True)

    matched_renames = {k: v for k, v in COLUMN_RENAME_MAP.items() if k in df.columns}
    missing_expected = [c for c in ORIGINAL_DATASET_COLUMNS if c not in df.columns]
    df.rename(columns=matched_renames, inplace=True)

    cleaning_log.append({
        "step": "Column Standardization",
        "action": f"Normalized whitespace/newlines and mapped {len(matched_renames)}/{len(ORIGINAL_DATASET_COLUMNS)} canonical columns.",
        "affected_rows": len(df),
        "notes": f"Missing expected columns: {missing_expected}" if missing_expected else "All 14 expected columns matched.",
    })

    # 2. Handle Month, Day, and Solar hours blank cells / formatting
    for cat_col in ("month", "day"):
        if cat_col in df.columns:
            series = df[cat_col].astype("string").str.strip()
            blank_mask = series.isna() | (series == "") | (series.str.lower().isin(["nan", "none", "null"]))
            n_blank = int(blank_mask.sum())
            series = series.mask(blank_mask, pd.NA).ffill()
            df[cat_col] = series
            cleaning_log.append({
                "step": f"Forward-Fill '{cat_col}'",
                "action": f"Converted {n_blank} blank/NA cells to NA and forward-filled from preceding valid record.",
                "affected_rows": n_blank,
                "notes": "Preserves hierarchical spreadsheet export structure without dropping rows.",
            })

    if "solar_hours" in df.columns:
        df["solar_hours"] = df["solar_hours"].astype("string").str.strip()

    # 3. Convert numeric columns safely (excluding categorical/time-slot columns)
    numeric_cols = [
        "Tevp",
        "Thot",
        "Tcold",
        "Th_TEC",
        "solar_radiation",
        "ambient_temp",
        "relative_humidity",
        "wind_speed",
        "pressure_mmhg",
        "dew_point",
        "water_output",
    ]
    coercion_counts: Dict[str, int] = {}
    for col in numeric_cols:
        if col in df.columns:
            raw_non_null = df[col].notna() & (df[col].astype(str).str.strip() != "")
            numeric_series = pd.to_numeric(df[col], errors="coerce")
            newly_na = int((raw_non_null & numeric_series.isna()).sum())
            coercion_counts[col] = newly_na
            df[col] = numeric_series

    total_coerced = sum(coercion_counts.values())
    cleaning_log.append({
        "step": "Numeric Type Coercion",
        "action": f"Safely converted {len([c for c in numeric_cols if c in df.columns])} numeric columns via pd.to_numeric(errors='coerce').",
        "affected_rows": total_coerced,
        "notes": f"Non-numeric tokens coerced to NaN per column: { {k: v for k, v in coercion_counts.items() if v > 0} or 'None' }",
    })

    # Add sequential record index for time-series plotting
    df["record_index"] = np.arange(len(df))

    # 4. Detect missing values
    missing_rows = []
    for col in df.columns:
        if col == "record_index":
            continue
        n_miss = int(df[col].isna().sum())
        missing_rows.append({
            "Column": col,
            "Missing Count": n_miss,
            "Missing (%)": round((n_miss / max(len(df), 1)) * 100.0, 3),
        })
    missing_summary = pd.DataFrame(missing_rows)

    # 5. Detect physically suspicious values & statistical outliers (flag, never silently delete)
    suspicious_flags = pd.DataFrame(index=df.index)
    outlier_rows = []

    physical_checks = [
        ("relative_humidity", lambda s: (s < 0) | (s > 100), "RH outside [0, 100] %"),
        ("water_output", lambda s: s < 0, "Negative water output (< 0 L)"),
        ("solar_radiation", lambda s: (s < 0) | (s > 1400), "Solar radiation outside [0, 1400] W/m2"),
        ("wind_speed", lambda s: s < 0, "Negative wind speed (< 0 m/s)"),
        ("pressure_mmhg", lambda s: (s <= 300) | (s >= 900), "Pressure outside [300, 900] mmHg"),
        ("ambient_temp", lambda s: (s < -40) | (s > 65), "Ambient temp outside [-40, 65] °C"),
    ]

    for col, rule_fn, desc in physical_checks:
        if col in df.columns:
            mask = df[col].notna() & rule_fn(df[col])
            flag_name = f"flag_{col}_physical"
            suspicious_flags[flag_name] = mask
            count = int(mask.sum())
            if count > 0:
                outlier_rows.append({
                    "Column": col,
                    "Check Type": "Physical Bounds",
                    "Rule": desc,
                    "Flagged Rows": count,
                })

    if "dew_point" in df.columns and "ambient_temp" in df.columns:
        dp_mask = df["dew_point"].notna() & df["ambient_temp"].notna() & (df["dew_point"] > df["ambient_temp"] + 0.5)
        suspicious_flags["flag_dew_point_exceeds_ta"] = dp_mask
        if int(dp_mask.sum()) > 0:
            outlier_rows.append({
                "Column": "dew_point",
                "Check Type": "Psychrometric Consistency",
                "Rule": "Dew point > Ambient temp + 0.5 °C",
                "Flagged Rows": int(dp_mask.sum()),
            })

    # IQR-based statistical outlier detection (recorded for audit, not removed)
    for col in numeric_cols:
        if col in df.columns and df[col].notna().sum() >= 10:
            q1 = float(df[col].quantile(0.25))
            q3 = float(df[col].quantile(0.75))
            iqr = q3 - q1
            if iqr > 0:
                iqr_mask = df[col].notna() & ((df[col] < q1 - 3.0 * iqr) | (df[col] > q3 + 3.0 * iqr))
                count = int(iqr_mask.sum())
                if count > 0:
                    outlier_rows.append({
                        "Column": col,
                        "Check Type": "Extreme Statistical (3x IQR)",
                        "Rule": f"[{q1 - 3.0 * iqr:.2f}, {q3 + 3.0 * iqr:.2f}]",
                        "Flagged Rows": count,
                    })

    any_physical_suspicious = (
        suspicious_flags.any(axis=1) if not suspicious_flags.empty else pd.Series(False, index=df.index)
    )
    df["is_physically_suspicious"] = any_physical_suspicious
    outlier_summary = (
        pd.DataFrame(outlier_rows)
        if outlier_rows
        else pd.DataFrame(columns=["Column", "Check Type", "Rule", "Flagged Rows"])
    )

    n_suspicious = int(any_physical_suspicious.sum())
    cleaning_log.append({
        "step": "Physical & Outlier Audit",
        "action": "Flagged physically suspicious records without silent deletion.",
        "affected_rows": n_suspicious,
        "notes": "Original rows preserved; flagged rows are excluded only when computing clean operating percentiles.",
    })

    # 6. Compute parameter ranges from clean (non-suspicious, non-null) records
    clean_subset = df[~df["is_physically_suspicious"]]
    parameter_ranges: Dict[str, Dict[str, float]] = {}
    for col in numeric_cols:
        if col in clean_subset.columns and clean_subset[col].notna().any():
            s = clean_subset[col].dropna()
            parameter_ranges[col] = {
                "min": float(s.min()),
                "p01": float(s.quantile(0.01)),
                "median": float(s.median()),
                "mean": float(s.mean()),
                "p99": float(s.quantile(0.99)),
                "max": float(s.max()),
                "count": int(len(s)),
            }

    valid_records = int(len(clean_subset))
    return DatasetLoadResult(
        available=True,
        source_path=resolved_path,
        status_message=f"Loaded {len(df):,} records from {resolved_path.name} ({valid_records:,} physically valid).",
        raw_df=original_raw,
        clean_df=df,
        cleaning_log=cleaning_log,
        missing_summary=missing_summary,
        outlier_summary=outlier_summary,
        parameter_ranges=parameter_ranges,
        total_records=len(df),
        valid_records=valid_records,
    )


def derive_knob_bounds_from_dataset(dataset_result: DatasetLoadResult) -> Dict[str, Dict[str, Any]]:
    """
    Derive initial knob defaults from valid dataset records while preserving
    wide simulation bounds across both historical observations and sub-dew-point ranges.
    """
    sim_ranges = {
        "Tevp": (0.0, 35.0),
        "Thot": (35.0, 95.0),
        "Tcold": (5.0, 38.0),
        "Th_TEC": (35.0, 85.0),
    }
    bounds: Dict[str, Dict[str, Any]] = {}
    for key, meta in MACHINE_PARAMETERS.items():
        s_min, s_max = sim_ranges.get(key, (float(meta["min"]), float(meta["max"])))
        if dataset_result.available and key in dataset_result.parameter_ranges:
            stats = dataset_result.parameter_ranges[key]
            d_min = round(min(s_min, stats["min"]), 1)
            d_max = round(max(s_max, stats["max"]), 1)
            # Use sub-dew-point 10.0 °C as initial Tevp default so condensation
            # is active across typical Indian ambient conditions while keeping
            # dataset min/max/median preserved for domain validation.
            raw_default = 10.0 if key == "Tevp" else round(stats["median"], 1)
            bounds[key] = {
                "min": d_min,
                "max": d_max,
                "default": min(max(raw_default, d_min), d_max),
                "step": float(meta["step"]),
                "dataset_min": round(stats["min"], 1),
                "dataset_max": round(stats["max"], 1),
                "dataset_median": round(stats["median"], 1),
                "source": "dataset_observed_range",
            }
        else:
            bounds[key] = {
                "min": float(meta["min"]),
                "max": float(meta["max"]),
                "default": float(meta["default"]),
                "step": float(meta["step"]),
                "source": "default_engineering_bounds",
            }
    return bounds
