"""Create a cleaned copy of data/AWG_Dataset.csv without modifying the original.

Outputs:
  - data/AWG_Dataset_clean.csv       (18,989 rows x 16 columns)
  - data/AWG_Dataset_audit_log.csv   (16,867 removed rows x 21 columns)
  - data/AWG_Dataset_audit_summary.md
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent
RAW_PATH = DATA_DIR / "AWG_Dataset.csv"
CLEAN_PATH = DATA_DIR / "AWG_Dataset_clean.csv"
AUDIT_LOG_PATH = DATA_DIR / "AWG_Dataset_audit_log.csv"
AUDIT_SUMMARY_PATH = DATA_DIR / "AWG_Dataset_audit_summary.md"

MONTH_ORDER = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov"]
MONTH_MAP = {
    "jan": "Jan",
    "feb": "Feb",
    "february": "Feb",
    "mar": "Mar",
    "march": "Mar",
    "apr": "Apr",
    "april": "Apr",
    "may": "May",
    "jun": "Jun",
    "june": "Jun",
    "jul": "Jul",
    "july": "Jul",
    "aug": "Aug",
    "august": "Aug",
    "sep": "Sep",
    "sept": "Sep",
    "september": "Sep",
    "oct": "Oct",
    "october": "Oct",
    "nov": "Nov",
    "november": "Nov",
    "dec": "Dec",
    "december": "Dec",
}

SOLAR_COL = "Solar Radiation, I (W/m2)"
TA_COL = "Ambient Temperature, Ta (oC)"
RH_COL = "Humidity, RH (%)"
WIND_COL = "Wind speed (m/s)"
PRESS_COL = "Absolute pressure (mm of Hg)"
DP_COL = "Dew point Temperature (oC)"
WATER_COL = "Water out put (litre)"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def _normalize_day(val: str) -> str:
    match = re.search(r"\d+", val)
    if not match:
        raise ValueError(f"Unable to parse day number from: {val!r}")
    return f"Day {int(match.group(0))}"


def clean_awg_dataset() -> None:
    if not RAW_PATH.exists():
        raise FileNotFoundError(f"Raw dataset not found: {RAW_PATH}")

    raw_sha_before = _sha256_file(RAW_PATH)
    raw = pd.read_csv(RAW_PATH, dtype=str, keep_default_na=False)
    clean_cols = [re.sub(r"\s+", " ", c).strip() for c in raw.columns]
    raw.columns = clean_cols

    df = raw.copy()
    df["orig_row_index"] = np.arange(len(df), dtype=int)

    month_raw = df["Month"].str.strip()
    day_raw = df["Day"].str.strip()
    df["Solar hours"] = df["Solar hours"].str.strip()

    # Day blocks start whenever the raw Day cell is non-empty
    df["orig_block_id"] = (day_raw != "").cumsum() - 1

    # Forward-fill and normalize Month & Day
    month_ff = month_raw.replace("", np.nan).ffill()
    df["Month"] = month_ff.str.lower().map(MONTH_MAP)
    if df["Month"].isna().any():
        bad = month_ff[df["Month"].isna()].unique().tolist()
        raise ValueError(f"Unmapped Month values: {bad}")
    df["source_month"] = df["Month"]

    day_ff = day_raw.replace("", np.nan).ffill()
    df["Day"] = day_ff.map(_normalize_day)

    # Convert 11 numeric columns
    numeric_cols = clean_cols[3:]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col].str.strip(), errors="raise")

    # Assign curve_id (0..42) by unique daily water-output curve in order of first appearance
    curve_map: dict[tuple[float, ...], int] = {}
    block_to_curve: dict[int, int] = {}
    for bid, grp in df.groupby("orig_block_id", sort=True):
        sig = tuple(grp[WATER_COL].tolist())
        if sig not in curve_map:
            curve_map[sig] = len(curve_map)
        block_to_curve[int(bid)] = curve_map[sig]
    df["curve_id"] = df["orig_block_id"].map(block_to_curve).astype(int)

    # Apply physical-bound & Thot=53 removal rules (order matches audit specification)
    rule_defs = [
        ("Solar Radiation > 1361 W/m2", df[SOLAR_COL] > 1361.0),
        ("Humidity > 100%", df[RH_COL] > 100.0),
        ("Ambient Temperature > 50 oC", df[TA_COL] > 50.0),
        ("Absolute pressure < 700 mmHg", df[PRESS_COL] < 700.0),
        ("Water output > 2 L", df[WATER_COL] > 2.0),
        ("Thot = 53 oC", df["Thot"] == 53.0),
    ]

    removal_reason = pd.Series("", index=df.index, dtype="object")
    rule_counts: list[tuple[str, int]] = []
    for reason, mask in rule_defs:
        unflagged = removal_reason == ""
        hit = mask & unflagged
        removal_reason.loc[hit] = reason
        rule_counts.append((reason, int(hit.sum())))

    kept_after_rules = df[removal_reason == ""].copy()

    # Exact duplicate removal on Solar hours + 11 numeric columns (keep first occurrence)
    dedup_cols = ["Solar hours"] + numeric_cols
    first_seen_map: dict[tuple, tuple[int, str, str]] = {}
    dup_indices: list[int] = []
    first_seen_orig_idx: dict[int, int] = {}
    first_seen_month: dict[int, str] = {}
    first_seen_day: dict[int, str] = {}

    for idx, row in kept_after_rules[dedup_cols + ["orig_row_index", "Month", "Day"]].iterrows():
        key = tuple(row[c] for c in dedup_cols)
        if key in first_seen_map:
            o_idx, o_m, o_d = first_seen_map[key]
            dup_indices.append(idx)
            first_seen_orig_idx[idx] = o_idx
            first_seen_month[idx] = o_m
            first_seen_day[idx] = o_d
        else:
            first_seen_map[key] = (int(row["orig_row_index"]), str(row["Month"]), str(row["Day"]))

    dup_reason = "Exact duplicate on Solar hours + 11 numeric columns"
    removal_reason.loc[dup_indices] = dup_reason
    rule_counts.append((dup_reason, len(dup_indices)))

    # Build clean dataset (16 columns)
    clean_column_order = clean_cols + ["curve_id", "source_month"]
    clean_df = df.loc[removal_reason == "", clean_column_order].reset_index(drop=True)

    # Build removed-row audit log (21 columns)
    removed_mask = removal_reason != ""
    audit_df = df.loc[removed_mask, clean_cols + ["orig_row_index", "orig_block_id", "curve_id"]].copy()
    audit_df["removal_reason"] = removal_reason.loc[removed_mask].values
    audit_df["first_seen_orig_row_index"] = [
        first_seen_orig_idx[i] if i in first_seen_orig_idx else np.nan for i in audit_df.index
    ]
    audit_df["first_seen_orig_row_index"] = audit_df["first_seen_orig_row_index"].astype("Int64")
    audit_df["first_seen_month"] = [first_seen_month.get(i, "") for i in audit_df.index]
    audit_df["first_seen_day"] = [first_seen_day.get(i, "") for i in audit_df.index]
    audit_df = audit_df.reset_index(drop=True)

    audit_col_order = clean_cols + [
        "removal_reason",
        "orig_row_index",
        "orig_block_id",
        "curve_id",
        "first_seen_orig_row_index",
        "first_seen_month",
        "first_seen_day",
    ]
    audit_df = audit_df[audit_col_order]

    # Validation checks
    assert len(clean_df.columns) == 16, f"Expected 16 clean columns, got {len(clean_df.columns)}"
    assert len(audit_df.columns) == 21, f"Expected 21 audit columns, got {len(audit_df.columns)}"
    assert len(clean_df) + len(audit_df) == len(df), "Row accounting mismatch!"
    assert not any("\n" in c or "\r" in c for c in clean_df.columns), "Multiline header found!"
    assert int(clean_df.isna().sum().sum()) == 0, "Null values found in clean dataset!"
    assert int((clean_df.astype(str) == "").sum().sum()) == 0, "Empty cells found in clean dataset!"
    assert int((clean_df["Month"] != clean_df["source_month"]).sum()) == 0, "source_month mismatch!"
    assert int(clean_df.duplicated(subset=dedup_cols).sum()) == 0, "Duplicates remain in clean dataset!"
    assert int((clean_df[SOLAR_COL] > 1361.0).sum()) == 0
    assert int((clean_df[RH_COL] > 100.0).sum()) == 0
    assert int((clean_df[TA_COL] > 50.0).sum()) == 0
    assert int((clean_df[PRESS_COL] < 700.0).sum()) == 0
    assert int((clean_df[WATER_COL] > 2.0).sum()) == 0
    assert int((clean_df["Thot"] == 53.0).sum()) == 0
    assert sorted(clean_df["curve_id"].unique().tolist()) == list(range(43)), "curve_id 0..42 not preserved!"

    # Write outputs (LF line endings for clean portability)
    clean_df.to_csv(CLEAN_PATH, index=False, lineterminator="\n")
    audit_df.to_csv(AUDIT_LOG_PATH, index=False, lineterminator="\n")

    # Summary checks & markdown report
    raw_sha_after = _sha256_file(RAW_PATH)
    assert raw_sha_before == raw_sha_after, "Original AWG_Dataset.csv was modified!"

    month_counts_clean = clean_df["Month"].value_counts().to_dict()
    month_counts_raw = df["Month"].value_counts().to_dict()
    month_counts_removed = audit_df["Month"].value_counts().to_dict()

    dp_gt_ta = int((clean_df[DP_COL] > clean_df[TA_COL]).sum())
    ta_lt_20 = int((clean_df[TA_COL] < 20.0).sum())
    dp_extreme = int(((clean_df[DP_COL] < 10.0) | (clean_df[DP_COL] > 35.0)).sum())

    summary_cols = ["Thot", "Th,TEC", SOLAR_COL, TA_COL, RH_COL, PRESS_COL, WATER_COL]
    range_lines = []
    for col in summary_cols:
        range_lines.append(
            f"| `{col}` | [{df[col].min():.3g}, {df[col].max():.3g}] | {df[col].mean():.3f} "
            f"| [{clean_df[col].min():.3g}, {clean_df[col].max():.3g}] | {clean_df[col].mean():.3f} |"
        )

    monthly_lines = []
    for m in MONTH_ORDER:
        monthly_lines.append(
            f"| {m} | {month_counts_raw.get(m, 0):,} | {month_counts_removed.get(m, 0):,} | {month_counts_clean.get(m, 0):,} |"
        )

    rule_lines = [f"| Removed: `{reason}` | {cnt:,} |" for reason, cnt in rule_counts]

    summary_md = "\n".join([
        "# AWG Dataset Cleaning Audit Summary",
        "",
        f"- **Original dataset:** `data/AWG_Dataset.csv` (unmodified, SHA-256: `{raw_sha_after}`)",
        f"- **Cleaned dataset:** `data/AWG_Dataset_clean.csv` ({len(clean_df):,} rows × {len(clean_df.columns)} columns, {CLEAN_PATH.stat().st_size:,} bytes)",
        f"- **Removed-row audit log:** `data/AWG_Dataset_audit_log.csv` ({len(audit_df):,} rows × {len(audit_df.columns)} columns)",
        "",
        "## Row Accounting",
        "",
        "| Step / Rule | Count |",
        "|---|---:|",
        f"| Original rows | **{len(df):,}** |",
        *rule_lines,
        f"| **Total removed** | **{len(audit_df):,}** |",
        f"| **Clean rows remaining** | **{len(clean_df):,}** |",
        "",
        "## Before / After Range Check",
        "",
        "| Column | Original Range | Original Mean | Clean Range | Clean Mean |",
        "|---|---|---:|---|---:|",
        *range_lines,
        "",
        "## Monthly Breakdown",
        "",
        "| Month | Original Rows | Removed Rows | Clean Rows |",
        "|---|---:|---:|---:|",
        *monthly_lines,
        "",
        "## Validation Checks",
        "",
        f"- Columns per row (clean): `{len(clean_df.columns)}` (single-line headers: `true`)",
        f"- Nulls / empty cells (clean): `0`",
        f"- Physical-bound violations (clean): `0`",
        f"- Exact duplicates (clean): `0`",
        f"- `source_month` mismatches (clean): `0`",
        f"- Unique `curve_id` profiles preserved: `{clean_df['curve_id'].nunique()}` (`0..42`)",
        f"- Accounting check: `{len(clean_df):,} + {len(audit_df):,} = {len(df):,}`",
        "",
        "## Secondary Flags Retained",
        "",
        f"- `Dew point > Ta`: `{dp_gt_ta}` rows",
        f"- `Ta < 20 oC`: `{ta_lt_20}` rows",
        f"- `Dew point < 10 or > 35 oC`: `{dp_extreme}` rows",
        "",
    ])
    AUDIT_SUMMARY_PATH.write_text(summary_md, encoding="utf-8")

    print(f"CLEANED DATASET WRITTEN: {CLEAN_PATH} ({len(clean_df)} rows x {len(clean_df.columns)} cols, {CLEAN_PATH.stat().st_size} bytes)")
    print(f"AUDIT LOG WRITTEN:       {AUDIT_LOG_PATH} ({len(audit_df)} rows x {len(audit_df.columns)} cols)")
    print(f"AUDIT SUMMARY WRITTEN:   {AUDIT_SUMMARY_PATH}")
    print(f"RAW SHA-256 UNCHANGED:   {raw_sha_after}")
    print("RULE COUNTS:", rule_counts)
    print("MONTHLY CLEAN:", {m: month_counts_clean.get(m, 0) for m in MONTH_ORDER})


if __name__ == "__main__":
    clean_awg_dataset()
