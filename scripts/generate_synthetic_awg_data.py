"""Deterministic physics-grounded synthetic AWG dataset generator.

Generates simulated baseline datasets for Software-in-the-Loop (SIL) training and
replay testing until real historical AWG logs are placed in data/raw/awg_historical.csv.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.physics import (
    apply_condensation_gate,
    calc_dew_point,
    calc_psychrometric_max_yield_l,
)
from src.schemas import CANONICAL_FEATURES

# Representative Kerala coastal monthly climate profiles: (mean_temp_c, mean_rh_pct, solar_rad_w_m2, wind_m_s)
_KERALA_MONTHLY_CLIMATE: dict[int, tuple[float, float, float, float]] = {
    1: (27.5, 68.0, 560.0, 1.8),
    2: (28.5, 66.0, 610.0, 1.9),
    3: (30.5, 69.0, 640.0, 2.1),
    4: (31.5, 74.0, 600.0, 2.2),
    5: (30.8, 79.0, 520.0, 2.5),
    6: (27.4, 88.0, 340.0, 3.4),
    7: (26.8, 90.0, 310.0, 3.6),
    8: (27.1, 88.0, 360.0, 3.3),
    9: (27.8, 84.0, 440.0, 2.8),
    10: (28.0, 83.0, 450.0, 2.3),
    11: (27.8, 79.0, 490.0, 2.0),
    12: (27.3, 72.0, 530.0, 1.9),
}


def _simulate_row(
    rng: np.random.Generator,
    month: int,
    day: int,
    solar_hours: float,
    force_above_dewpoint: bool,
) -> dict[str, float | int]:
    """Generate a single physics-grounded telemetry + yield observation."""
    base_temp, base_rh, base_rad, base_wind = _KERALA_MONTHLY_CLIMATE[month]

    diurnal_offset = 2.8 * np.sin(np.pi * np.clip((solar_hours - 6.0) / 12.0, 0.0, 1.0))
    ambient_temp = float(np.clip(base_temp - 1.2 + diurnal_offset + rng.normal(0.0, 1.3), 21.0, 39.0))
    rh_shift = -0.7 * diurnal_offset
    relative_humidity = float(np.clip(base_rh + rh_shift + rng.normal(0.0, 4.5), 42.0, 98.0))

    solar_factor = max(0.0, np.sin(np.pi * np.clip((solar_hours - 6.0) / 12.0, 0.0, 1.0)))
    solar_radiation = float(np.clip(base_rad * solar_factor + rng.normal(0.0, 45.0), 0.0, 1050.0))
    wind_speed = float(np.clip(base_wind + rng.normal(0.0, 0.65), 0.2, 7.5))
    abs_pressure = float(np.clip(101.1 + rng.normal(0.0, 0.35), 99.5, 102.5))

    dew_point = calc_dew_point(ambient_temp, relative_humidity)

    if force_above_dewpoint:
        tevp = float(np.clip(dew_point + rng.uniform(0.0, 4.5), 5.0, 35.0))
        tcold = float(tevp - rng.uniform(0.5, 2.0))
    else:
        margin = float(rng.uniform(2.5, 12.5))
        tevp = float(np.clip(dew_point - margin, 3.5, dew_point - 0.5))
        tcold = float(tevp - rng.uniform(1.5, 3.5))

    thermal_lift = max(12.0, ambient_temp - tcold + float(rng.uniform(14.0, 26.0)))
    thot = float(np.clip(ambient_temp + thermal_lift - 1.4 * wind_speed + rng.normal(0.0, 1.8), 42.0, 88.0))
    th_tec = float(np.clip(ambient_temp + 0.56 * (thot - ambient_temp) + rng.normal(0.0, 1.2), 34.0, 74.0))

    psychro_max = calc_psychrometric_max_yield_l(
        ambient_temp_c=ambient_temp,
        rh_pct=relative_humidity,
        tevp_c=tevp,
        pressure_kpa=abs_pressure,
        airflow_kg_s=0.05,
        dt_hours=1.0,
    )

    coil_efficiency = float(
        np.clip(
            0.22
            + 0.014 * max(0.0, dew_point - tevp)
            + 0.015 * wind_speed
            + 0.00012 * solar_radiation
            - 0.0025 * max(0.0, th_tec - 52.0),
            0.12,
            0.55,
        )
    )
    raw_yield = psychro_max * coil_efficiency + float(rng.normal(0.0, 0.010))
    actual_yield, _ = apply_condensation_gate(raw_yield, tevp, dew_point)

    return {
        "Month": int(month),
        "Day": int(day),
        "Solar_Hours": round(solar_hours, 3),
        "Solar_Radiation": round(solar_radiation, 3),
        "Tevp": round(tevp, 3),
        "Thot": round(thot, 3),
        "Tcold": round(tcold, 3),
        "Th_TEC": round(th_tec, 3),
        "Ambient_Temp": round(ambient_temp, 3),
        "Relative_Humidity": round(relative_humidity, 3),
        "Wind_Speed": round(wind_speed, 3),
        "Absolute_Pressure": round(abs_pressure, 4),
        "Dew_Point_Temp": round(dew_point, 3),
        "Actual_Yield_L": round(max(0.0, actual_yield), 5),
    }


def generate_synthetic_awg_dataframe(
    n_rows: int = 1500,
    seed: int = 42,
    above_dewpoint_fraction: float = 0.12,
) -> pd.DataFrame:
    """Generate a deterministic synthetic AWG dataset with 13 canonical features + Actual_Yield_L."""
    if n_rows <= 0:
        raise ValueError(f"n_rows must be positive, got {n_rows}")
    if not (0.0 <= above_dewpoint_fraction <= 1.0):
        raise ValueError(
            f"above_dewpoint_fraction must be within [0, 1], got {above_dewpoint_fraction}"
        )

    rng = np.random.default_rng(seed)
    n_dry = int(round(n_rows * above_dewpoint_fraction))
    dry_flags = np.zeros(n_rows, dtype=bool)
    dry_flags[:n_dry] = True
    rng.shuffle(dry_flags)

    rows: list[dict[str, float | int]] = []
    for idx in range(n_rows):
        month = int((idx % 12) + 1)
        day = int(rng.integers(1, 29))
        solar_hours = float(rng.uniform(6.0, 18.0))
        rows.append(
            _simulate_row(
                rng=rng,
                month=month,
                day=day,
                solar_hours=solar_hours,
                force_above_dewpoint=bool(dry_flags[idx]),
            )
        )

    columns = [*CANONICAL_FEATURES, "Actual_Yield_L"]
    return pd.DataFrame(rows, columns=columns)


def generate_synthetic_stream_dataframe(
    n_rows: int = 200,
    seed: int = 142,
) -> pd.DataFrame:
    """Generate sequential hourly replay telemetry rows with UTC timestamps."""
    if n_rows <= 0:
        raise ValueError(f"n_rows must be positive, got {n_rows}")

    rng = np.random.default_rng(seed)
    start_ts = datetime(2026, 6, 1, 0, 0, 0, tzinfo=timezone.utc)
    rows: list[dict[str, float | int | datetime]] = []

    for step in range(n_rows):
        ts = start_ts + timedelta(hours=step)
        solar_hours = float(ts.hour + ts.minute / 60.0)
        force_dry = (step % 9) == 8
        row = _simulate_row(
            rng=rng,
            month=ts.month,
            day=ts.day,
            solar_hours=solar_hours,
            force_above_dewpoint=force_dry,
        )
        rows.append({"timestamp": ts, **row})

    columns = ["timestamp", *CANONICAL_FEATURES, "Actual_Yield_L"]
    return pd.DataFrame(rows, columns=columns)


def generate_and_save_datasets(
    raw_csv_path: Path | str = Path("data/raw/awg_historical.csv"),
    parquet_path: Path | str = Path("data/processed/test_stream.parquet"),
    n_historical: int = 1500,
    n_stream: int = 200,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate and persist synthetic historical CSV and sequential Parquet replay stream."""
    csv_dest = Path(raw_csv_path)
    parquet_dest = Path(parquet_path)
    csv_dest.parent.mkdir(parents=True, exist_ok=True)
    parquet_dest.parent.mkdir(parents=True, exist_ok=True)

    hist_df = generate_synthetic_awg_dataframe(n_rows=n_historical, seed=seed)
    stream_df = generate_synthetic_stream_dataframe(n_rows=n_stream, seed=seed + 100)

    hist_df.to_csv(csv_dest, index=False)
    stream_df.to_parquet(parquet_dest, index=False)
    return hist_df, stream_df


def main() -> None:
    """CLI entrypoint for generating baseline synthetic AWG datasets."""
    parser = argparse.ArgumentParser(description="Generate synthetic SIL AWG baseline datasets.")
    parser.add_argument("--csv-out", type=Path, default=Path("data/raw/awg_historical.csv"))
    parser.add_argument(
        "--parquet-out",
        type=Path,
        default=Path("data/processed/test_stream.parquet"),
    )
    parser.add_argument("--n-historical", type=int, default=1500)
    parser.add_argument("--n-stream", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    hist_df, stream_df = generate_and_save_datasets(
        raw_csv_path=args.csv_out,
        parquet_path=args.parquet_out,
        n_historical=args.n_historical,
        n_stream=args.n_stream,
        seed=args.seed,
    )
    print(f"Saved {len(hist_df)} historical rows -> {args.csv_out}")
    print(f"Saved {len(stream_df)} replay rows -> {args.parquet_out}")


if __name__ == "__main__":
    main()
