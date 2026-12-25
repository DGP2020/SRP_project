"""Retrain the SRP physics-residual XGBoost ML model on data/AWG_Dataset_clean.csv.

Only updates ML model artifacts:
  - models/artifacts/xgb_water_yield.json
  - models/artifacts/scaler_metadata.json

Does NOT modify the physics engine (physics/thermodynamics.py) or raw data/AWG_Dataset.csv.
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.model_interface import SRPModelAdapter  # noqa: E402

RAW_PATH = PROJECT_ROOT / "data" / "AWG_Dataset.csv"
CLEAN_PATH = PROJECT_ROOT / "data" / "AWG_Dataset_clean.csv"
ARTIFACTS_DIR = PROJECT_ROOT / "models" / "artifacts"
MODEL_OUT_PATH = ARTIFACTS_DIR / "xgb_water_yield.json"
META_OUT_PATH = ARTIFACTS_DIR / "scaler_metadata.json"

FEATURE_ORDER = [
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
]

MONTH_NUM = {
    "jan": 1.0,
    "feb": 2.0,
    "mar": 3.0,
    "apr": 4.0,
    "may": 5.0,
    "jun": 6.0,
    "jul": 7.0,
    "aug": 8.0,
    "sep": 9.0,
    "oct": 10.0,
    "nov": 11.0,
    "dec": 12.0,
}

MMHG_TO_KPA = 0.13332236842105263


def _parse_solar_hour(val: object) -> float:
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
    return float(s)


def _build_features_and_target(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    X = pd.DataFrame(
        {
            "Month": df["Month"].astype(str).str.strip().str.lower().str[:3].map(MONTH_NUM).astype(float),
            "Day": df["Day"].astype(str).str.extract(r"(\d+)")[0].astype(float),
            "Solar_Hours": df["Solar hours"].map(_parse_solar_hour).astype(float),
            "Solar_Radiation": df["Solar Radiation, I (W/m2)"].astype(float),
            "Tevp": df["Tevp"].astype(float),
            "Thot": df["Thot"].astype(float),
            "Tcold": df["Tcold"].astype(float),
            "Th_TEC": df["Th,TEC"].astype(float),
            "Ambient_Temp": df["Ambient Temperature, Ta (oC)"].astype(float),
            "Relative_Humidity": df["Humidity, RH (%)"].astype(float),
            "Wind_Speed": df["Wind speed (m/s)"].astype(float),
            "Absolute_Pressure": df["Absolute pressure (mm of Hg)"].astype(float) * MMHG_TO_KPA,
            "Dew_Point_Temp": df["Dew point Temperature (oC)"].astype(float),
        },
        columns=FEATURE_ORDER,
    )
    y = df["Water out put (litre)"].astype(float).to_numpy()
    if X.isna().any().any() or np.isnan(y).any():
        raise ValueError("NaN detected in training features or target!")
    return X, y


def train_and_save() -> None:
    if not CLEAN_PATH.exists():
        raise FileNotFoundError(f"Cleaned dataset not found: {CLEAN_PATH}. Run data/clean_dataset.py first.")

    raw_rows = int(len(pd.read_csv(RAW_PATH, dtype=str))) if RAW_PATH.exists() else 35856
    clean_df = pd.read_csv(CLEAN_PATH)
    retained_rows = int(len(clean_df))
    dropped_rows = raw_rows - retained_rows

    X, y = _build_features_and_target(clean_df)

    # Reuse the adapter's existing physics baseline (physics engine is NOT modified)
    y_phys, cap = SRPModelAdapter._physics_baseline_and_cap_vectorized(X)
    y_residual = y - y_phys

    # 60% train / 20% calibration / 20% test split (matches previous pipeline)
    idx_all = np.arange(len(X))
    idx_train, idx_temp = train_test_split(idx_all, test_size=0.4, random_state=42)
    idx_cal, idx_test = train_test_split(idx_temp, test_size=0.5, random_state=42)

    X_train = X.iloc[idx_train].to_numpy(dtype=np.float32)
    X_cal_df = X.iloc[idx_cal]
    X_cal = X_cal_df.to_numpy(dtype=np.float32)
    X_test_df = X.iloc[idx_test]
    X_test = X_test_df.to_numpy(dtype=np.float32)

    y_res_train = y_residual[idx_train]
    y_cal = y[idx_cal]
    y_test = y[idx_test]
    y_phys_cal, cap_cal = y_phys[idx_cal], cap[idx_cal]
    y_phys_test, cap_test = y_phys[idx_test], cap[idx_test]
    y_res_test = y_residual[idx_test]

    # Train XGBoost physics-residual regressor (matching existing architecture: 150 trees, depth 5)
    model = xgb.XGBRegressor(
        n_estimators=150,
        max_depth=5,
        learning_rate=0.08,
        subsample=0.85,
        colsample_bytree=0.85,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_res_train)

    # Save model artifact
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    model.save_model(str(MODEL_OUT_PATH))

    # Compute exact pipeline predictions matching SRPModelAdapter._predict_srp_df
    res_cal = np.asarray(model.get_booster().inplace_predict(np.ascontiguousarray(X_cal)), dtype=float).ravel()
    pred_cal = np.where(cap_cal <= 0.0, 0.0, np.minimum(cap_cal, np.maximum(0.0, y_phys_cal + res_cal)))

    res_test = np.asarray(model.get_booster().inplace_predict(np.ascontiguousarray(X_test)), dtype=float).ravel()
    pred_test = np.where(cap_test <= 0.0, 0.0, np.minimum(cap_test, np.maximum(0.0, y_phys_test + res_test)))

    # 90% finite-sample split conformal quantile on calibration set
    cal_abs_err = np.abs(y_cal - pred_cal)
    n_cal = len(cal_abs_err)
    q_level = min(1.0, math.ceil((n_cal + 1) * 0.90) / n_cal)
    conformal_q90 = float(np.quantile(cal_abs_err, q_level))

    # Pipeline test metrics (stored in scaler_metadata.json to match existing contract)
    mae = float(mean_absolute_error(y_test, pred_test))
    rmse = float(math.sqrt(mean_squared_error(y_test, pred_test)))
    r2 = float(r2_score(y_test, pred_test))

    # Un-gated residual & reconstructed diagnostics for transparent reporting
    res_mae = float(mean_absolute_error(y_res_test, res_test))
    res_rmse = float(math.sqrt(mean_squared_error(y_res_test, res_test)))
    res_r2 = float(r2_score(y_res_test, res_test))
    ungated_pred_test = np.maximum(0.0, y_phys_test + res_test)
    ungated_mae = float(mean_absolute_error(y_test, ungated_pred_test))
    ungated_rmse = float(math.sqrt(mean_squared_error(y_test, ungated_pred_test)))
    ungated_r2 = float(r2_score(y_test, ungated_pred_test))

    # Compute exact clean training feature bounds
    feature_bounds: Dict[str, Dict[str, float]] = {}
    for col in FEATURE_ORDER:
        col_f32 = X[col].astype(np.float32)
        feature_bounds[col] = {
            "min": float(col_f32.min()),
            "max": float(col_f32.max()),
        }

    metadata = {
        "model_mode": "physics_residual",
        "surrogate_fidelity_note": (
            "R^2 and error metrics on synthetic data measure surrogate fidelity to the synthetic generator, "
            "not real-world hardware accuracy."
        ),
        "feature_order": FEATURE_ORDER,
        "feature_bounds": feature_bounds,
        "conformal_q90": round(conformal_q90, 4),
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "n_train": int(len(idx_train)),
        "n_cal": int(len(idx_cal)),
        "n_test": int(len(idx_test)),
        "training_source": "data/AWG_Dataset_clean.csv",
        "raw_rows": raw_rows,
        "retained_rows": retained_rows,
        "dropped_rows": dropped_rows,
    }
    META_OUT_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"MODEL SAVED:    {MODEL_OUT_PATH} ({MODEL_OUT_PATH.stat().st_size:,} bytes)")
    print(f"METADATA SAVED: {META_OUT_PATH}")
    print(f"SPLITS: train={len(idx_train):,}, cal={len(idx_cal):,}, test={len(idx_test):,} (total={retained_rows:,})")
    print(f"PIPELINE (gated/capped) TEST: MAE={mae:.4f}, RMSE={rmse:.4f}, R2={r2:.4f}, conformal_q90={conformal_q90:.4f}")
    print(f"RAW RESIDUAL TEST:            MAE={res_mae:.4f}, RMSE={res_rmse:.4f}, R2={res_r2:.4f}")
    print(f"UN-GATED (y_phys+res) TEST:   MAE={ungated_mae:.4f}, RMSE={ungated_rmse:.4f}, R2={ungated_r2:.4f}")
    print("UPDATED FEATURE BOUNDS:")
    for k, v in feature_bounds.items():
        print(f"  {k}: [{v['min']:.4f}, {v['max']:.4f}]")


if __name__ == "__main__":
    train_and_save()
