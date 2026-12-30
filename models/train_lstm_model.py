"""Train the SRP physics-residual PyTorch LSTM model on data/AWG_Dataset_clean.csv.

Only updates ML model artifacts:
  - models/artifacts/lstm_water_yield.pt
  - models/artifacts/scaler_metadata.json

Does NOT modify the physics engine (physics/thermodynamics.py) or raw data/AWG_Dataset.csv.
"""

from __future__ import annotations

import json
import math
import random
import re
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.lstm_model import AWGPhysicsResidualLSTM, standardize_sequences  # noqa: E402

RAW_PATH = PROJECT_ROOT / "data" / "AWG_Dataset.csv"
CLEAN_PATH = PROJECT_ROOT / "data" / "AWG_Dataset_clean.csv"
ARTIFACTS_DIR = PROJECT_ROOT / "models" / "artifacts"
MODEL_OUT_PATH = ARTIFACTS_DIR / "lstm_water_yield.pt"
META_OUT_PATH = ARTIFACTS_DIR / "scaler_metadata.json"

SEQ_LEN = 6
HIDDEN_SIZE = 64
NUM_LAYERS = 2
DROPOUT = 0.15
EPOCHS = 35
BATCH_SIZE = 256
LR = 2e-3
WEIGHT_DECAY = 1e-4
SEED = 42

FEATURE_ORDER: List[str] = [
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

MONTH_NUM: Dict[str, float] = {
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
_DEFAULT_AIRFLOW_CFM = 115.0


def _set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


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
    x_df = pd.DataFrame(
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
    if x_df.isna().any().any() or np.isnan(y).any():
        raise ValueError("NaN detected in training features or target!")
    return x_df, y


def _physics_baseline_and_cap_vectorized(srp_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """First-principles physics baseline and psychrometric ceiling matching SRPLSTMModelAdapter."""
    t_amb = srp_df["Ambient_Temp"].to_numpy(dtype=float)
    rh = np.clip(srp_df["Relative_Humidity"].to_numpy(dtype=float), 0.0, 100.0)
    t_evp = srp_df["Tevp"].to_numpy(dtype=float)
    t_dp = srp_df["Dew_Point_Temp"].to_numpy(dtype=float)
    p_kpa = np.maximum(1.0, srp_df["Absolute_Pressure"].to_numpy(dtype=float))
    wind = np.maximum(0.0, srp_df["Wind_Speed"].to_numpy(dtype=float))
    t_htec = srp_df["Th_TEC"].to_numpy(dtype=float)

    sat_amb = 0.61121 * np.exp((18.678 - t_amb / 234.5) * (t_amb / (257.14 + t_amb)))
    ea_amb = (rh / 100.0) * sat_amb
    rho_dry = ((p_kpa - ea_amb) * 1000.0) / (287.058 * (t_amb + 273.15))
    airflow_kg_s = _DEFAULT_AIRFLOW_CFM * 0.00047194745 * np.maximum(0.1, rho_dry)

    w_in = np.where((rh <= 0.0) | (p_kpa <= ea_amb), 0.0, 0.62198 * ea_amb / np.maximum(p_kpa - ea_amb, 1e-9))

    sat_evp = 0.61121 * np.exp((18.678 - t_evp / 234.5) * (t_evp / (257.14 + t_evp)))
    w_out = np.where(p_kpa <= sat_evp, 0.0, 0.62198 * sat_evp / np.maximum(p_kpa - sat_evp, 1e-9))

    psychro_max = np.maximum(0.0, airflow_kg_s * 3600.0 * np.maximum(0.0, w_in - w_out))
    subcooling = np.maximum(0.0, t_dp - t_evp)
    thermal_penalty = np.maximum(0.0, t_htec - 52.0)
    coil_eff = np.clip(0.23 + 0.014 * subcooling + 0.014 * wind - 0.0025 * thermal_penalty, 0.14, 0.55)
    y_phys = np.minimum(psychro_max, np.maximum(0.0, psychro_max * coil_eff))

    cond_mask = (t_evp < t_dp) & (rh > 0.0)
    return np.where(cond_mask, y_phys, 0.0), np.where(cond_mask, psychro_max, 0.0)


def _build_causal_sequences(
    clean_df: pd.DataFrame,
    x_df: pd.DataFrame,
    y: np.ndarray,
    y_phys: np.ndarray,
    cap: np.ndarray,
    seq_len: int = SEQ_LEN,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Construct causal (N, seq_len, 13) sequences grouped by (curve_id, Month, Day)
    with zero cross-day leakage. Returns (X_seq, y, y_phys, cap, y_residual, group_ids).
    """
    work = x_df.copy()
    work["_curve_id"] = clean_df["curve_id"].astype(str) if "curve_id" in clean_df.columns else "0"
    work["_orig_order"] = np.arange(len(clean_df))
    work["_y"] = y
    work["_y_phys"] = y_phys
    work["_cap"] = cap

    n_rows = len(work)
    n_feats = len(FEATURE_ORDER)
    x_seq = np.zeros((n_rows, seq_len, n_feats), dtype=np.float32)
    y_out = np.zeros(n_rows, dtype=np.float64)
    y_phys_out = np.zeros(n_rows, dtype=np.float64)
    cap_out = np.zeros(n_rows, dtype=np.float64)
    group_ids = np.zeros(n_rows, dtype=np.int64)

    cursor = 0
    for gid, (_, grp) in enumerate(work.groupby(["_curve_id", "Month", "Day"], sort=False)):
        grp_sorted = grp.sort_values(["Solar_Hours", "_orig_order"], kind="mergesort")
        feats = grp_sorted[FEATURE_ORDER].to_numpy(dtype=np.float32)
        g_len = len(feats)

        for i in range(g_len):
            start = max(0, i - seq_len + 1)
            window = feats[start:i + 1]
            if len(window) < seq_len:
                pad = np.repeat(feats[0:1], seq_len - len(window), axis=0)
                window = np.vstack([pad, window])
            x_seq[cursor] = window
            y_out[cursor] = float(grp_sorted["_y"].iloc[i])
            y_phys_out[cursor] = float(grp_sorted["_y_phys"].iloc[i])
            cap_out[cursor] = float(grp_sorted["_cap"].iloc[i])
            group_ids[cursor] = gid
            cursor += 1

    y_res = y_out - y_phys_out
    return x_seq, y_out, y_phys_out, cap_out, y_res, group_ids


def train_and_save() -> None:
    if not CLEAN_PATH.exists():
        raise FileNotFoundError(f"Cleaned dataset not found: {CLEAN_PATH}. Run data/clean_dataset.py first.")

    _set_seed(SEED)
    device = torch.device("cpu")

    raw_rows = int(len(pd.read_csv(RAW_PATH, dtype=str))) if RAW_PATH.exists() else 35856
    clean_df = pd.read_csv(CLEAN_PATH)
    retained_rows = int(len(clean_df))
    dropped_rows = raw_rows - retained_rows

    x_df, y_raw = _build_features_and_target(clean_df)
    y_phys_raw, cap_raw = _physics_baseline_and_cap_vectorized(x_df)

    x_seq, y, y_phys, cap, y_residual, group_ids = _build_causal_sequences(
        clean_df, x_df, y_raw, y_phys_raw, cap_raw, seq_len=SEQ_LEN
    )

    # Group-aware 60% train / 20% calibration / 20% test split (prevents window overlap leakage)
    rng = np.random.default_rng(SEED)
    unique_groups = np.unique(group_ids)
    shuffled_groups = rng.permutation(unique_groups)

    n_groups = len(shuffled_groups)
    n_train_g = max(1, int(round(0.60 * n_groups)))
    n_cal_g = max(1, int(round(0.20 * n_groups)))
    train_groups = set(shuffled_groups[:n_train_g].tolist())
    cal_groups = set(shuffled_groups[n_train_g:n_train_g + n_cal_g].tolist())
    test_groups = set(shuffled_groups[n_train_g + n_cal_g:].tolist())
    if not test_groups:
        test_groups = {int(shuffled_groups[-1])}
        cal_groups.discard(int(shuffled_groups[-1]))

    idx_train = np.where(np.isin(group_ids, list(train_groups)))[0]
    idx_cal = np.where(np.isin(group_ids, list(cal_groups)))[0]
    idx_test = np.where(np.isin(group_ids, list(test_groups)))[0]

    # Fit standardization strictly on training split
    train_last_step = x_seq[idx_train, -1, :]
    scaler_mean = np.mean(train_last_step, axis=0).astype(np.float32)
    scaler_std = np.maximum(np.std(train_last_step, axis=0), 1e-6).astype(np.float32)
    baseline_event = np.median(train_last_step, axis=0).astype(np.float64)

    x_train_s = standardize_sequences(x_seq[idx_train], scaler_mean, scaler_std)
    x_cal_s = standardize_sequences(x_seq[idx_cal], scaler_mean, scaler_std)
    x_test_s = standardize_sequences(x_seq[idx_test], scaler_mean, scaler_std)

    y_res_train = y_residual[idx_train].astype(np.float32)
    y_res_cal = y_residual[idx_cal].astype(np.float32)
    y_res_test = y_residual[idx_test]
    y_cal = y[idx_cal]
    y_test = y[idx_test]
    y_phys_cal, cap_cal = y_phys[idx_cal], cap[idx_cal]
    y_phys_test, cap_test = y_phys[idx_test], cap[idx_test]

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train_s), torch.from_numpy(y_res_train)),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    model = AWGPhysicsResidualLSTM(
        input_size=len(FEATURE_ORDER),
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.SmoothL1Loss(beta=0.1)

    best_cal_mse = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    x_cal_t = torch.from_numpy(x_cal_s).to(device)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred_res = model(bx)
            loss = criterion(pred_res, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            cal_res = model(x_cal_t).cpu().numpy()
            cal_mse = float(np.mean((cal_res - y_res_cal) ** 2))
        if cal_mse < best_cal_mse:
            best_cal_mse = cal_mse
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, MODEL_OUT_PATH)

    with torch.no_grad():
        res_cal = model(torch.from_numpy(x_cal_s).to(device)).cpu().numpy().astype(float).ravel()
        res_test = model(torch.from_numpy(x_test_s).to(device)).cpu().numpy().astype(float).ravel()

    pred_cal = np.where(cap_cal <= 0.0, 0.0, np.minimum(cap_cal, np.maximum(0.0, y_phys_cal + res_cal)))
    pred_test = np.where(cap_test <= 0.0, 0.0, np.minimum(cap_test, np.maximum(0.0, y_phys_test + res_test)))

    # 90% finite-sample split conformal quantile on calibration set
    cal_abs_err = np.abs(y_cal - pred_cal)
    n_cal = len(cal_abs_err)
    q_level = min(1.0, math.ceil((n_cal + 1) * 0.90) / n_cal)
    conformal_q90 = float(np.quantile(cal_abs_err, q_level))

    mae = float(mean_absolute_error(y_test, pred_test))
    rmse = float(math.sqrt(mean_squared_error(y_test, pred_test)))
    r2 = float(r2_score(y_test, pred_test))

    res_mae = float(mean_absolute_error(y_res_test, res_test))
    res_rmse = float(math.sqrt(mean_squared_error(y_res_test, res_test)))
    res_r2 = float(r2_score(y_res_test, res_test))

    feature_bounds: Dict[str, Dict[str, float]] = {}
    for col in FEATURE_ORDER:
        col_f32 = x_df[col].astype(np.float32)
        feature_bounds[col] = {
            "min": float(col_f32.min()),
            "max": float(col_f32.max()),
        }

    metadata = {
        "model_type": "lstm",
        "model_mode": "physics_residual",
        "seq_len": SEQ_LEN,
        "hidden_size": HIDDEN_SIZE,
        "num_layers": NUM_LAYERS,
        "dropout": DROPOUT,
        "surrogate_fidelity_note": (
            "R^2 and error metrics on synthetic data measure surrogate fidelity to the synthetic generator, "
            "not real-world hardware accuracy."
        ),
        "feature_order": FEATURE_ORDER,
        "feature_bounds": feature_bounds,
        "scaler_mean": [float(v) for v in scaler_mean],
        "scaler_std": [float(v) for v in scaler_std],
        "baseline_event": [float(v) for v in baseline_event],
        "conformal_q90": round(conformal_q90, 4),
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "raw_residual_mae": res_mae,
        "raw_residual_rmse": res_rmse,
        "raw_residual_r2": res_r2,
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
    print(f"SPLITS (group-aware): train={len(idx_train):,}, cal={len(idx_cal):,}, test={len(idx_test):,} (total={retained_rows:,})")
    print(f"PIPELINE (gated/capped) TEST: MAE={mae:.4f}, RMSE={rmse:.4f}, R2={r2:.4f}, conformal_q90={conformal_q90:.4f}")
    print(f"RAW RESIDUAL TEST:            MAE={res_mae:.4f}, RMSE={res_rmse:.4f}, R2={res_r2:.4f}")


if __name__ == "__main__":
    train_and_save()
