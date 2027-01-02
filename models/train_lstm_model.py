"""Train the physics-residual LSTM on data/AWG_Dataset_clean.csv.

Writes:
  - models/artifacts/lstm_awg_model.keras
  - models/artifacts/lstm_scaler.joblib
  - models/artifacts/lstm_metadata.json

Data notes:
  * Rows are 5-minute samples. Windows never cross a gap, day or curve boundary.
  * Splits are grouped by curve_id, so identical daily curves never span two splits.
  * Only condensing rows (psychrometric cap > 0) are fitted, because the pipeline
    forces every other prediction to 0.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.model_interface import LSTMModelAdapter, SRPModelAdapter  # noqa: E402

CLEAN_PATH = PROJECT_ROOT / "data" / "AWG_Dataset_clean.csv"
ARTIFACTS_DIR = PROJECT_ROOT / "models" / "artifacts"
SEED = 42
SEQUENCE_LENGTH = 12  # 12 x 5 min = 1 hour
EPOCHS = 40
TARGET = "Water out put (litre)"


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    df = pd.read_csv(CLEAN_PATH)
    mapper = SRPModelAdapter.__new__(SRPModelAdapter)  # feature mapping only, no artifacts
    mapper.metadata = {}
    frame = df.drop(columns=["Month", "Day"]).assign(
        Month=df["Month"].str.strip().str.lower().str[:3].map(SRPModelAdapter._MONTH_MAP),
        Day=df["Day"].str.extract(r"(\d+)")[0].astype(float),
        Solar_Hours=df["Solar hours"].map(SRPModelAdapter._parse_solar_hour),
    )
    X = mapper._to_srp_dataframe(frame)
    y = df[TARGET].to_numpy(dtype=float)
    if not np.isfinite(X.to_numpy(dtype=float)).all() or not np.isfinite(y).all():
        raise ValueError("NaN or inf in training features or target.")
    return df, X, y


def segment_ids(df: pd.DataFrame, X: pd.DataFrame) -> np.ndarray:
    """A new segment starts wherever rows are not consecutive 5-minute samples."""
    minutes = np.round(X["Solar_Hours"].to_numpy(dtype=float) * 60.0)
    key = (df["curve_id"].astype(str) + "|" + df["source_month"] + "|" + df["Day"]).to_numpy()
    continues = np.r_[False, (key[1:] == key[:-1]) & (np.diff(minutes) == 5)]
    return np.cumsum(~continues)


def window_indices(segments: np.ndarray, length: int = SEQUENCE_LENGTH) -> np.ndarray:
    """Causal windows ending at each row, left-padded with the segment's first row."""
    rows = np.arange(len(segments))
    starts = np.maximum.accumulate(np.where(np.r_[True, segments[1:] != segments[:-1]], rows, 0))
    return np.maximum(rows[:, None] - np.arange(length - 1, -1, -1), starts[:, None])


def grouped_split(groups: np.ndarray, condensing: np.ndarray) -> list[np.ndarray]:
    """~60/20/20 by rows, grouped by curve_id, with condensing curves in every split."""
    stats = pd.DataFrame({"g": groups, "c": condensing}).groupby("g")["c"].agg(["size", "sum"])
    order = np.random.default_rng(SEED).permutation(stats.index.to_numpy())
    wet = sorted((g for g in order if stats.at[g, "sum"] > 0), key=lambda g: -stats.at[g, "sum"])
    if len(wet) < 3:
        raise ValueError("Need at least 3 curves with condensing rows to split.")
    assigned: list[list[int]] = [[], [], []]
    for i, g in enumerate(wet):
        assigned[(0, 1, 2)[i] if i < 3 else 0].append(g)
    target = np.array([0.6, 0.2, 0.2]) * len(groups)
    have = np.array([stats.loc[a, "size"].sum() for a in assigned], dtype=float)
    for g in sorted((g for g in order if g not in wet), key=lambda g: -stats.at[g, "size"]):
        k = int(np.argmax((target - have) / target))
        assigned[k].append(g)
        have[k] += stats.at[g, "size"]
    return [np.flatnonzero(np.isin(groups, a)) for a in assigned]


def pipeline(residual: np.ndarray, y_phys: np.ndarray, cap: np.ndarray) -> np.ndarray:
    return np.where(cap <= 0.0, 0.0, np.minimum(cap, np.maximum(0.0, y_phys + residual)))


def scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(math.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


def train_and_save() -> None:
    import joblib
    import keras
    import tensorflow as tf

    keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()

    df, X, y = load_data()
    features = list(X.columns)
    y_phys, cap = SRPModelAdapter._physics_baseline_and_cap_vectorized(X)
    wet = cap > 0.0
    residual = (y - y_phys).astype(np.float32)
    train, cal, test = grouped_split(df["curve_id"].to_numpy(), wet)

    scaler = StandardScaler().fit(X.iloc[train])  # training rows only
    scaled = scaler.transform(X).astype(np.float32)
    windows = window_indices(segment_ids(df, X))

    def static(idx: np.ndarray) -> np.ndarray:
        return np.repeat(scaled[idx][:, None, :], SEQUENCE_LENGTH, axis=1)

    # Fit on real windows plus repeated-row windows (the form used for live requests).
    fit = train[wet[train]]
    x_fit = np.concatenate([scaled[windows[fit]], static(fit)])
    r_fit = np.concatenate([residual[fit], residual[fit]])

    model = keras.Sequential(
        [
            keras.layers.Input(shape=(SEQUENCE_LENGTH, len(features))),
            keras.layers.LSTM(32),
            keras.layers.Dropout(0.1),
            keras.layers.Dense(16, activation="relu"),
            keras.layers.Dense(1),
        ]
    )
    model.compile(optimizer=keras.optimizers.Adam(0.003), loss="mse")
    model.fit(x_fit, r_fit, epochs=EPOCHS, batch_size=64, shuffle=True, verbose=2)

    # Out-of-distribution rows get zero residual, exactly as in the adapter.
    bounds = {
        c: {"min": float(X[c].iloc[train].min()), "max": float(X[c].iloc[train].max())}
        for c in features
    }
    gate = SRPModelAdapter.__new__(SRPModelAdapter)
    gate.metadata = {"feature_order": features, "feature_bounds": bounds}
    ood = gate._is_ood_mask(X)

    def predict(x: np.ndarray, idx: np.ndarray) -> np.ndarray:
        res = np.asarray(model.predict(x, batch_size=1024, verbose=0), dtype=float).ravel()
        return pipeline(np.where(ood[idx], 0.0, res), y_phys[idx], cap[idx])

    pred_cal = predict(static(cal), cal)
    pred_live = predict(static(test), test)
    pred_seq = predict(scaled[windows[test]], test)

    # 90% split-conformal quantile on condensing calibration rows, live mode.
    errors = np.abs(y[cal] - pred_cal)[wet[cal]]
    q_level = min(1.0, math.ceil((len(errors) + 1) * 0.90) / len(errors))
    q90 = float(np.quantile(errors, q_level, method="higher"))

    wet_test = wet[test]
    evaluation = {
        "lstm_live_all_test_rows": scores(y[test], pred_live),
        "lstm_live_condensing": scores(y[test][wet_test], pred_live[wet_test]),
        "lstm_history_condensing": scores(y[test][wet_test], pred_seq[wet_test]),
        "physics_only_condensing": scores(
            y[test][wet_test], pipeline(0.0, y_phys[test], cap[test])[wet_test]
        ),
    }
    try:  # same split, same pipeline
        import xgboost as xgb

        booster = xgb.XGBRegressor(
            n_estimators=150, max_depth=5, learning_rate=0.08,
            subsample=0.85, colsample_bytree=0.85, random_state=SEED,
        )
        booster.fit(X.iloc[fit].to_numpy(np.float32), residual[fit])
        res = booster.predict(X.iloc[test].to_numpy(np.float32))
        pred_xgb = pipeline(np.where(ood[test], 0.0, res), y_phys[test], cap[test])
        evaluation["xgboost_condensing"] = scores(y[test][wet_test], pred_xgb[wet_test])
    except ImportError:
        print("xgboost not installed: baseline comparison skipped.")

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    model.save(ARTIFACTS_DIR / LSTMModelAdapter.MODEL_FILE)
    joblib.dump(scaler, ARTIFACTS_DIR / LSTMModelAdapter.SCALER_FILE)
    xgb_meta = ARTIFACTS_DIR / SRPModelAdapter.METADATA_FILE
    previous = json.loads(xgb_meta.read_text(encoding="utf-8")) if xgb_meta.exists() else {}
    metadata = {
        "model_name": "LSTM Physics-Residual AWG Regressor",
        "model_mode": "physics_residual",
        "version": "1.0",
        "model_format": "keras",
        "feature_order": features,
        "sequence_length": SEQUENCE_LENGTH,
        "seq_len": SEQUENCE_LENGTH,  # key read by the Trustworthiness page
        "live_sequence_strategy": "repeat_current_row",
        "feature_bounds": bounds,
        "output_semantics": "rate_l_per_h",
        "measurement_interval_hours": 1.0,
        "conformal_q90": round(q90, 4),
        "conformal_basis": "condensing calibration rows, repeated-row inference",
        **evaluation["lstm_live_all_test_rows"],
        "evaluation": evaluation,
        "n_train": int(len(train)),
        "n_cal": int(len(cal)),
        "n_test": int(len(test)),
        "n_train_condensing": int(wet[train].sum()),
        "n_cal_condensing": int(wet[cal].sum()),
        "n_test_condensing": int(wet_test.sum()),
        "retained_rows": int(len(df)),
        "dropped_rows": previous.get("dropped_rows", 0),
        "training_source": "data/AWG_Dataset_clean.csv",
        "surrogate_fidelity_note": (
            "The dataset may be synthetic. Metrics describe fidelity to that data, not hardware accuracy. "
            "Most rows are non-condensing under the physics gate, and live inference has no temporal memory."
        ),
    }
    (ARTIFACTS_DIR / LSTMModelAdapter.METADATA_FILE).write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(json.dumps(evaluation, indent=2))
    print(f"split train/cal/test = {len(train)}/{len(cal)}/{len(test)}, q90={q90:.4f}")
    print(f"Artifacts written to {ARTIFACTS_DIR}")


if __name__ == "__main__":
    train_and_save()
