"""Strictly off-hot-path multi-baseline, leakage-audit, conformal & SHAP benchmarking."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.ml_engine import (
    apply_hybrid_gate_batch,
    compute_conformal_q90,
    normalize_dataframe_columns,
)
from src.schemas import CANONICAL_FEATURES

_TEVP_IDX = CANONICAL_FEATURES.index("Tevp")
_DEW_POINT_IDX = CANONICAL_FEATURES.index("Dew_Point_Temp")


def _build_model_factories(random_state: int) -> dict[str, Callable[[], Any]]:
    """Return fresh baseline regressor factories for cross-validation evaluation."""
    return {
        "Ridge": lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "RandomForestRegressor": lambda: RandomForestRegressor(
            n_estimators=100,
            max_depth=8,
            random_state=random_state,
            n_jobs=1,
        ),
        "HistGradientBoostingRegressor": lambda: HistGradientBoostingRegressor(
            max_iter=150,
            max_depth=5,
            learning_rate=0.06,
            random_state=random_state,
        ),
        "XGBRegressor": lambda: xgb.XGBRegressor(
            n_estimators=150,
            max_depth=5,
            learning_rate=0.06,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=random_state,
            n_jobs=1,
            objective="reg:squarederror",
        ),
    }


def _evaluate_cv_splitter(
    X: np.ndarray,
    y: np.ndarray,
    splitter: KFold | GroupKFold,
    groups: np.ndarray | None,
    random_state: int,
) -> dict[str, dict[str, float]]:
    """Evaluate all 4 baseline regressors using out-of-fold predictions."""
    factories = _build_model_factories(random_state)
    results: dict[str, dict[str, float]] = {}

    splits = list(splitter.split(X, y, groups=groups))
    for name, factory in factories.items():
        oof_true: list[np.ndarray] = []
        oof_pred: list[np.ndarray] = []

        for train_idx, val_idx in splits:
            estimator = factory()
            estimator.fit(X[train_idx], y[train_idx])
            preds = estimator.predict(X[val_idx])
            oof_true.append(y[val_idx])
            oof_pred.append(np.asarray(preds, dtype=np.float64).reshape(-1))

        y_true_all = np.concatenate(oof_true)
        y_pred_all = np.concatenate(oof_pred)
        results[name] = {
            "mae": float(mean_absolute_error(y_true_all, y_pred_all)),
            "rmse": float(math.sqrt(mean_squared_error(y_true_all, y_pred_all))),
            "r2": float(r2_score(y_true_all, y_pred_all)),
        }
    return results


def run_offline_benchmarks(
    csv_path: Path | str,
    out_path: Path | str,
    target_col: str = "Actual_Yield_L",
    random_state: int = 42,
) -> dict[str, Any]:
    """Run off-hot-path baseline CV, GroupKFold leakage audit, Hybrid vs Raw, conformal & SHAP."""
    csv_file = Path(csv_path)
    report_file = Path(out_path)
    report_file.parent.mkdir(parents=True, exist_ok=True)

    df = normalize_dataframe_columns(pd.read_csv(csv_file), target_col=target_col)
    X = df[list(CANONICAL_FEATURES)].to_numpy(dtype=np.float32)
    y = df[target_col].to_numpy(dtype=np.float64)
    months = df["Month"].to_numpy()
    n_months = int(np.unique(months).size)
    if n_months < 2:
        raise ValueError(f"GroupKFold by Month requires >= 2 unique months, got {n_months}")

    kfold = KFold(n_splits=5, shuffle=True, random_state=random_state)
    kfold_results = _evaluate_cv_splitter(X, y, kfold, groups=None, random_state=random_state)

    group_splits = min(5, n_months)
    gkfold = GroupKFold(n_splits=group_splits)
    gkfold_results = _evaluate_cv_splitter(
        X, y, gkfold, groups=months, random_state=random_state
    )

    # Train/cal/test split for Hybrid vs Raw comparison, conformal coverage, and global SHAP
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.20, random_state=random_state
    )
    X_train, X_cal, y_train, y_cal = train_test_split(
        X_train_full, y_train_full, test_size=0.25, random_state=random_state
    )

    xgb_model = xgb.XGBRegressor(
        n_estimators=150,
        max_depth=5,
        learning_rate=0.06,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=random_state,
        n_jobs=1,
        objective="reg:squarederror",
    )
    xgb_model.fit(X_train, y_train)
    booster = xgb_model.get_booster()
    booster.set_param({"nthread": 1})

    cal_raw = np.asarray(booster.inplace_predict(X_cal), dtype=np.float64).reshape(-1)
    cal_hybrid, _ = apply_hybrid_gate_batch(cal_raw, X_cal)
    conformal_q90 = compute_conformal_q90(np.abs(y_cal - cal_hybrid))

    test_raw = np.asarray(booster.inplace_predict(X_test), dtype=np.float64).reshape(-1)
    test_hybrid, test_active = apply_hybrid_gate_batch(test_raw, X_test)

    raw_rmse = float(math.sqrt(mean_squared_error(y_test, test_raw)))
    hybrid_rmse = float(math.sqrt(mean_squared_error(y_test, test_hybrid)))
    raw_mae = float(mean_absolute_error(y_test, test_raw))
    hybrid_mae = float(mean_absolute_error(y_test, test_hybrid))

    above_dp_mask = X_test[:, _TEVP_IDX] >= X_test[:, _DEW_POINT_IDX]
    raw_violations = int(np.sum(above_dp_mask & (np.abs(test_raw) > 1e-6)))
    hybrid_violations = int(np.sum(above_dp_mask & (np.abs(test_hybrid) > 1e-6)))

    ci_lower = np.maximum(0.0, test_hybrid - conformal_q90)
    ci_upper = np.where(test_active, test_hybrid + conformal_q90, 0.0)
    covered = (y_test >= ci_lower - 1e-12) & (y_test <= ci_upper + 1e-12)
    empirical_coverage = float(np.mean(covered))

    explainer = shap.TreeExplainer(booster)
    shap_sample = X_test[: min(300, X_test.shape[0])]
    shap_values = np.asarray(explainer.shap_values(shap_sample), dtype=np.float64)
    mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
    ranking_indices = np.argsort(mean_abs_shap)[::-1]
    global_shap_ranking = [
        {
            "feature": CANONICAL_FEATURES[int(idx)],
            "mean_abs_shap": float(mean_abs_shap[int(idx)]),
        }
        for idx in ranking_indices
    ]

    report: dict[str, Any] = {
        "dataset_rows": int(X.shape[0]),
        "n_months": n_months,
        "kfold_cv": {
            "n_splits": 5,
            "models": kfold_results,
        },
        "group_kfold_by_month": {
            "n_splits": group_splits,
            "models": gkfold_results,
        },
        "hybrid_vs_raw_xgboost": {
            "raw_xgb_test_rmse": raw_rmse,
            "hybrid_xgb_test_rmse": hybrid_rmse,
            "raw_xgb_test_mae": raw_mae,
            "hybrid_xgb_test_mae": hybrid_mae,
            "rmse_improvement": float(raw_rmse - hybrid_rmse),
            "above_dewpoint_violations_raw": raw_violations,
            "above_dewpoint_violations_hybrid": hybrid_violations,
        },
        "conformal_prediction": {
            "target_coverage": 0.90,
            "conformal_q90": conformal_q90,
            "empirical_coverage": empirical_coverage,
        },
        "global_shap_ranking": global_shap_ranking,
    }

    report_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    """CLI entrypoint for offline benchmarking report generation."""
    parser = argparse.ArgumentParser(description="Run off-hot-path AWG benchmark suite.")
    parser.add_argument("--csv", type=Path, default=Path("data/raw/awg_historical.csv"))
    parser.add_argument("--out", type=Path, default=Path("models/benchmark_report.json"))
    args = parser.parse_args()

    report = run_offline_benchmarks(csv_path=args.csv, out_path=args.out)
    comp = report["hybrid_vs_raw_xgboost"]
    print(
        f"Benchmark saved -> {args.out} | "
        f"Hybrid RMSE={comp['hybrid_xgb_test_rmse']:.5f} vs Raw RMSE={comp['raw_xgb_test_rmse']:.5f} | "
        f"Conformal90 coverage={report['conformal_prediction']['empirical_coverage']:.3f}"
    )


if __name__ == "__main__":
    main()
