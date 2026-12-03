"""Tests for strictly off-hot-path multi-baseline & leakage-audit benchmarking."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.generate_synthetic_awg_data import generate_synthetic_awg_dataframe
from src.benchmark import run_offline_benchmarks
from src.schemas import CANONICAL_FEATURES


def test_run_offline_benchmarks_produces_complete_report(tmp_path: Path) -> None:
    """run_offline_benchmarks evaluates 4 models across KFold & GroupKFold(Month), Hybrid vs Raw, conformal, and SHAP."""
    df = generate_synthetic_awg_dataframe(n_rows=240, seed=42)
    csv_path = tmp_path / "bench_data.csv"
    df.to_csv(csv_path, index=False)

    out_path = tmp_path / "reports" / "benchmark_report.json"
    report = run_offline_benchmarks(csv_path=csv_path, out_path=out_path)

    assert out_path.exists()
    persisted = json.loads(out_path.read_text(encoding="utf-8"))
    assert persisted == report

    assert report["dataset_rows"] == 240
    assert report["n_months"] >= 3

    expected_models = {
        "Ridge",
        "RandomForestRegressor",
        "HistGradientBoostingRegressor",
        "XGBRegressor",
    }

    # 5-Fold CV
    kfold = report["kfold_cv"]
    assert kfold["n_splits"] == 5
    assert set(kfold["models"].keys()) == expected_models
    for metrics in kfold["models"].values():
        assert metrics["mae"] >= 0.0
        assert metrics["rmse"] >= metrics["mae"]
        assert metrics["r2"] <= 1.0

    # GroupKFold by Month leakage audit
    gkfold = report["group_kfold_by_month"]
    assert gkfold["n_splits"] == min(5, report["n_months"])
    assert set(gkfold["models"].keys()) == expected_models
    for metrics in gkfold["models"].values():
        assert metrics["mae"] >= 0.0
        assert metrics["rmse"] >= metrics["mae"]
        assert metrics["r2"] <= 1.0

    # Hybrid Physics+XGBoost vs Raw XGBoost comparison
    comp = report["hybrid_vs_raw_xgboost"]
    assert comp["raw_xgb_test_rmse"] >= 0.0
    assert comp["hybrid_xgb_test_rmse"] >= 0.0
    assert comp["hybrid_xgb_test_rmse"] <= comp["raw_xgb_test_rmse"] + 1e-9
    assert comp["above_dewpoint_violations_hybrid"] == 0

    # Conformal coverage
    conformal = report["conformal_prediction"]
    assert conformal["target_coverage"] == pytest.approx(0.90)
    assert conformal["conformal_q90"] >= 0.0
    assert 0.0 <= conformal["empirical_coverage"] <= 1.0

    # Global mean |SHAP| ranking
    shap_ranking = report["global_shap_ranking"]
    assert len(shap_ranking) == len(CANONICAL_FEATURES)
    ranked_features = [item["feature"] for item in shap_ranking]
    assert set(ranked_features) == set(CANONICAL_FEATURES)
    mean_abs_vals = [item["mean_abs_shap"] for item in shap_ranking]
    assert all(val >= 0.0 for val in mean_abs_vals)
    assert mean_abs_vals == sorted(mean_abs_vals, reverse=True)
