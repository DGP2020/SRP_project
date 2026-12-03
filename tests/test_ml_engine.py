"""Tests for synthetic AWG dataset generation, XGBoost training, and HybridPredictor."""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.generate_synthetic_awg_data import (
    generate_and_save_datasets,
    generate_synthetic_awg_dataframe,
)
from src.ml_engine import HybridPredictor, train_and_save_model
from src.schemas import CANONICAL_FEATURES, TelemetryPacket, TwinPrediction


def test_synthetic_dataset_generator_schema_and_condensation_gate(tmp_path: Path) -> None:
    """Dataset generator emits 13 canonical features + non-negative Actual_Yield_L with ~12% dry cases."""
    df = generate_synthetic_awg_dataframe(n_rows=500, seed=42)
    df_repeat = generate_synthetic_awg_dataframe(n_rows=500, seed=42)

    assert len(df) == 500
    pd.testing.assert_frame_equal(df, df_repeat)

    for feat in CANONICAL_FEATURES:
        assert feat in df.columns
    assert "Actual_Yield_L" in df.columns

    assert (df["Actual_Yield_L"] >= 0.0).all()
    assert not df[list(CANONICAL_FEATURES) + ["Actual_Yield_L"]].isna().any().any()

    above_dewpoint = df["Tevp"] >= df["Dew_Point_Temp"]
    frac_above = float(above_dewpoint.mean())
    assert 0.08 <= frac_above <= 0.16
    assert (df.loc[above_dewpoint, "Actual_Yield_L"] == 0.0).all()

    # Every generated row must validate cleanly as a TelemetryPacket
    row = df.iloc[0]
    packet = TelemetryPacket(
        timestamp=datetime(2026, int(row["Month"]), int(row["Day"]), 12, 0, tzinfo=timezone.utc),
        **{feat: float(row[feat]) if feat not in ("Month", "Day") else int(row[feat]) for feat in CANONICAL_FEATURES},
        actual_yield_l=float(row["Actual_Yield_L"]),
    )
    assert packet.to_feature_array().shape == (13,)

    # File export writes CSV + Parquet
    csv_path = tmp_path / "raw" / "awg_historical.csv"
    parquet_path = tmp_path / "processed" / "test_stream.parquet"
    hist_df, stream_df = generate_and_save_datasets(
        raw_csv_path=csv_path,
        parquet_path=parquet_path,
        n_historical=150,
        n_stream=40,
        seed=42,
    )
    assert csv_path.exists()
    assert parquet_path.exists()
    assert len(hist_df) == 150
    assert len(stream_df) == 40
    assert "timestamp" in stream_df.columns


def test_train_and_save_model_writes_artifacts_and_dynamic_metrics(tmp_path: Path) -> None:
    """train_and_save_model exports booster JSON + metadata with bounds, conformal q90, and metrics."""
    df = generate_synthetic_awg_dataframe(n_rows=300, seed=42)
    csv_path = tmp_path / "train.csv"
    df.to_csv(csv_path, index=False)

    out_dir = tmp_path / "models"
    result = train_and_save_model(csv_path=csv_path, out_dir=out_dir)

    model_path = out_dir / "xgb_water_yield.json"
    metadata_path = out_dir / "scaler_metadata.json"
    assert model_path.exists()
    assert metadata_path.exists()

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["feature_order"] == list(CANONICAL_FEATURES)
    assert set(metadata["feature_bounds"].keys()) == set(CANONICAL_FEATURES)
    for feat in CANONICAL_FEATURES:
        bounds = metadata["feature_bounds"][feat]
        assert bounds["min"] <= bounds["max"]

    assert isinstance(metadata["conformal_q90"], float)
    assert metadata["conformal_q90"] >= 0.0
    assert metadata["mae"] >= 0.0
    assert metadata["rmse"] >= metadata["mae"]
    assert 0.5 < metadata["r2"] <= 1.0
    assert result["rmse"] == pytest.approx(metadata["rmse"])


def test_train_and_save_model_maps_context_column_aliases(tmp_path: Path) -> None:
    """CSV files using spaced CONTEXT_COLUMN_ALIASES headers are normalized before training."""
    df = generate_synthetic_awg_dataframe(n_rows=180, seed=7)
    df_aliased = df.rename(
        columns={
            "Solar_Hours": "Solar Hours",
            "Solar_Radiation": "Solar Radiation",
            "Ambient_Temp": "Ambient Temperature",
            "Relative_Humidity": "Relative Humidity",
            "Wind_Speed": "Wind Speed",
            "Absolute_Pressure": "Absolute Pressure",
            "Dew_Point_Temp": "Dew Point Temperature",
        }
    )
    csv_path = tmp_path / "aliased.csv"
    df_aliased.to_csv(csv_path, index=False)

    out_dir = tmp_path / "models_aliased"
    train_and_save_model(csv_path=csv_path, out_dir=out_dir)

    metadata = json.loads((out_dir / "scaler_metadata.json").read_text(encoding="utf-8"))
    assert metadata["feature_order"] == list(CANONICAL_FEATURES)


@pytest.fixture(scope="module")
def trained_predictor_paths(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """Train a lightweight model once for HybridPredictor unit tests."""
    base_dir = tmp_path_factory.mktemp("ml_artifacts")
    df = generate_synthetic_awg_dataframe(n_rows=320, seed=42)
    csv_path = base_dir / "awg_train.csv"
    df.to_csv(csv_path, index=False)
    out_dir = base_dir / "models"
    train_and_save_model(csv_path=csv_path, out_dir=out_dir)
    return out_dir / "xgb_water_yield.json", out_dir / "scaler_metadata.json"


def test_hybrid_predictor_lazy_loading(
    trained_predictor_paths: tuple[Path, Path],
    sample_telemetry_data: dict,
) -> None:
    """Instantiation loads nothing; predict_fast loads _booster only while keeping _explainer None."""
    model_path, metadata_path = trained_predictor_paths
    predictor = HybridPredictor(model_path=model_path, metadata_path=metadata_path)

    assert predictor._booster is None
    assert predictor._explainer is None

    packet = TelemetryPacket(**sample_telemetry_data)
    fast_pred = predictor.predict_fast(packet)

    assert isinstance(fast_pred, TwinPrediction)
    assert predictor._booster is not None
    assert predictor._explainer is None
    assert fast_pred.shap_top_features == {}


def test_hybrid_predictor_batch_and_condensation_gate(
    trained_predictor_paths: tuple[Path, Path],
    sample_telemetry_data: dict,
) -> None:
    """predict_raw_batch returns (N,) floats and predict_fast enforces gray-box condensation gate."""
    model_path, metadata_path = trained_predictor_paths
    predictor = HybridPredictor(model_path=model_path, metadata_path=metadata_path)

    wet_packet = TelemetryPacket(**sample_telemetry_data)
    X_single = wet_packet.to_feature_array().reshape(1, -1)
    X_batch = np.vstack([X_single] * 5)

    preds_batch = predictor.predict_raw_batch(X_batch)
    assert isinstance(preds_batch, np.ndarray)
    assert preds_batch.shape == (5,)
    assert np.all(np.isfinite(preds_batch))

    with pytest.raises(ValueError):
        predictor.predict_raw_batch(np.zeros((2, 5), dtype=np.float32))

    # Wet operation (Tevp < Dew_Point_Temp)
    wet_pred = predictor.predict_fast(wet_packet, dt_hours=1.0)
    assert wet_pred.condensation_active is True
    assert wet_pred.predicted_yield_l >= 0.0
    assert wet_pred.psychrometric_max_l > 0.0
    assert wet_pred.estimated_power_kw > 0.0
    assert wet_pred.estimated_energy_kwh == pytest.approx(wet_pred.estimated_power_kw)
    assert wet_pred.specific_energy_kwh_per_l >= 0.0
    assert wet_pred.yield_ci_lower is not None
    assert wet_pred.yield_ci_upper is not None
    assert 0.0 <= wet_pred.yield_ci_lower <= wet_pred.predicted_yield_l <= wet_pred.yield_ci_upper
    assert wet_pred.shap_top_features == {}

    # Dry boundary (Tevp == Dew_Point_Temp) and above dew point (Tevp > Dew_Point_Temp)
    for delta in (0.0, 3.0):
        dry_data = dict(sample_telemetry_data)
        dry_data["Tevp"] = dry_data["Dew_Point_Temp"] + delta
        dry_packet = TelemetryPacket(**dry_data)
        dry_pred = predictor.predict_fast(dry_packet)
        assert dry_pred.condensation_active is False
        assert dry_pred.predicted_yield_l == 0.0
        assert dry_pred.psychrometric_max_l == 0.0
        assert dry_pred.yield_ci_lower == 0.0
        assert dry_pred.yield_ci_upper == 0.0


def test_hybrid_predictor_live_shap_latency_and_ood(
    trained_predictor_paths: tuple[Path, Path],
    sample_telemetry_data: dict,
) -> None:
    """predict(include_shap=True) emits top-5 SHAP features in <50ms post-warmup and flags OOD inputs."""
    model_path, metadata_path = trained_predictor_paths
    predictor = HybridPredictor(model_path=model_path, metadata_path=metadata_path)
    packet = TelemetryPacket(**sample_telemetry_data)

    # Warmup call absorbs one-time lazy shap import & TreeExplainer construction
    warmup = predictor.predict(packet, include_shap=True)
    assert predictor._explainer is not None
    assert len(warmup.shap_top_features) == 5
    assert set(warmup.shap_top_features.keys()).issubset(set(CANONICAL_FEATURES))

    # Check sorting by absolute contribution descending
    abs_vals = [abs(v) for v in warmup.shap_top_features.values()]
    assert abs_vals == sorted(abs_vals, reverse=True)

    # Steady-state CPU latency check (< 50 ms)
    timings_ms: list[float] = []
    for _ in range(15):
        t0 = time.perf_counter()
        res = predictor.predict(packet, include_shap=True)
        timings_ms.append((time.perf_counter() - t0) * 1000.0)
        assert len(res.shap_top_features) == 5

    median_ms = float(np.median(timings_ms))
    assert median_ms < 50.0, f"Median predict+SHAP latency too high: {median_ms:.2f} ms"

    # include_shap=False should avoid SHAP computation
    no_shap = predictor.predict(packet, include_shap=False)
    assert no_shap.shap_top_features == {}

    # OOD detection: in-distribution vs extreme out-of-bounds input
    assert predictor.is_ood(packet) is False
    assert warmup.is_ood is False

    ood_data = dict(sample_telemetry_data)
    ood_data["Ambient_Temp"] = 68.0
    ood_packet = TelemetryPacket(**ood_data)
    assert predictor.is_ood(ood_packet) is True
    ood_pred = predictor.predict_fast(ood_packet)
    assert ood_pred.is_ood is True
