"""Tests for the LSTM migration. Logic tests use a stand-in network; artifact tests
run only once TensorFlow and the trained LSTM files are present."""

import importlib.util
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from models.model_interface import LSTMModelAdapter, SRPModelAdapter
from models.train_lstm_model import grouped_split, load_data, segment_ids, window_indices
from utils.config import ARTIFACTS_DIR

FEATURES = {
    "Month": 6.0, "Day": 15.0, "Solar_Hours": 12.0, "Solar_Radiation": 500.0,
    "Tevp": 22.0, "Thot": 85.0, "Tcold": 28.0, "Th_TEC": 58.0,
    "Ambient_Temp": 30.0, "Relative_Humidity": 70.0, "Wind_Speed": 1.5,
    "Absolute_Pressure": 100.6, "Dew_Point_Temp": 23.9,
}
HAS_ARTIFACTS = importlib.util.find_spec("tensorflow") is not None and all(
    (ARTIFACTS_DIR / n).is_file()
    for n in (LSTMModelAdapter.MODEL_FILE, LSTMModelAdapter.SCALER_FILE, LSTMModelAdapter.METADATA_FILE)
)


class _IdentityScaler:
    def transform(self, frame):
        return frame.to_numpy()


def _stub_adapter(output=0.05):
    with tempfile.TemporaryDirectory() as tmp:
        adapter = LSTMModelAdapter(Path(tmp))
    adapter.model = lambda x, training=False: np.full((len(x), 1), output, dtype=np.float32)
    adapter.scaler = _IdentityScaler()
    adapter.sequence_length = 12
    adapter.metadata = {
        "model_mode": "physics_residual",
        "conformal_q90": 0.1,
        "feature_order": list(FEATURES),
        "feature_bounds": {k: {"min": v - 1, "max": v + 1} for k, v in FEATURES.items()},
    }
    return adapter


class TestLSTMLogic(unittest.TestCase):
    def test_missing_artifacts_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            adapter = LSTMModelAdapter(Path(tmp))
        self.assertFalse(adapter.get_status().is_connected)
        self.assertIn("Missing LSTM artifact", adapter.get_status().message)
        self.assertIsNone(adapter.predict_single(FEATURES).predicted_water_litres)

    def test_corrupt_artifacts_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("lstm_awg_model.keras", "lstm_scaler.joblib", "lstm_metadata.json"):
                (Path(tmp) / name).write_text("broken")
            adapter = LSTMModelAdapter(Path(tmp))
        self.assertIn("Error loading", adapter.get_status().message)

    def test_single_matches_batch(self):
        adapter = _stub_adapter()
        single = adapter.predict_single(FEATURES)
        self.assertTrue(single.success, single.message)
        batch = adapter.predict_batch(pd.DataFrame([FEATURES] * 3))
        np.testing.assert_allclose(batch, single.predicted_water_litres, atol=1e-4)

    def test_missing_and_nan_inputs_fail(self):
        adapter = _stub_adapter()
        missing = {k: v for k, v in FEATURES.items() if k != "Tevp"}
        self.assertFalse(adapter.predict_single(missing).success)
        self.assertFalse(adapter.predict_single(dict(FEATURES, Tevp=float("nan"))).success)

    def test_nan_model_output_fails(self):
        self.assertFalse(_stub_adapter(float("nan")).predict_single(FEATURES).success)

    def test_condensation_cap_and_ood(self):
        adapter = _stub_adapter(99.0)
        diag = adapter.get_prediction_diagnostics(FEATURES)
        self.assertEqual(diag.prediction_l_per_h, diag.psychro_cap_l_per_h)
        self.assertEqual(adapter.predict_single(dict(FEATURES, Tevp=25.0)).predicted_water_litres, 0.0)
        ood = adapter.get_prediction_diagnostics(dict(FEATURES, Tevp=10.0))
        self.assertTrue(ood.is_ood)
        self.assertEqual(ood.applied_residual_l_per_h, 0.0)

    def test_negative_output_clamped(self):
        self.assertEqual(_stub_adapter(-99.0).predict_single(FEATURES).predicted_water_litres, 0.0)

    def test_windows_are_causal_and_splits_disjoint(self):
        df, X, y = load_data()
        segments = segment_ids(df, X)
        windows = window_indices(segments)
        rows = np.arange(len(df))[:, None]
        self.assertTrue((windows <= rows).all())
        self.assertTrue((segments[windows] == segments[rows]).all())
        _, cap = SRPModelAdapter._physics_baseline_and_cap_vectorized(X)
        parts = grouped_split(df["curve_id"].to_numpy(), cap > 0)
        curves = [set(df["curve_id"].iloc[p]) for p in parts]
        self.assertFalse(curves[0] & curves[1] or curves[0] & curves[2] or curves[1] & curves[2])
        self.assertEqual(sum(len(p) for p in parts), len(df))


@unittest.skipUnless(HAS_ARTIFACTS, "TensorFlow or trained LSTM artifacts not present")
class TestLSTMArtifact(unittest.TestCase):
    def test_load_metadata_and_predict(self):
        adapter = LSTMModelAdapter()
        self.assertTrue(adapter.is_ready(), adapter.load_error)
        self.assertEqual(adapter.get_trust_metadata()["sequence_length"], 12)
        self.assertEqual(adapter.get_status().output_semantics, "rate_l_per_h")
        first = adapter.predict_single(FEATURES)
        self.assertTrue(first.success, first.message)
        self.assertGreaterEqual(first.predicted_water_litres, 0.0)
        self.assertAlmostEqual(
            float(adapter.predict_batch(pd.DataFrame([FEATURES]))[0]), first.predicted_water_litres, places=3
        )


@unittest.skipUnless(importlib.util.find_spec("streamlit"), "streamlit not installed")
class TestStartup(unittest.TestCase):
    def test_app_starts(self):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=120).run()
        self.assertFalse(app.exception)


if __name__ == "__main__":
    unittest.main()
