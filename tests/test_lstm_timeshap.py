"""Unit and integration tests for the PyTorch LSTM model and TimeSHAP explainability."""

from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from models.explainability import compute_timeshap_explanations
from models.model_interface import SRPLSTMModelAdapter, get_active_model_adapter


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _sample_weather(with_hourly: bool = True) -> dict:
    base = {
        "ambient_temp_c": 30.0,
        "relative_humidity_pct": 72.0,
        "wind_speed_ms": 1.8,
        "pressure_mmhg": 756.0,
        "solar_radiation_wm2": 520.0,
        "dew_point_c": 24.4,
    }
    if with_hourly:
        base["hourly_series"] = [
            {
                "time": f"2026-06-15T{9 + i:02d}:00",
                "ambient_temp_c": 27.5 + 0.5 * i,
                "relative_humidity_pct": 78.0 - 1.2 * i,
                "dew_point_c": 23.4 + 0.15 * i,
                "pressure_mmhg": 756.0,
                "wind_speed_ms": 1.4 + 0.1 * i,
                "solar_radiation_wm2": 320.0 + 40.0 * i,
            }
            for i in range(6)
        ]
    return base


def _sample_machine(tevp: float = 22.0) -> dict:
    return {
        "Tevp": tevp,
        "Thot": 82.0,
        "Tcold": 27.0,
        "Th_TEC": 58.0,
    }


class TestLSTMAndTimeSHAP(unittest.TestCase):
    """Verify LSTM model inference, sequential trajectory, TimeSHAP, and UI text."""

    def setUp(self) -> None:
        self.adapter = get_active_model_adapter()

    def test_active_adapter_is_lstm_on_clean_dataset(self) -> None:
        self.assertIsInstance(self.adapter, SRPLSTMModelAdapter)
        self.assertTrue(self.adapter.is_ready())
        status = self.adapter.get_status()
        self.assertIn("LSTM", status.model_name)
        meta = self.adapter.get_trust_metadata()
        self.assertEqual(meta.get("model_type"), "lstm")
        self.assertEqual(meta.get("training_source"), "data/AWG_Dataset_clean.csv")
        self.assertEqual(int(meta.get("seq_len", 0)), 6)

    def test_predict_sequences_and_physics_gates(self) -> None:
        assert isinstance(self.adapter, SRPLSTMModelAdapter)
        weather = _sample_weather(with_hourly=True)
        seq, labels = self.adapter.build_sequence_from_weather(weather, _sample_machine(22.0))
        self.assertEqual(seq.shape, (1, 6, 13))
        self.assertEqual(len(labels), 6)

        # Variable sequence lengths T=1, T=3, T=6
        for t_len in (1, 3, 6):
            pred = self.adapter.predict_sequences(seq[:, -t_len:, :])
            self.assertEqual(pred.shape, (1,))
            self.assertTrue(np.isfinite(pred[0]))
            self.assertGreaterEqual(float(pred[0]), 0.0)

        # Condensation gate: Tevp >= Dew_Point_Temp -> 0.0
        dry_seq, _ = self.adapter.build_sequence_from_weather(weather, _sample_machine(28.0))
        dry_pred = self.adapter.predict_sequences(dry_seq)
        self.assertEqual(float(dry_pred[0]), 0.0)

        # Mass conservation cap check
        last_df = pd.DataFrame(seq[:, -1, :], columns=self.adapter.feature_order)
        _, cap = self.adapter._physics_baseline_and_cap_vectorized(last_df)
        pred_full = self.adapter.predict_sequences(seq)
        self.assertLessEqual(float(pred_full[0]), float(cap[0]) + 1e-6)

        # OOD clamping check: Tevp=6.0 is outside [21.0, 28.0]
        diag_ood = self.adapter.get_prediction_diagnostics({
            "Tevp": 6.0,
            "Thot": 82.0,
            "Tcold": 27.0,
            "Th_TEC": 58.0,
            "ambient_temp": 30.0,
            "relative_humidity": 72.0,
            "wind_speed": 1.8,
            "pressure_mmhg": 756.0,
            "solar_radiation": 520.0,
            "dew_point": 24.4,
        })
        self.assertIsNotNone(diag_ood)
        assert diag_ood is not None
        self.assertTrue(diag_ood.is_ood)
        self.assertEqual(diag_ood.applied_residual_l_per_h, 0.0)

    def test_predict_trajectory_df(self) -> None:
        assert isinstance(self.adapter, SRPLSTMModelAdapter)
        traj_df = pd.DataFrame([
            {
                "Month": 6.0,
                "Day": 15.0,
                "Solar_Hours": 9.0 + i,
                "Solar_Radiation": 350.0 + 40.0 * i,
                "Tevp": 22.0,
                "Thot": 82.0,
                "Tcold": 27.0,
                "Th_TEC": 58.0,
                "ambient_temp": 28.0 + 0.4 * i,
                "relative_humidity": 74.0 - i,
                "wind_speed": 1.6,
                "pressure_mmhg": 756.0,
                "dew_point": 23.2,
            }
            for i in range(8)
        ])
        rates = self.adapter.predict_trajectory_df(traj_df)
        self.assertEqual(rates.shape, (8,))
        self.assertTrue(np.all(np.isfinite(rates)))
        self.assertTrue(np.all(rates >= 0.0))

    def test_timeshap_explanations_with_and_without_hourly(self) -> None:
        for with_hourly in (True, False):
            res = compute_timeshap_explanations(
                weather_data=_sample_weather(with_hourly=with_hourly),
                machine_params=_sample_machine(22.0),
                background_df=None,
                adapter=self.adapter,
            )
            self.assertTrue(res.available, msg=res.message)
            self.assertEqual(res.explainer_method, "TimeSHAP")
            self.assertIsNotNone(res.local_shap_values)
            assert res.local_shap_values is not None
            self.assertEqual(len(res.local_shap_values), 13)
            self.assertTrue(np.all(np.isfinite(res.local_shap_values)))
            self.assertIsNotNone(res.event_importance_df)
            self.assertFalse(res.event_importance_df.empty)
            self.assertIsNotNone(res.global_importance_df)
            self.assertFalse(res.global_importance_df.empty)
            self.assertTrue(len(res.temporal_reasons) > 0)

    def test_no_xgboost_references_in_ui_or_model_code(self) -> None:
        targets = (
            list((PROJECT_ROOT / "pages").glob("*.py"))
            + list((PROJECT_ROOT / "components").glob("*.py"))
            + [PROJECT_ROOT / "models" / "model_interface.py", PROJECT_ROOT / "utils" / "trustworthiness.py"]
        )
        for path in targets:
            text = path.read_text(encoding="utf-8").lower()
            self.assertNotIn("xgboost", text, msg=f"Found stale 'xgboost' in {path}")
            self.assertNotIn("δ_xgb", text, msg=f"Found stale 'Δ_xgb' in {path}")


if __name__ == "__main__":
    unittest.main()
