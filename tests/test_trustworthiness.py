"""Unit and integration tests for Page 3 Model Trustworthiness & validation logic."""

import unittest

from models.model_interface import PlaceholderAWGModelAdapter, SRPModelAdapter
from utils.config import MACHINE_PARAMETERS
from utils.trustworthiness import (
    build_domain_audit_rows,
    compute_sensitivity_sweep,
    evaluate_trustworthiness,
    run_physical_law_checks,
    scale_ml_output_for_duration,
)


def _sample_weather(rh: float = 70.0, temp_c: float = 30.0, dp_c: float = 23.9) -> dict:
    return {
        "ambient_temp_c": temp_c,
        "relative_humidity_pct": rh,
        "wind_speed_ms": 2.0,
        "pressure_mmhg": 755.0,
        "solar_radiation_wm2": 450.0,
        "dew_point_c": dp_c,
    }


def _sample_machine_params(tevp: float = 22.0) -> dict:
    return {
        "Tevp": tevp,
        "Thot": 60.0,
        "Tcold": 27.0,
        "Th_TEC": 58.0,
    }


def _sample_bounds() -> dict:
    return {
        k: {"min": float(v["min"]), "max": float(v["max"]), "default": float(v["default"])}
        for k, v in MACHINE_PARAMETERS.items()
    }


class TestModelTrustworthiness(unittest.TestCase):
    """Test suite for SRP diagnostics, scaling, sweeps, domain audit, and physical laws."""

    def setUp(self) -> None:
        self.adapter = SRPModelAdapter()
        self.placeholder = PlaceholderAWGModelAdapter()
        self.specs = {
            "volumetric_airflow_m3_h": 195.39,
            "air_mass_flow_kg_s": None,
            "cooling_capacity_kw": None,
            "system_efficiency": 0.35,
            "operation_hours": 1.0,
        }

    def test_srp_diagnostics_decomposition_and_ood(self) -> None:
        self.assertTrue(self.adapter.is_ready(), "SRPModelAdapter artifacts must be present")
        # In-domain condensing state
        in_domain_features = {
            "Month": 6.0,
            "Day": 15.0,
            "Solar_Hours": 12.0,
            "Solar_Radiation": 500.0,
            "Tevp": 22.0,
            "Thot": 60.0,
            "Tcold": 27.0,
            "Th_TEC": 58.0,
            "Ambient_Temp": 30.0,
            "Relative_Humidity": 70.0,
            "Wind_Speed": 1.5,
            "Absolute_Pressure": 100.6,
            "Dew_Point_Temp": 23.9,
        }
        diag = self.adapter.get_prediction_diagnostics(in_domain_features)
        self.assertIsNotNone(diag)
        assert diag is not None
        self.assertEqual(diag.model_mode, "physics_residual")
        self.assertFalse(diag.is_ood)
        self.assertGreater(diag.psychro_cap_l_per_h or 0.0, 0.0)
        expected = min(
            diag.psychro_cap_l_per_h or 0.0,
            max(0.0, (diag.physics_baseline_l_per_h or 0.0) + (diag.applied_residual_l_per_h or 0.0)),
        )
        self.assertAlmostEqual(diag.prediction_l_per_h, expected, places=3)

        # OOD state: Tevp=6.0 is below SRP training min (21.0) -> residual clamped to 0
        ood_features = dict(in_domain_features, Tevp=6.0)
        diag_ood = self.adapter.get_prediction_diagnostics(ood_features)
        self.assertIsNotNone(diag_ood)
        assert diag_ood is not None
        self.assertTrue(diag_ood.is_ood)
        self.assertIn("Tevp", diag_ood.ood_features)
        self.assertEqual(diag_ood.applied_residual_l_per_h, 0.0)

        # Non-condensing state: Tevp >= Dew_Point_Temp -> 0.0
        dry_features = dict(in_domain_features, Tevp=28.0)
        diag_dry = self.adapter.get_prediction_diagnostics(dry_features)
        self.assertIsNotNone(diag_dry)
        assert diag_dry is not None
        self.assertEqual(diag_dry.prediction_l_per_h, 0.0)
        self.assertEqual(diag_dry.interval_high_l_per_h, 0.0)

    def test_scale_ml_output_for_duration(self) -> None:
        for hrs in (1.0, 6.0, 24.0):
            period_l, rate_h = scale_ml_output_for_duration(1.25, "rate_l_per_h", 1.0, hrs)
            self.assertAlmostEqual(rate_h or 0.0, 1.25, places=4)
            self.assertAlmostEqual(period_l or 0.0, round(1.25 * hrs, 4), places=4)

        p_int, r_int = scale_ml_output_for_duration(3.0, "per_interval_l", 2.0, 6.0)
        self.assertAlmostEqual(r_int or 0.0, 1.5, places=4)
        self.assertAlmostEqual(p_int or 0.0, 9.0, places=4)

    def test_evaluate_trustworthiness_branches(self) -> None:
        w = _sample_weather()
        m = _sample_machine_params(22.0)

        high = evaluate_trustworthiness(1.05, 1.0, "COMPLETE", [], w, m)
        self.assertEqual(high.agreement_status, "HIGH AGREEMENT")

        mod = evaluate_trustworthiness(1.25, 1.0, "COMPLETE", [], w, m)
        self.assertEqual(mod.agreement_status, "MODERATE AGREEMENT")

        low = evaluate_trustworthiness(1.80, 1.0, "COMPLETE", [], w, m)
        self.assertEqual(low.agreement_status, "LOW AGREEMENT")

        insuff = evaluate_trustworthiness(None, 1.0, "COMPLETE", [], w, m)
        self.assertEqual(insuff.agreement_status, "INSUFFICIENT DATA")

        viol = evaluate_trustworthiness(0.50, 0.0, "ZERO_CONDENSATION", [], w, m)
        self.assertEqual(viol.agreement_status, "LOW AGREEMENT")
        self.assertTrue(any("physical violation" in msg.lower() for msg in viol.warnings))

    def test_build_domain_audit_rows_10_features(self) -> None:
        w = _sample_weather()
        m = _sample_machine_params(6.0)
        m_bounds = self.adapter.get_validated_bounds()
        rows = build_domain_audit_rows(w, m, dataset_ranges=None, model_bounds=m_bounds, model_ood_features=["Tevp"])
        self.assertEqual(len(rows), 10)
        by_param = {r["Parameter"]: r for r in rows}
        self.assertEqual(by_param["Evaporator Temp (Tevp)"]["Status"], "Model OOD")
        self.assertEqual(by_param["Atmospheric Pressure (mmHg)" if "Atmospheric Pressure (mmHg)" in by_param else "Atmospheric Pressure"]["Status"], "In-Domain")

    def test_sensitivity_sweeps_and_physical_laws(self) -> None:
        w = _sample_weather()
        m = _sample_machine_params(14.0)
        bounds = _sample_bounds()

        tevp_df = compute_sensitivity_sweep("Tevp", w, m, self.specs, bounds, adapter=self.adapter, n_points=15)
        rh_df = compute_sensitivity_sweep("RH", w, m, self.specs, bounds, adapter=self.adapter, n_points=15)

        self.assertEqual(len(tevp_df), 15)
        self.assertIn("ml_rate_l_h", tevp_df.columns)
        self.assertTrue((tevp_df["ml_rate_l_h"] >= 0.0).all())
        self.assertTrue((rh_df["dew_point_c"].diff().dropna() > 0.0).all())

        laws = run_physical_law_checks(
            w, m, self.specs, bounds, adapter=self.adapter, tevp_sweep_df=tevp_df, rh_sweep_df=rh_df
        )
        self.assertEqual(len(laws), 5)
        by_id = {c.law_id: c for c in laws}
        self.assertEqual(by_id["condensation_gate"].status, "PASS")
        self.assertEqual(by_id["mass_conservation"].status, "PASS")
        self.assertEqual(by_id["non_negativity"].status, "PASS")

        pending_laws = run_physical_law_checks(w, m, self.specs, bounds, adapter=self.placeholder)
        self.assertEqual(len(pending_laws), 5)
        self.assertTrue(all(c.status == "PENDING" for c in pending_laws))


if __name__ == "__main__":
    unittest.main()
