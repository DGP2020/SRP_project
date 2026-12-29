"""Unit, contract, and component tests for Engineering Design & Operations (Page 4)."""

import unittest
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


class TestEngineeringServiceContract(unittest.TestCase):
    """Tests for services.engineering_service contracts, 5 materials, and zero-fabrication."""

    def setUp(self) -> None:
        from services.engineering_service import set_active_engineering_backend

        set_active_engineering_backend(None)

    def tearDown(self) -> None:
        from services.engineering_service import set_active_engineering_backend

        set_active_engineering_backend(None)

    def test_five_simulated_materials_distinct_properties(self) -> None:
        from services.engineering_service import FILAMENT_MATERIALS

        self.assertEqual(len(FILAMENT_MATERIALS), 5)
        expected_ids = {
            "copper_c11000",
            "aluminum_6061",
            "stainless_316l",
            "brass_c26000",
            "titanium_gr2",
        }
        self.assertEqual(set(FILAMENT_MATERIALS.keys()), expected_ids)
        conductivities = set()
        for mat_id, mat in FILAMENT_MATERIALS.items():
            self.assertIn("name", mat)
            self.assertIn("thermal_conductivity_w_mk", mat)
            self.assertIn("density_kg_m3", mat)
            self.assertIn("wettability_index", mat)
            self.assertIn("corrosion_grade", mat)
            self.assertIn("max_temp_c", mat)
            self.assertLess(mat["min_length_m"], mat["recommended_min_m"])
            self.assertLessEqual(mat["recommended_min_m"], mat["recommended_length_m"])
            self.assertLessEqual(mat["recommended_length_m"], mat["recommended_max_m"])
            self.assertLess(mat["recommended_max_m"], mat["max_length_m"])
            conductivities.add(mat["thermal_conductivity_w_mk"])
        self.assertEqual(len(conductivities), 5)

    def test_classify_parameter_status_boundaries(self) -> None:
        from services.engineering_service import classify_parameter_status

        self.assertEqual(classify_parameter_status(None, 0.0, 10.0, 2.0, 8.0), "PENDING")
        self.assertEqual(classify_parameter_status(5.0, None, 10.0, 2.0, 8.0), "PENDING")
        self.assertEqual(classify_parameter_status(5.0, 0.0, 10.0, 2.0, 8.0), "OK")
        self.assertEqual(classify_parameter_status(2.0, 0.0, 10.0, 2.0, 8.0), "OK")
        self.assertEqual(classify_parameter_status(8.0, 0.0, 10.0, 2.0, 8.0), "OK")
        self.assertEqual(classify_parameter_status(1.0, 0.0, 10.0, 2.0, 8.0), "WARN")
        self.assertEqual(classify_parameter_status(9.5, 0.0, 10.0, 2.0, 8.0), "WARN")
        self.assertEqual(classify_parameter_status(-0.1, 0.0, 10.0, 2.0, 8.0), "CRITICAL")
        self.assertEqual(classify_parameter_status(10.1, 0.0, 10.0, 2.0, 8.0), "CRITICAL")
        self.assertEqual(classify_parameter_status(5.0, 0.0, 10.0, None, None), "OK")

    def test_default_design_parameters_pending_with_live_passthrough(self) -> None:
        from services.engineering_service import (
            PENDING_STATUS_LABEL,
            get_design_parameters,
            get_operating_limits,
            validate_design_constraints,
        )

        context = {
            "machine_params": {"Tevp": 8.0, "Thot": 45.0, "Tcold": 12.0, "Th_TEC": 50.0},
            "weather_data": {
                "ambient_temp_c": 31.0,
                "relative_humidity_pct": 72.0,
                "solar_radiation_wm2": 520.0,
                "wind_speed_ms": 2.4,
                "pressure_mmhg": 756.0,
            },
        }
        res = get_design_parameters(context)
        limits = get_operating_limits(context)
        self.assertFalse(res.available)
        self.assertEqual(res.status_label, PENDING_STATUS_LABEL)
        self.assertEqual(len(res.parameters), 9)
        self.assertEqual(len(limits.parameters), 9)
        by_key = {p.key: p for p in res.parameters}
        self.assertEqual(by_key["Tevp"].current_value, 8.0)
        self.assertEqual(by_key["ambient_temp"].current_value, 31.0)
        self.assertEqual(by_key["pressure_mmhg"].current_value, 756.0)
        for p in res.parameters:
            self.assertIsNone(p.min_permissible)
            self.assertIsNone(p.max_permissible)
            self.assertEqual(p.status, "PENDING")

        val = validate_design_constraints(context=context)
        self.assertFalse(val.available)
        self.assertEqual(val.status_label, PENDING_STATUS_LABEL)
        self.assertIsNone(val.overall_valid)

    def test_filament_design_simulated_materials_and_invalid_length_guard(self) -> None:
        from services.engineering_service import (
            get_equation_results,
            get_filament_design_results,
            get_inner_filament_design,
            update_filament_length,
        )

        context = {
            "inner_filament_material": "copper_c11000",
            "machine_params": {"Tevp": 8.0, "Thot": 45.0, "Tcold": 12.0, "Th_TEC": 50.0},
            "weather_data": {"ambient_temp_c": 30.0, "relative_humidity_pct": 70.0, "dew_point_c": 23.9},
        }
        initial = get_inner_filament_design(context)
        self.assertTrue(initial.available)
        self.assertTrue(initial.is_simulated_material)
        self.assertEqual(initial.material_id, "copper_c11000")
        self.assertEqual(initial.selected_length, initial.recommended_length)
        self.assertEqual(initial.status, "OK")
        self.assertTrue(initial.is_valid_config)
        self.assertGreater(len(initial.equations), 0)

        # Approaching design limits (between min_length and recommended_min)
        warn_res = update_filament_length(0.95, context)
        self.assertEqual(warn_res.status, "WARN")
        self.assertTrue(warn_res.is_valid_config)

        # Outside permissible bounds -> CRITICAL and invalid config blocked
        bad_res = update_filament_length(10.0, context)
        self.assertEqual(bad_res.status, "CRITICAL")
        self.assertFalse(bad_res.is_valid_config)
        self.assertGreater(len(bad_res.warnings), 0)

        # Material switch updates bounds and equations
        ss_context = dict(context, inner_filament_material="stainless_316l")
        ss_res = get_filament_design_results(length=4.30, context=ss_context)
        self.assertEqual(ss_res.material_id, "stainless_316l")
        self.assertEqual(ss_res.status, "OK")
        self.assertAlmostEqual(ss_res.min_length or 0.0, 2.20, places=2)
        eqs = get_equation_results(ss_context)
        self.assertGreater(len(eqs), 0)

    def test_lstm_predictions_pending_without_synthetic_fabrication(self) -> None:
        from services.engineering_service import (
            PENDING_STATUS_LABEL,
            VALID_TIME_RANGES,
            get_lstm_predictions,
            get_shap_explanations,
        )

        self.assertEqual(VALID_TIME_RANGES, ("Hourly", "Daily", "Weekly", "Monthly"))
        res = get_lstm_predictions(time_range="Daily", context={})
        self.assertFalse(res.lstm_predictions_available)
        self.assertEqual(res.status_label, PENDING_STATUS_LABEL)
        self.assertIsNone(res.predicted_df)
        self.assertIsNone(res.metrics)

        shap_res = get_shap_explanations(context={})
        self.assertFalse(shap_res.available)
        self.assertEqual(shap_res.status_label, PENDING_STATUS_LABEL)

    def test_custom_backend_injection_activates_all_contracts(self) -> None:
        from services.engineering_service import (
            BackendSHAPResult,
            ConstraintCheck,
            ConstraintValidationResult,
            DesignParametersResult,
            EngineeringBackendInterface,
            EngineeringBackendStatus,
            EquationDetail,
            FilamentDesignResult,
            LSTMMetrics,
            LSTMPredictionResult,
            ParameterLimitSpec,
            get_design_parameters,
            get_lstm_predictions,
            get_shap_explanations,
            set_active_engineering_backend,
            validate_design_constraints,
        )

        class _MockBackend(EngineeringBackendInterface):
            def get_status(self) -> EngineeringBackendStatus:
                return EngineeringBackendStatus(
                    is_connected=True,
                    status_label="CONNECTED",
                    backend_name="MockTeammateBackend",
                    backend_version="1.0",
                    message="Mock active",
                    capabilities={
                        "operating_limits": True,
                        "inner_filament": True,
                        "equations": True,
                        "lstm": True,
                        "shap": True,
                    },
                )

            def get_design_parameters(self, context=None) -> DesignParametersResult:
                return DesignParametersResult(
                    available=True,
                    status_label="CONNECTED",
                    message="OK",
                    parameters=[
                        ParameterLimitSpec(
                            key="Tevp",
                            label="Evaporator Temperature (Tevp)",
                            category="thermal",
                            unit="°C",
                            current_value=8.0,
                            min_permissible=0.0,
                            max_permissible=25.0,
                            recommended_min=4.0,
                            recommended_max=15.0,
                            status="OK",
                            source_note="Backend",
                        )
                    ],
                )

            def get_operating_limits(self, context=None) -> DesignParametersResult:
                return self.get_design_parameters(context)

            def validate_design_constraints(self, params=None, filament_length=None, context=None) -> ConstraintValidationResult:
                return ConstraintValidationResult(
                    available=True,
                    status_label="CONNECTED",
                    overall_valid=True,
                    checks=[ConstraintCheck("c1", "Thermal Lift", "PASS", "Within safe lift", 38.0, "<= 55 °C")],
                )

            def get_inner_filament_design(self, context=None) -> FilamentDesignResult:
                return self.get_filament_design_results(None, context)

            def update_filament_length(self, length: float, context=None) -> FilamentDesignResult:
                return self.get_filament_design_results(length, context)

            def get_filament_design_results(self, length=None, context=None) -> FilamentDesignResult:
                return FilamentDesignResult(
                    available=True,
                    status_label="CONNECTED",
                    message="Backend filament",
                    material_id="custom",
                    material_name="Custom",
                    material_properties={},
                    selected_length=length or 2.0,
                    min_length=1.0,
                    max_length=5.0,
                    recommended_min=1.5,
                    recommended_max=3.0,
                    recommended_length=2.0,
                    unit="m",
                    step=0.1,
                    status="OK",
                    is_valid_config=True,
                    design_conditions={},
                    predicted_water_l_h=1.42,
                    water_delta_l_h=0.12,
                    constraints=[],
                    equations=[],
                    warnings=[],
                    is_simulated_material=False,
                )

            def get_equation_results(self, context=None) -> List[EquationDetail]:
                return []

            def get_lstm_predictions(self, time_range="Daily", context=None) -> LSTMPredictionResult:
                hist = pd.DataFrame({"timestamp": ["2026-01-01", "2026-01-02"], "water_output": [1.1, 1.3]})
                pred = pd.DataFrame({"timestamp": ["2026-01-03", "2026-01-04"], "predicted_water": [1.4, 1.5]})
                return LSTMPredictionResult(
                    available=True,
                    lstm_predictions_available=True,
                    status_label="LSTM ACTIVE",
                    message=f"Loaded {time_range}",
                    time_range=time_range,
                    historical_df=hist,
                    predicted_df=pred,
                    forecast_start_timestamp="2026-01-03",
                    metrics=LSTMMetrics(mae=0.08, rmse=0.11, r2=0.91, prediction_horizon="48h", model_name="LSTM", target_unit="L/h"),
                )

            def get_shap_explanations(self, context=None) -> BackendSHAPResult:
                return BackendSHAPResult(
                    available=True,
                    status_label="SHAP ACTIVE",
                    message="Active",
                    model_name="LSTM-SHAP",
                    base_value=1.0,
                    feature_names=["relative_humidity", "inner_filament_length"],
                    includes_filament_length=True,
                )

        set_active_engineering_backend(_MockBackend())
        self.assertTrue(get_design_parameters().available)
        self.assertTrue(validate_design_constraints().overall_valid)
        lstm = get_lstm_predictions("Weekly")
        self.assertTrue(lstm.lstm_predictions_available)
        self.assertEqual(lstm.time_range, "Weekly")
        self.assertAlmostEqual(lstm.metrics.r2, 0.91, places=2)
        shap_res = get_shap_explanations()
        self.assertTrue(shap_res.available)
        self.assertTrue(shap_res.includes_filament_length)


class TestSessionStateAndWidgets(unittest.TestCase):
    """Tests for session state preservation, pure widget geometry, SVG, and Plotly charts."""

    def test_session_state_helpers_preserve_existing_keys(self) -> None:
        from utils.session_state import build_engineering_context, update_filament_length_state

        mock_state: Dict[str, Any] = {
            "selected_location": {"name": "Pune, Maharashtra, India", "lat": 18.52, "lon": 73.85},
            "lat": 18.52,
            "lon": 73.85,
            "weather_data": {"ambient_temp_c": 29.0, "relative_humidity_pct": 75.0},
            "machine_params": {"Tevp": 8.0, "Thot": 44.0, "Tcold": 12.0, "Th_TEC": 50.0},
            "target_water_litres": 6.5,
            "recommended_config": {"Tevp": 7.0},
            "ml_prediction": None,
            "inner_filament_material": "copper_c11000",
            "inner_filament_length": None,
        }
        ctx = build_engineering_context(state=mock_state)
        self.assertEqual(ctx["lat"], 18.52)
        self.assertEqual(ctx["target_water_litres"], 6.5)
        self.assertEqual(ctx["machine_params"]["Tevp"], 8.0)

        update_filament_length_state(1.85, material_id="aluminum_6061", state=mock_state)
        self.assertEqual(mock_state["inner_filament_length"], 1.85)
        self.assertEqual(mock_state["inner_filament_material"], "aluminum_6061")
        # Existing keys untouched
        self.assertEqual(mock_state["lat"], 18.52)
        self.assertEqual(mock_state["target_water_litres"], 6.5)

    def test_engineering_widget_geometry_and_svg(self) -> None:
        from components.engineering_widgets import (
            build_inner_filament_schematic_svg,
            compute_filament_visual_geometry,
            compute_range_marker_pct,
            status_color_meta,
        )
        from services.engineering_service import get_filament_design_results

        self.assertEqual(compute_range_marker_pct(5.0, 0.0, 10.0), 50.0)
        self.assertEqual(compute_range_marker_pct(-5.0, 0.0, 10.0), 0.0)
        self.assertEqual(compute_range_marker_pct(15.0, 0.0, 10.0), 100.0)
        self.assertIsNone(compute_range_marker_pct(5.0, None, 10.0))

        self.assertEqual(status_color_meta("OK")["hex"], "#1b6e44")
        self.assertEqual(status_color_meta("WARN")["hex"], "#9a5404")
        self.assertEqual(status_color_meta("CRITICAL")["hex"], "#a81e22")

        geom_pending = compute_filament_visual_geometry(None, None, None, None, "PENDING")
        self.assertTrue(geom_pending["is_placeholder"])

        geom_ok = compute_filament_visual_geometry(1.60, 0.80, 3.20, 1.60, "OK")
        self.assertFalse(geom_ok["is_placeholder"])
        self.assertGreater(geom_ok["coil_turns"], 4)

        res = get_filament_design_results(1.60, {"inner_filament_material": "copper_c11000"})
        svg = build_inner_filament_schematic_svg(res)
        self.assertIn("<svg", svg)
        self.assertIn("Min", svg)
        self.assertIn("Rec", svg)
        self.assertIn("Selected", svg)

    def test_new_plotly_charts_render_cleanly(self) -> None:
        from components.charts import (
            plot_lstm_water_production,
            plot_shap_impact_ranking,
            plot_temporal_environment,
            plot_temporal_machine_params,
        )
        from services.engineering_service import LSTMMetrics, LSTMPredictionResult

        hist = pd.DataFrame({
            "timestamp": ["2026-01-01", "2026-01-02"],
            "water_output": [1.0, 1.2],
            "ambient_temp": [28.0, 30.0],
            "relative_humidity": [65.0, 72.0],
            "Tevp": [10.0, 9.5],
            "Thot": [45.0, 46.0],
            "Tcold": [14.0, 13.5],
            "Th_TEC": [52.0, 53.0],
        })
        pred = pd.DataFrame({"timestamp": ["2026-01-03"], "predicted_water": [1.35]})
        lstm_res = LSTMPredictionResult(
            available=True,
            lstm_predictions_available=True,
            status_label="LSTM ACTIVE",
            message="OK",
            time_range="Daily",
            historical_df=hist,
            predicted_df=pred,
            forecast_start_timestamp="2026-01-03",
            metrics=LSTMMetrics(0.05, 0.08, 0.92, "24h", "LSTM", "L/h"),
        )
        fig_lstm = plot_lstm_water_production(lstm_res)
        self.assertGreaterEqual(len(fig_lstm.data), 2)

        fig_env = plot_temporal_environment(hist, "Daily")
        self.assertEqual(len(fig_env.data), 2)

        fig_mach = plot_temporal_machine_params(hist, "Daily")
        self.assertEqual(len(fig_mach.data), 4)

        local_df = pd.DataFrame({
            "label": ["Humidity", "Tevp"],
            "local_shap": [0.25, -0.10],
        })
        fig_shap = plot_shap_impact_ranking(local_df)
        self.assertEqual(len(fig_shap.data), 1)


if __name__ == "__main__":
    unittest.main()
