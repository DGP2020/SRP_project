"""Headless Streamlit AppTest E2E tests for Page 3 (Unified SHAP) and Page 4 (Engineering Design)."""

import unittest

from streamlit.testing.v1 import AppTest


def _seed_offline_state(at: AppTest) -> None:
    """Pre-seed session state so AppTest runs fast and deterministic without live API calls."""
    at.session_state["weather_status"] = "CONNECTED"
    at.session_state["weather_data"] = {
        "ambient_temp_c": 30.0,
        "relative_humidity_pct": 72.0,
        "wind_speed_ms": 2.1,
        "pressure_hpa": 1008.0,
        "pressure_mmhg": 756.0,
        "solar_radiation_wm2": 480.0,
        "dew_point_c": 24.4,
        "weather_description": "Partly Cloudy",
        "observation_time": "2026-12-28 12:00",
        "data_source": "TEST_SEED",
    }
    at.session_state["koppen_data"] = {
        "available": True,
        "code": "Aw",
        "name": "Tropical savanna",
        "description": "Test seeded climate",
    }
    at.session_state["selected_location"] = {
        "name": "Nagpur, Maharashtra, India",
        "lat": 21.1458,
        "lon": 79.0882,
        "admin1": "Maharashtra",
        "country": "India",
    }
    at.session_state["lat"] = 21.1458
    at.session_state["lon"] = 79.0882
    at.session_state["machine_params"] = {
        "Tevp": 22.0,
        "Thot": 60.0,
        "Tcold": 27.0,
        "Th_TEC": 58.0,
    }
    at.session_state["machine_bounds"] = {
        "Tevp": {"min": -10.0, "max": 25.0, "default": 6.0, "step": 0.5},
        "Thot": {"min": 20.0, "max": 75.0, "default": 42.0, "step": 0.5},
        "Tcold": {"min": -5.0, "max": 28.0, "default": 10.0, "step": 0.5},
        "Th_TEC": {"min": 25.0, "max": 85.0, "default": 48.0, "step": 0.5},
    }
    at.session_state["thermo_specs"] = {
        "air_mass_flow_kg_s": None,
        "volumetric_airflow_m3_h": 195.39,
        "cooling_capacity_kw": None,
        "system_efficiency": 0.35,
        "operation_hours": 1.0,
    }
    at.session_state["agreement_thresholds"] = {
        "high_pct": 15.0,
        "moderate_pct": 35.0,
        "zero_abs_tol": 0.05,
    }
    at.session_state["comparison_scenarios"] = []


class TestStreamlitPagesE2E(unittest.TestCase):
    """AppTest end-to-end checks for Page 3 unified SHAP and Page 4 Engineering Design."""

    def test_page4_engineering_design_renders_and_updates_filament_control(self) -> None:
        at = AppTest.from_file("pages/4_Engineering_Design.py", default_timeout=30)
        _seed_offline_state(at)
        at.run()
        self.assertFalse(at.exception, f"Page 4 raised exception: {at.exception}")

        all_markdown = "\n".join(m.value for m in at.markdown)
        self.assertIn("DESIGN CONSTRAINT VALIDATION", all_markdown)
        self.assertIn("INNER FILAMENT DESIGN", all_markdown)
        self.assertIn("ENGINEERING EQUATION DETAILS", all_markdown)
        self.assertIn("TEMPORAL WATER PRODUCTION ANALYSIS", all_markdown)
        self.assertIn("ENGINEERING BACKEND INTEGRATION PENDING", all_markdown)

        # Verify horizontal slider for Inner Filament Length Control exists and updates state
        self.assertGreater(len(at.slider), 0)
        filament_slider = at.slider[0]
        filament_slider.set_value(2.0).run()
        self.assertFalse(at.exception)
        self.assertAlmostEqual(float(at.session_state["inner_filament_length"]), 2.0, places=2)

        # Verify material selectbox switches between simulated materials
        mat_selectors = [sb for sb in at.selectbox if "Material" in (sb.label or "")]
        self.assertGreater(len(mat_selectors), 0)
        mat_selectors[0].set_value("stainless_316l").run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["inner_filament_material"], "stainless_316l")

    def test_page3_trustworthiness_and_unified_shap_tabs(self) -> None:
        at = AppTest.from_file("pages/3_Model_Trustworthiness.py", default_timeout=45)
        _seed_offline_state(at)
        at.run()
        self.assertFalse(at.exception, f"Page 3 raised exception: {at.exception}")
        all_markdown = "\n".join(m.value for m in at.markdown)
        self.assertIn("MODEL INTERPRETABILITY", all_markdown)


if __name__ == "__main__":
    unittest.main()
