# TDD & E2E Evidence Report — Engineering Design & Operations (Page 4) + Unified SHAP (Page 3)

## 1. Source Plan & Branch
- **Branch:** `engineering_design_operations`
- **Source Plan:** `C:\Users\danie\.gemini\antigravity\brain\640e1fd9-0fa2-435b-a200-ec61506a28b1\implementation_plan.md` (Option A — 4 pages, light architectural + dark-navy theme preserved, horizontal slider for Inner Filament Length Control, 5 simulated filament materials).
- **Checkpoints:**
  - RED commit: `e1d22d8` (`test: add failing TDD unit and Streamlit E2E tests for Page 4 engineering design and unified SHAP`)
  - GREEN commit: `8eafc83` (`feat: add Page 4 Engineering Design & Operations, 5 simulated filament materials, LSTM service, and unified Page 3 SHAP`)

## 2. User Journeys Covered
1. **Pending Backend Safety:** Page 4 displays live operating values from Pages 1–2 alongside `ENGINEERING BACKEND INTEGRATION PENDING` banners for unintegrated physical limits, constraint checks, LSTM predictions/metrics, and backend SHAP values (zero fabricated numbers).
2. **Design Limits & Constraint Validation:** `services/engineering_service.py` defines `EngineeringBackendInterface`, `classify_parameter_status`, and `validate_design_constraints` across all 9 parameters (`Tevp`, `Thot`, `Tcold`, `Th_TEC`, `ambient_temp`, `relative_humidity`, `solar_radiation`, `wind_speed`, `pressure_mmhg`).
3. **Interactive Inner Filament Control:** Users switch across 5 distinct simulated materials (`copper_c11000`, `aluminum_6061`, `stainless_316l`, `brass_c26000`, `titanium_gr2`), adjust length via the horizontal slider, see dynamic 2D cutaway SVG updates, equation details, and invalid-length blocking (`is_valid_config=False`, `status="CRITICAL"`).
4. **LSTM Temporal Analysis:** Users switch `Hourly | Daily | Weekly | Monthly`; real historical trends from `AWG_Dataset_clean.csv` plot cleanly while LSTM forecasts and `MAE / RMSE / R²` remain explicitly pending until `models/artifacts/lstm_predictions.csv` & `lstm_metadata.json` are supplied.
5. **Unified Explainability (SHAP):** All SHAP explainability lives in Page 3 Tab 2 (`Model Interpretability — SHAP Analysis`) combining live XGBoost SHAP (`models/explainability.py`) and the pending teammate Engineering/LSTM SHAP slot; Page 2 duplicate Section 6 was replaced with a cross-page link.
6. **Cross-Page Session Persistence:** Additive keys in `utils/session_state.py` never reset or clobber existing keys (`selected_location`, `weather_data`, `machine_params`, `target_water_litres`, `recommended_config`, `ml_prediction`).

## 3. RED → GREEN Execution Summary
- **RED Gate (`python -m unittest discover -s tests -p "test_e*.py" -v`):** Failed as expected with `ImportError` / missing modules (`services.engineering_service`, `components.engineering_widgets`, `plot_lstm_water_production`, `build_engineering_context`, `pages/4_Engineering_Design.py`) — `Ran 11 tests` (10 errors, 1 failure).
- **GREEN Gate (`python -m coverage run -m unittest discover -s tests -p "test_*.py" -v`):** **16 / 16 tests PASSED** in `24.501s` (`5` existing tests in `tests/test_trustworthiness.py` + `8` unit/contract/chart tests in `tests/test_engineering_design.py` + `2` Streamlit `AppTest` E2E tests in `tests/test_e2e_streamlit.py`... wait: `6` in `TestEngineeringServiceContract` + `3` in `TestSessionStateAndWidgets` + `2` in `TestStreamlitPagesE2E` + `5` in `TestModelTrustworthiness` = `16` total).

## 4. Test Specification

| # | What Is Guaranteed | Test Target | Type | Result | Evidence |
|---|---|---|---|---|---|
| 1 | 5 distinct simulated filament materials with valid ordered bounds | `tests/test_engineering_design.py:test_five_simulated_materials_distinct_properties` | unit | PASS | `unittest discover` |
| 2 | Green/Yellow/Red/Pending status classification at exact boundaries | `tests/test_engineering_design.py:test_classify_parameter_status_boundaries` | unit | PASS | `unittest discover` |
| 3 | Pending backend passes live values without fabricating physical limits | `tests/test_engineering_design.py:test_default_design_parameters_pending_with_live_passthrough` | unit | PASS | `unittest discover` |
| 4 | Filament length updates, material switching, & invalid-length blocking | `tests/test_engineering_design.py:test_filament_design_simulated_materials_and_invalid_length_guard` | unit | PASS | `unittest discover` |
| 5 | LSTM & backend SHAP return explicit pending states without synthetic data | `tests/test_engineering_design.py:test_lstm_predictions_pending_without_synthetic_fabrication` | unit | PASS | `unittest discover` |
| 6 | Swappable `EngineeringBackendInterface` activates all 9 limits, LSTM, & SHAP | `tests/test_engineering_design.py:test_custom_backend_injection_activates_all_contracts` | integration | PASS | `unittest discover` |
| 7 | Additive session state helpers preserve all existing Digital Twin keys | `tests/test_engineering_design.py:test_session_state_helpers_preserve_existing_keys` | unit | PASS | `unittest discover` |
| 8 | Range marker clamping, filament geometry, and 2D SVG callouts | `tests/test_engineering_design.py:test_engineering_widget_geometry_and_svg` | unit | PASS | `unittest discover` |
| 9 | LSTM water/env/machine & SHAP impact ranking Plotly figures | `tests/test_engineering_design.py:test_new_plotly_charts_render_cleanly` | unit | PASS | `unittest discover` |
| 10 | Page 4 renders, slider updates `inner_filament_length`, & material selector switches | `tests/test_e2e_streamlit.py:test_page4_engineering_design_renders_and_updates_filament_control` | E2E (`AppTest`) | PASS | `unittest discover` |
| 11 | Page 3 renders unified Trustworthiness & SHAP Analysis tabs without error | `tests/test_e2e_streamlit.py:test_page3_trustworthiness_and_unified_shap_tabs` | E2E (`AppTest`) | PASS | `unittest discover` |
| 12 | All 5 existing Page 3 trustworthiness & SRP diagnostics tests remain green | `tests/test_trustworthiness.py` | unit/integration | PASS | `unittest discover` |

## 5. Coverage & Live Browser E2E Verification
- **Coverage (`python -m coverage report -m services/engineering_service.py components/engineering_widgets.py utils/session_state.py`):**
  - `services/engineering_service.py`: **87%** (352 stmts, 45 miss)
  - `components/engineering_widgets.py`: **79%** (242 stmts, 51 miss — uncovered lines are Streamlit UI render branches verified via live browser E2E)
  - `utils/session_state.py`: **43%** (existing Streamlit-only init/setters; additive helpers covered)
  - **Combined Total:** **82%** (629 stmts, 116 miss)
- **Live Browser E2E (`http://localhost:8501`):**
  - Verified all 4 sidebar pages load with zero Streamlit exceptions (`stException` = 0) and preserved light-architectural + dark-navy masthead styling.
  - Verified Page 2 links to Page 3 instead of duplicating SHAP.
  - Verified Page 3 displays both `Thermodynamic & Physics Validation` and `Model Interpretability — SHAP Analysis` tabs (live XGBoost SHAP + pending Engineering/LSTM slot).
  - Verified Page 4 displays `ENGINEERING BACKEND INTEGRATION PENDING` for unintegrated design limits and LSTM forecasts, switches simulated materials (`Copper C11000` → `Stainless Steel 316L`), updates the dynamic 2D SVG & readout on slider move (`4.35 m`), and switches temporal granularity (`Weekly`).
