"""Main entry point for the Atmospheric Water Generator (AWG) Digital Twin."""

import streamlit as st

from components.ui_chrome import inject_global_styles
from data.preprocessing import derive_knob_bounds_from_dataset, load_and_clean_dataset
from utils.session_state import init_session_state


st.set_page_config(
    page_title="AWG Digital Twin",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Loading AWG reference dataset...")
def get_cached_dataset():
    """Load and audit AWG_Dataset_clean.csv once per server session."""
    return load_and_clean_dataset()


def bootstrap_app() -> None:
    """Initialize state, styles, and dataset-derived parameter bounds."""
    init_session_state()
    inject_global_styles()

    dataset_result = get_cached_dataset()
    st.session_state["dataset_result"] = dataset_result

    if not st.session_state.get("machine_bounds_initialized", False):
        bounds = derive_knob_bounds_from_dataset(dataset_result)
        st.session_state["machine_bounds"] = bounds
        st.session_state["machine_params"] = {
            k: float(bounds[k]["default"]) for k in ("Tevp", "Thot", "Tcold", "Th_TEC")
        }
        st.session_state["machine_bounds_initialized"] = True


bootstrap_app()

pg = st.navigation(
    [
        st.Page("pages/1_AWG_Digital_Twin.py", title="AWG Digital Twin", default=True),
        st.Page("pages/2_Regional_Intelligence.py", title="Reverse AWG Optimization"),
        st.Page("pages/3_Model_Trustworthiness.py", title="Trustworthiness & Explainability"),
        st.Page("pages/4_Engineering_Design.py", title="Engineering Design & Operations"),
    ],
    position="sidebar",
)

pg.run()
