from importlib import import_module

import streamlit as st

from utils.styling import page_footer, setup_page


SECTIONS = {
    "Overview": "overview",
    "Dataset Explorer": "dataset_explorer",
    "BPSO Optimisation": "bpso_optimisation",
    "Sensitivity Analysis": "sensitivity_analysis",
    "Model Performance": "model_performance",
    "Feature Analysis": "feature_analysis",
    "Prediction Lab": "prediction_lab",
}


def main():
    setup_page("Dashboard")
    tabs = st.tabs(list(SECTIONS), key="dashboard_navigation", on_change="rerun")

    for tab, module_name in zip(tabs, SECTIONS.values()):
        if tab.open:
            # Detach inactive controls from Streamlit's end-of-run widget cleanup.
            inactive = tuple(name + "_" for name in SECTIONS.values() if name != module_name)
            for key in list(st.session_state):
                if key.startswith(inactive):
                    st.session_state[key] = st.session_state[key]

            with tab:
                import_module(f"sections.{module_name}").render()
            break

    page_footer()


if __name__ == "__main__":
    main()
