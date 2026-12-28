import streamlit as st
import plotly.express as px

from utils.data_loader import (
    load_results,
    load_model_metadata,
    load_experiment_settings,
    METHODS
)

from utils.styling import (
    page_header,
    style_chart,
    METHOD_COLORS
)


def render():
    page_header(
        "FeatureOpt AI",
        "Binary Particle Swarm Optimisation for "
        "Feature Selection in Machine Learning Classification",
        "01 / Project Overview"
    )


    # ==========================================
    # 2. LOAD EXPERIMENTAL RESULTS
    # ==========================================

    results = load_results(
        "final_classification_summary.csv"
    )

    runs = load_results(
        "final_experiment_runs.csv"
    )

    metadata = load_model_metadata()

    settings = load_experiment_settings()

    tuned = results[
        results["Method"] == "Tuned BPSO"
    ]


    # ==========================================
    # 3. KEY PERFORMANCE INDICATORS
    # ==========================================

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Experimental Runs",
        len(runs)
    )

    col2.metric(
        "Datasets",
        results["Dataset"].nunique()
    )

    col3.metric(
        "Trained Models",
        len(metadata)
    )

    col4.metric(
        "Tuned Feature Reduction",
        f"{tuned['Feature Reduction (%)'].mean():.2f}%"
    )

    st.divider()


    # ==========================================
    # 4. PROJECT INTRODUCTION
    # ==========================================

    st.header("Project Overview")

    left, right = st.columns([3, 2])

    with left:

        st.subheader("The Problem")

        st.write(
            "Machine learning datasets may contain "
            "irrelevant or redundant features that "
            "increase computational complexity and "
            "affect classification performance."
        )

        st.subheader("Proposed Solution")

        st.write(
            "FeatureOpt AI applies Binary Particle "
            "Swarm Optimisation (BPSO) to identify "
            "compact feature subsets while balancing "
            "classification accuracy and feature reduction."
        )

    with right:

        st.subheader("Project Objectives")

        st.markdown("""
        - Implement BPSO for feature subset selection.
        - Evaluate the influence of BPSO parameters.
        - Compare BPSO with conventional feature selection.
        - Assess classification performance and feature reduction.
        """)

    st.divider()


    # ==========================================
    # 5. EXPERIMENTAL METHODOLOGY
    # ==========================================

    st.header("Experimental Methodology")

    steps = [
        (
            "01",
            "Dataset Preparation",
            "Data cleaning, preprocessing and "
            "train-test splitting."
        ),
        (
            "02",
            "Feature Selection",
            "All Features, SelectKBest, "
            "Baseline BPSO and Tuned BPSO."
        ),
        (
            "03",
            "Optimisation",
            "Binary particle representation, "
            "fitness evaluation and parameter sensitivity."
        ),
        (
            "04",
            "Classification",
            "K-Nearest Neighbours with "
            "k = 5 and Euclidean distance."
        ),
        (
            "05",
            "Evaluation",
            "Accuracy, precision, recall, F1-score, "
            "feature reduction and stability."
        )
    ]

    columns = st.columns(5)

    for col, (number, title, description) in zip(
        columns, steps
    ):

        with col:

            with st.container(border=True):

                st.markdown(f"### {number}")
                st.markdown(f"**{title}**")
                st.caption(description)


    st.subheader("Optimisation Objective")

    st.latex(
        r"f(S)=0.9(1-A_{CV})+0.1\frac{|S|}{N}"
    )

    st.caption(
        "Minimise classification error and the "
        "proportion of selected features."
    )

    st.markdown("""
    - **A(CV):** Mean training cross-validation accuracy.
    - **|S|:** Number of selected features.
    - **N:** Total number of original features.
    - **Constraint:** At least one feature must be selected.
    """)

    st.divider()


    # ==========================================
    # 6. PERFORMANCE COMPARISON
    # ==========================================

    st.header("Experimental Results")

    dataset = st.selectbox(
        "Select Dataset",
        results["Dataset"].unique(),
        key="overview_dataset"
    )

    filtered = results[
        results["Dataset"] == dataset
    ].copy()

    left, right = st.columns(2)


    # Classification accuracy
    with left:

        st.subheader("Classification Accuracy")

        fig_accuracy = px.bar(
            filtered,
            x="Method",
            y="Accuracy (%)",
            color="Method",
            color_discrete_map=METHOD_COLORS,
            category_orders={"Method": METHODS},
            text="Accuracy (%)"
        )

        fig_accuracy.update_traces(
            texttemplate="%{text:.2f}%",
            textposition="outside"
        )

        fig_accuracy.update_layout(
            showlegend=False,
            xaxis_title=None,
            yaxis_title="Test Accuracy (%)",
            yaxis_range=[0, 110]
        )

        st.plotly_chart(
            style_chart(fig_accuracy),
            width="stretch"
        )


    # Selected features
    with right:

        st.subheader("Selected Features")

        fig_features = px.bar(
            filtered,
            x="Method",
            y="Selected Features",
            color="Method",
            color_discrete_map=METHOD_COLORS,
            category_orders={"Method": METHODS},
            text="Selected Features"
        )

        fig_features.update_traces(
            textposition="outside"
        )

        fig_features.update_layout(
            showlegend=False,
            xaxis_title=None,
            yaxis_title="Number of Features",
            yaxis_range=[0, 35]
        )

        st.plotly_chart(
            style_chart(fig_features),
            width="stretch"
        )


    # ==========================================
    # 7. CLASSIFICATION RESULTS TABLE
    # ==========================================

    st.subheader("Classification Results")

    st.dataframe(
        filtered.drop(columns=["Dataset"]).round(2),
        width="stretch",
        hide_index=True
    )

    st.divider()


    # ==========================================
    # 8. KEY EXPERIMENTAL FINDINGS
    # ==========================================

    st.header("Key Findings")

    for dataset_name in results["Dataset"].unique():

        subset = results[
            results["Dataset"] == dataset_name
        ]

        all_features = subset[
            subset["Method"] == "All Features"
        ].iloc[0]

        tuned_model = subset[
            subset["Method"] == "Tuned BPSO"
        ].iloc[0]

        accuracy_change = (
            tuned_model["Accuracy (%)"]
            - all_features["Accuracy (%)"]
        )

        with st.container(border=True):

            st.subheader(dataset_name)

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Selected Features",
                f"{int(tuned_model['Selected Features'])} / "
                f"{int(all_features['Selected Features'])}"
            )

            c2.metric(
                "Feature Reduction",
                f"{tuned_model['Feature Reduction (%)']:.2f}%"
            )

            c3.metric(
                "Tuned BPSO Accuracy",
                f"{tuned_model['Accuracy (%)']:.2f}%",
                delta=f"{accuracy_change:+.2f} pp",
                delta_color="off"
            )

            st.write(
                "Tuned BPSO achieved substantial feature "
                "reduction while retaining relatively high "
                "classification accuracy."
            )


    st.info(
        "The optimisation objective balances classification "
        "accuracy and feature reduction. Therefore, the "
        "smallest feature subset does not necessarily "
        "produce the highest test accuracy."
    )


    # ==========================================
    # 9. APPLICATION SCOPE
    # ==========================================

    st.header("Application Scope")

    st.write(
        "This dashboard presents the results of 80 "
        "completed BPSO experimental runs and supports "
        "interactive classification using eight "
        "pre-trained machine learning pipelines."
    )

    st.caption(
        "This application is an academic demonstration. "
        "It is not intended for clinical diagnosis or "
        "production cybersecurity decisions."
    )
