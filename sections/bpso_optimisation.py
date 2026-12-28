import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from utils.data_loader import (
    load_results,
    load_pickle_results,
    load_model_metadata,
    get_model_id,
    DATASET_NAMES
)

from utils.styling import (
    page_header,
    style_chart,
    COLORS,
    METHOD_COLORS
)


def render():
    page_header(
        "BPSO Optimisation",
        "Explore the optimisation mechanism, fitness "
        "function and experimental convergence behaviour.",
        "03 / BPSO Optimisation"
    )


    # ==========================================
    # 2. LOAD RESULTS
    # ==========================================

    runs = load_pickle_results(
        "final_experiment_runs.pkl"
    )

    summary = load_results(
        "final_optimisation_summary.csv"
    )

    improvement = load_results(
        "final_improvement_summary.csv"
    )

    metadata = load_model_metadata()

    dataset = st.selectbox(
        "Select Dataset",
        list(DATASET_NAMES.keys()),
        key="bpso_optimisation_dataset"
    )

    dataset_runs = runs[
        runs["Dataset"] == dataset
    ].copy()

    dataset_summary = summary[
        summary["Dataset"] == dataset
    ].copy()

    comparison = dataset_summary[
        dataset_summary["Configuration"].isin(
            ["BASE", "TUNED"]
        )
    ]

    baseline = comparison[
        comparison["Configuration"] == "BASE"
    ].iloc[0]

    tuned = comparison[
        comparison["Configuration"] == "TUNED"
    ].iloc[0]

    gain = improvement[
        improvement["Dataset"] == dataset
    ].iloc[0]


    # ==========================================
    # 3. OPTIMISATION OVERVIEW
    # ==========================================

    st.header("Optimisation Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Experimental Runs",
        len(dataset_runs)
    )

    c2.metric(
        "Tuned Mean Fitness",
        f"{tuned['Mean_Fitness']:.5f}"
    )

    c3.metric(
        "Fitness Improvement",
        f"{gain['Fitness Improvement (%)']:.2f}%"
    )

    c4.metric(
        "Mean Feature Reduction",
        f"{tuned['Mean_Feature_Reduction']:.2f}%"
    )

    st.caption(
        "Mean values are calculated across five "
        "independent runs per configuration."
    )

    st.divider()


    # ==========================================
    # 4. SOLUTION REPRESENTATION
    # ==========================================

    st.header("Binary Solution Representation")

    st.write(
        "Each particle represents a candidate feature "
        "subset using a binary vector of length 30."
    )

    st.latex(
        r"X_i=(x_{i1},x_{i2},\ldots,x_{iN}),"
        r"\quad x_{ij}\in\{0,1\}"
    )

    st.markdown("""
    - **1:** Feature is selected.
    - **0:** Feature is excluded.
    - **Constraint:** At least one feature must be selected.
    """)

    model_id = get_model_id(
        dataset,
        "Tuned BPSO"
    )

    selected = metadata[model_id]["selected_features"]

    experimental_features = metadata[
        get_model_id(dataset, "All Features")
    ]["input_features"]

    mask = [
        int(feature in selected)
        for feature in experimental_features
    ]

    st.subheader("Final Tuned BPSO Particle")

    fig_particle = go.Figure(
        data=go.Heatmap(
            z=[mask],
            x=list(range(1, len(mask) + 1)),
            y=["Particle"],
            text=[mask],
            texttemplate="%{text}",
            customdata=[experimental_features],
            colorscale=[
                [0, "#334155"],
                [1, "#2DD4BF"]
            ],
            zmin=0,
            zmax=1,
            showscale=False,
            xgap=3,
            hovertemplate=(
                "Feature: %{customdata}<br>"
                "Position: %{x}<br>"
                "Selected: %{z}<extra></extra>"
            )
        )
    )

    fig_particle.update_layout(
        xaxis_title="Feature Position",
        yaxis_title=None
    )

    fig_particle.update_xaxes(
        dtick=1
    )

    st.plotly_chart(
        style_chart(fig_particle, 200),
        width="stretch"
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Original Features",
        len(mask)
    )

    c2.metric(
        "Selected Features",
        sum(mask)
    )

    c3.metric(
        "Excluded Features",
        len(mask) - sum(mask)
    )

    st.write(
        "**Selected features:**",
        ", ".join(selected)
    )

    st.divider()


    # ==========================================
    # 5. FITNESS FUNCTION
    # ==========================================

    st.header("Objective and Fitness Function")

    st.write(
        "BPSO minimises a weighted combination "
        "of classification error and the proportion "
        "of selected features."
    )

    st.latex(
        r"\min f(S)=\alpha(1-A_{CV})"
        r"+\beta\frac{|S|}{N}"
    )

    left, right = st.columns(2)

    with left:

        with st.container(border=True):

            st.subheader("Classification Error")

            st.latex(r"\alpha=0.9")

            st.write(
                "Prioritises predictive performance "
                "using mean training cross-validation "
                "accuracy."
            )

    with right:

        with st.container(border=True):

            st.subheader("Feature Subset Size")

            st.latex(r"\beta=0.1")

            st.write(
                "Encourages compact feature subsets "
                "by penalising the proportion of "
                "selected features."
            )

    st.subheader("Interactive Fitness Calculator")

    accuracy = st.slider(
        "Cross-validation Accuracy (%)",
        min_value=0.0,
        max_value=100.0,
        value=95.0,
        step=0.1,
        key="bpso_optimisation_accuracy"
    )

    feature_count = st.slider(
        "Number of Selected Features",
        min_value=1,
        max_value=len(mask),
        value=sum(mask),
        key=f"bpso_optimisation_feature_count_{dataset}"
    )

    error_component = (
        0.9 * (1 - accuracy / 100)
    )

    size_component = (
        0.1 * feature_count / len(mask)
    )

    fitness = error_component + size_component

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Weighted Error",
        f"{error_component:.5f}"
    )

    c2.metric(
        "Weighted Feature Cost",
        f"{size_component:.5f}"
    )

    c3.metric(
        "Fitness Value",
        f"{fitness:.5f}"
    )

    st.caption(
        "Lower fitness is better. This calculator "
        "illustrates the objective function and does "
        "not execute BPSO or train a classifier."
    )

    st.divider()


    # ==========================================
    # 6. ALGORITHM WORKFLOW
    # ==========================================

    st.header("BPSO Algorithm Workflow")

    st.graphviz_chart("""
    digraph BPSO {

        graph [
            bgcolor="transparent",
            rankdir=TB
        ]

        node [
            shape=box,
            style="rounded,filled",
            fillcolor="#1E293B",
            color="#334155",
            fontcolor="#F8FAFC",
            fontname="Arial"
        ]

        edge [
            color="#94A3B8",
            fontcolor="#F8FAFC"
        ]

        Start [
            label="Start",
            shape=oval,
            fillcolor="#0F766E"
        ]

        Init [
            label="Initialise binary particles and velocities"
        ]

        Repair [
            label="Repair empty feature subsets"
        ]

        Fitness [
            label="Evaluate fitness using KNN cross-validation"
        ]

        Best [
            label="Update personal best and global best"
        ]

        Stop [
            label="Maximum iterations reached?",
            shape=diamond
        ]

        Velocity [
            label="Update and clip particle velocities"
        ]

        Sigmoid [
            label="Apply sigmoid transfer function"
        ]

        Position [
            label="Update binary particle positions"
        ]

        Output [
            label="Return best feature subset",
            fillcolor="#0F766E"
        ]

        Start -> Init -> Repair -> Fitness -> Best -> Stop

        Stop -> Output [label="Yes"]

        Stop -> Velocity [label="No"]

        Velocity -> Sigmoid -> Position -> Repair
    }
    """)

    st.subheader("Velocity Update")

    st.latex(
        r"v_{ij}^{t+1}=wv_{ij}^{t}"
        r"+c_1r_1(p_{ij}-x_{ij}^{t})"
        r"+c_2r_2(g_j-x_{ij}^{t})"
    )

    st.subheader("Sigmoid Transfer Function")

    st.latex(
        r"\sigma(v)=\frac{1}{1+e^{-v}}"
    )

    velocity = np.linspace(-6, 6, 200)

    probability = 1 / (
        1 + np.exp(-velocity)
    )

    fig_sigmoid = go.Figure()

    fig_sigmoid.add_trace(
        go.Scatter(
            x=velocity,
            y=probability,
            mode="lines",
            line=dict(
                color=COLORS["primary"],
                width=3
            )
        )
    )

    fig_sigmoid.update_layout(
        xaxis_title="Particle Velocity",
        yaxis_title="Selection Probability"
    )

    st.plotly_chart(
        style_chart(fig_sigmoid, 350),
        width="stretch"
    )

    st.latex(
        r"x_{ij}^{t+1}="
        r"\begin{cases}"
        r"1,&u<\sigma(v_{ij}^{t+1})\\"
        r"0,&\text{otherwise}"
        r"\end{cases}"
    )

    st.caption(
        "u is a uniformly sampled random number "
        "between zero and one."
    )

    st.divider()


    # ==========================================
    # 7. PARAMETER CONFIGURATION
    # ==========================================

    st.header("Baseline vs Tuned Configuration")

    parameters = pd.DataFrame({
        "Parameter": [
            "Swarm Size",
            "Maximum Iterations",
            "Inertia Weight",
            "Cognitive Coefficient",
            "Social Coefficient",
            "Velocity Bounds",
            "Independent Runs"
        ],
        "Baseline BPSO": [
            "30",
            "50",
            "0.7",
            "1.5",
            "1.5",
            "[-6, 6]",
            "5"
        ],
        "Tuned BPSO": [
            "30",
            "100",
            "0.9",
            "1.5",
            "1.5",
            "[-6, 6]",
            "5"
        ]
    })

    st.dataframe(
        parameters,
        hide_index=True,
        width="stretch"
    )

    st.caption(
        "The tuned configuration was selected based "
        "on training cross-validation fitness, "
        "not held-out test accuracy."
    )

    st.divider()


    # ==========================================
    # 8. CONVERGENCE ANALYSIS
    # ==========================================

    st.header("Convergence Analysis")

    mode = st.radio(
        "Convergence View",
        ["Mean Convergence", "Individual Runs"],
        horizontal=True,
        key="bpso_optimisation_mode"
    )

    fig_convergence = go.Figure()

    for config, method in [
        ("BASE", "Baseline BPSO"),
        ("TUNED", "Tuned BPSO")
    ]:

        config_runs = dataset_runs[
            dataset_runs["Configuration"] == config
        ]

        color = METHOD_COLORS[method]

        if mode == "Mean Convergence":

            histories = np.array([
                np.asarray(history, dtype=float)
                for history in config_runs["Convergence"]
            ])

            mean_history = histories.mean(axis=0)

            fig_convergence.add_trace(
                go.Scatter(
                    x=np.arange(len(mean_history)),
                    y=mean_history,
                    mode="lines",
                    name=method,
                    line=dict(
                        color=color,
                        width=3
                    )
                )
            )

        else:

            for _, run in config_runs.iterrows():

                history = np.asarray(
                    run["Convergence"],
                    dtype=float
                )

                fig_convergence.add_trace(
                    go.Scatter(
                        x=np.arange(len(history)),
                        y=history,
                        mode="lines",
                        name=(
                            f"{method} — "
                            f"Seed {int(run['Seed'])}"
                        ),
                        line=dict(
                            color=color,
                            width=2
                        ),
                        opacity=0.7
                    )
                )

    fig_convergence.update_layout(
        xaxis_title="Iteration",
        yaxis_title="Best Fitness"
    )

    st.plotly_chart(
        style_chart(fig_convergence, 450),
        width="stretch"
    )

    st.caption(
        "Convergence histories are loaded from "
        "completed experiments. No optimisation "
        "is executed by this chart."
    )

    st.divider()


    # ==========================================
    # 9. OPTIMISATION PERFORMANCE
    # ==========================================

    st.header("Optimisation Performance")

    metrics = pd.DataFrame({
        "Metric": [
            "Best Fitness",
            "Mean Fitness",
            "Fitness Standard Deviation",
            "Mean CV Accuracy (%)",
            "Mean Selected Features",
            "Mean Feature Reduction (%)",
            "Mean Runtime (s)",
            "Mean Jaccard Similarity"
        ],
        "Baseline BPSO": [
            baseline["Best_Fitness"],
            baseline["Mean_Fitness"],
            baseline["Fitness_Std"],
            baseline["Mean_CV_Accuracy"] * 100,
            baseline["Mean_Selected_Features"],
            baseline["Mean_Feature_Reduction"],
            baseline["Mean_Runtime"],
            baseline["Mean_Jaccard"]
        ],
        "Tuned BPSO": [
            tuned["Best_Fitness"],
            tuned["Mean_Fitness"],
            tuned["Fitness_Std"],
            tuned["Mean_CV_Accuracy"] * 100,
            tuned["Mean_Selected_Features"],
            tuned["Mean_Feature_Reduction"],
            tuned["Mean_Runtime"],
            tuned["Mean_Jaccard"]
        ]
    })

    st.dataframe(
        metrics.round(5),
        hide_index=True,
        width="stretch"
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Fitness Improvement",
        f"{gain['Fitness Improvement (%)']:.2f}%"
    )

    c2.metric(
        "Fitness Variability Reduction",
        f"{gain['Fitness Std Reduction (%)']:.2f}%"
    )

    c3.metric(
        "Runtime Increase",
        f"{gain['Runtime Increase (%)']:.2f}%"
    )

    st.info(
        "Tuned BPSO achieved lower mean fitness "
        "and greater feature reduction, but required "
        "additional computational time."
    )

    st.caption(
        "Runtime comparisons are descriptive because "
        "experiments were executed across different "
        "Colab sessions."
    )

    st.divider()


    # ==========================================
    # 10. BEST EXPERIMENTAL RUN
    # ==========================================

    st.header("Best Experimental Run")

    best = dataset_runs[
        dataset_runs["Configuration"] == "TUNED"
    ].sort_values(
        ["Best Fitness", "Selected Features", "Seed"]
    ).iloc[0]

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Best Seed",
        int(best["Seed"])
    )

    c2.metric(
        "Best Fitness",
        f"{best['Best Fitness']:.5f}"
    )

    c3.metric(
        "CV Accuracy",
        f"{best['CV Accuracy'] * 100:.2f}%"
    )

    c4.metric(
        "Best Iteration",
        int(best["Best Iteration"])
    )

    st.write(
        "**Final selected feature subset:**"
    )

    st.dataframe(
        pd.DataFrame({
            "Feature": selected
        }),
        hide_index=True,
        width="stretch"
    )

    st.caption(
        "Best refers to the lowest fitness among "
        "the evaluated runs, not a proven global optimum."
    )
