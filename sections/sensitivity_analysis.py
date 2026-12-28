import streamlit as st
import pandas as pd
import plotly.express as px

from utils.data_loader import (
    load_results,
    load_pickle_results,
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
        "Sensitivity Analysis",
        "Evaluate the influence of BPSO parameters "
        "on optimisation performance and solution quality.",
        "04 / Sensitivity Analysis"
    )


    # ==========================================
    # 2. LOAD EXPERIMENTAL RESULTS
    # ==========================================

    ranked = load_results(
        "bpso_ranked_configurations.csv"
    )

    runs = load_pickle_results(
        "final_experiment_runs.pkl"
    )

    improvement = load_results(
        "final_improvement_summary.csv"
    )

    dataset = st.selectbox(
        "Select Dataset",
        list(DATASET_NAMES.keys()),
        key="sensitivity_analysis_dataset"
    )

    dataset_ranked = ranked[
        ranked["Dataset"] == dataset
    ].copy()

    dataset_runs = runs[
        runs["Dataset"] == dataset
    ].copy()

    gain = improvement[
        improvement["Dataset"] == dataset
    ].iloc[0]


    # ==========================================
    # 3. EXPERIMENTAL DESIGN
    # ==========================================

    st.header("Experimental Design")

    st.write(
        "A One-Factor-at-a-Time (OFAT) sensitivity "
        "analysis was conducted to investigate the "
        "individual influence of swarm size, maximum "
        "iterations and inertia weight."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Parameters Investigated",
        3
    )

    c2.metric(
        "Configurations",
        dataset_runs["Configuration"].nunique()
    )

    c3.metric(
        "Independent Seeds",
        dataset_runs["Seed"].nunique()
    )

    c4.metric(
        "Experimental Runs",
        len(dataset_runs)
    )

    design = pd.DataFrame({
        "Parameter": [
            "Swarm Size",
            "Maximum Iterations",
            "Inertia Weight"
        ],
        "Tested Values": [
            "10, 30, 50",
            "25, 50, 100",
            "0.4, 0.7, 0.9"
        ],
        "Baseline": [
            "30",
            "50",
            "0.7"
        ],
        "Tuned": [
            "30",
            "100",
            "0.9"
        ]
    })

    st.dataframe(
        design,
        hide_index=True,
        width="stretch"
    )

    st.caption(
        "Each configuration was evaluated using "
        "five independent seeds: 42, 43, 44, 45 and 46."
    )

    st.divider()


    # ==========================================
    # 4. PARAMETER SENSITIVITY
    # ==========================================

    st.header("Parameter Sensitivity Analysis")

    parameter_options = {
        "Swarm Size": {
            "column": "Swarm Size",
            "configs": ["P10", "BASE", "P50"],
            "baseline": 30
        },
        "Maximum Iterations": {
            "column": "Iterations",
            "configs": ["T25", "BASE", "T100"],
            "baseline": 50
        },
        "Inertia Weight": {
            "column": "Inertia Weight",
            "configs": ["W04", "BASE", "W09"],
            "baseline": 0.7
        }
    }

    parameter = st.radio(
        "Select Parameter",
        list(parameter_options.keys()),
        horizontal=True,
        key="sensitivity_analysis_parameter"
    )

    option = parameter_options[parameter]

    parameter_column = option["column"]

    subset = dataset_ranked[
        dataset_ranked["Configuration"].isin(
            option["configs"]
        )
    ].copy()

    subset = subset.sort_values(
        parameter_column
    )

    subset["Mean CV Accuracy (%)"] = (
        subset["Mean_CV_Accuracy"] * 100
    )

    metric_options = {
        "Mean Fitness": "Mean_Fitness",
        "CV Accuracy (%)": "Mean CV Accuracy (%)",
        "Selected Features": "Mean_Selected_Features",
        "Feature Reduction (%)": "Mean_Feature_Reduction",
        "Runtime (s)": "Mean_Runtime",
        "Fitness Standard Deviation": "Fitness_Std"
    }

    metric = st.selectbox(
        "Select Performance Metric",
        list(metric_options.keys()),
        key="sensitivity_analysis_metric"
    )

    metric_column = metric_options[metric]

    fig = px.line(
        subset,
        x=parameter_column,
        y=metric_column,
        markers=True,
        text=metric_column
    )

    fig.update_traces(
        line=dict(
            color=COLORS["primary"],
            width=3
        ),
        marker=dict(
            size=12,
            color=COLORS["primary"]
        ),
        texttemplate="%{text:.4f}",
        textposition="top center"
    )

    fig.add_vline(
        x=option["baseline"],
        line_dash="dash",
        line_color=COLORS["warning"],
        annotation_text="Baseline"
    )

    fig.update_layout(
        xaxis_title=parameter,
        yaxis_title=metric
    )

    fig.update_xaxes(
        tickmode="array",
        tickvals=subset[parameter_column].tolist()
    )

    st.plotly_chart(
        style_chart(fig, 420),
        width="stretch"
    )

    st.subheader("Parameter Comparison")

    display_columns = [
        parameter_column,
        "Mean_Fitness",
        "Fitness_Std",
        "Mean CV Accuracy (%)",
        "Mean_Selected_Features",
        "Mean_Feature_Reduction",
        "Mean_Runtime"
    ]

    st.dataframe(
        subset[display_columns].round(5),
        hide_index=True,
        width="stretch"
    )

    best = subset.loc[
        subset["Mean_Fitness"].idxmin()
    ]

    st.write(
        f"**Lowest mean fitness for this parameter:** "
        f"{best[parameter_column]:g}"
    )

    st.caption(
        "Parameter selection prioritises mean fitness "
        "rather than test classification accuracy."
    )

    st.divider()


    # ==========================================
    # 5. INDIVIDUAL RUN VARIABILITY
    # ==========================================

    st.header("Fitness Variability Across Runs")

    individual = dataset_runs[
        dataset_runs["Configuration"].isin(
            option["configs"]
        )
    ].copy()

    individual["Parameter Value"] = (
        individual[parameter_column].astype(str)
    )

    category_order = (
        subset[parameter_column]
        .astype(str)
        .tolist()
    )

    fig_box = px.box(
        individual,
        x="Parameter Value",
        y="Best Fitness",
        color="Parameter Value",
        points="all",
        category_orders={
            "Parameter Value": category_order
        },
        color_discrete_sequence=[
            COLORS["accent"],
            COLORS["primary"],
            "#A78BFA"
        ],
        hover_data=["Seed"]
    )

    fig_box.update_layout(
        showlegend=False,
        xaxis_title=parameter,
        yaxis_title="Best Fitness"
    )

    st.plotly_chart(
        style_chart(fig_box, 400),
        width="stretch"
    )

    st.caption(
        "Each point represents the final best fitness "
        "from one independent experimental run."
    )

    st.divider()


    # ==========================================
    # 6. CONFIGURATION RANKING
    # ==========================================

    st.header("Configuration Ranking")

    ranking = dataset_ranked.sort_values(
        "Mean_Fitness"
    ).copy()

    ranking["Rank"] = range(
        1, len(ranking) + 1
    )

    ranking["Configuration Label"] = (
        ranking["Configuration"].replace({
            "BASE": "Baseline",
            "P10": "Swarm Size 10",
            "P50": "Swarm Size 50",
            "T25": "Iterations 25",
            "T100": "Iterations 100",
            "W04": "Inertia 0.4",
            "W09": "Inertia 0.9",
            "TUNED": "Tuned BPSO"
        })
    )

    fig_rank = px.bar(
        ranking,
        x="Mean_Fitness",
        y="Configuration Label",
        orientation="h",
        color="Configuration",
        text="Mean_Fitness",
        color_discrete_map={
            "BASE": METHOD_COLORS["Baseline BPSO"],
            "TUNED": METHOD_COLORS["Tuned BPSO"]
        }
    )

    fig_rank.update_traces(
        texttemplate="%{text:.5f}",
        textposition="outside"
    )

    fig_rank.update_layout(
        showlegend=False,
        xaxis_title="Mean Fitness",
        yaxis_title=None,
        yaxis=dict(
            autorange="reversed"
        ),
        xaxis_range=[
            0,
            ranking["Mean_Fitness"].max() * 1.2
        ]
    )

    st.plotly_chart(
        style_chart(fig_rank, 450),
        width="stretch"
    )

    ranking_columns = [
        "Rank",
        "Configuration",
        "Swarm Size",
        "Iterations",
        "Inertia Weight",
        "Mean_Fitness",
        "Fitness_Std",
        "Mean_Selected_Features",
        "Mean_Runtime"
    ]

    st.dataframe(
        ranking[ranking_columns].round(5),
        hide_index=True,
        width="stretch"
    )

    st.caption(
        "Configurations are ranked by ascending "
        "mean fitness. Lower fitness is better."
    )

    st.divider()


    # ==========================================
    # 7. FINAL CONFIGURATION
    # ==========================================

    st.header("Final Parameter Configuration")

    left, right = st.columns(2)

    with left:

        with st.container(border=True):

            st.subheader("Baseline BPSO")

            st.metric("Swarm Size", 30)
            st.metric("Maximum Iterations", 50)
            st.metric("Inertia Weight", 0.7)

    with right:

        with st.container(border=True):

            st.subheader("Tuned BPSO")

            st.metric("Swarm Size", 30)
            st.metric("Maximum Iterations", 100)
            st.metric("Inertia Weight", 0.9)

    st.write(
        "The final tuned configuration combines "
        "parameter values selected through sensitivity "
        "analysis and subsequent experimental evaluation."
    )

    st.divider()


    # ==========================================
    # 8. BASELINE VS TUNED IMPROVEMENT
    # ==========================================

    st.header("Baseline vs Tuned Improvement")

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

    c4, c5, c6 = st.columns(3)

    c4.metric(
        "CV Accuracy Change",
        f"{gain['CV Accuracy Change (pp)']:+.2f} pp"
    )

    c5.metric(
        "Feature Reduction Change",
        f"{gain['Feature Reduction Change (pp)']:+.2f} pp"
    )

    c6.metric(
        "Jaccard Improvement",
        f"{gain['Jaccard Improvement (%)']:.2f}%"
    )

    st.subheader("Optimisation Trade-offs")

    tradeoffs = pd.DataFrame({
        "Metric": [
            "Fitness Improvement",
            "Fitness Variability Reduction",
            "Jaccard Improvement",
            "Runtime Increase"
        ],
        "Percentage (%)": [
            gain["Fitness Improvement (%)"],
            gain["Fitness Std Reduction (%)"],
            gain["Jaccard Improvement (%)"],
            gain["Runtime Increase (%)"]
        ],
        "Category": [
            "Improvement",
            "Improvement",
            "Improvement",
            "Computational Cost"
        ]
    })

    fig_tradeoffs = px.bar(
        tradeoffs,
        x="Metric",
        y="Percentage (%)",
        color="Category",
        text="Percentage (%)",
        color_discrete_map={
            "Improvement": COLORS["primary"],
            "Computational Cost": COLORS["warning"]
        }
    )

    fig_tradeoffs.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside"
    )

    fig_tradeoffs.update_layout(
        xaxis_title=None,
        yaxis_title="Percentage (%)",
        yaxis_range=[
            0,
            tradeoffs["Percentage (%)"].max() * 1.2
        ]
    )

    st.plotly_chart(
        style_chart(fig_tradeoffs, 400),
        width="stretch"
    )

    st.info(
        "Tuned BPSO achieved lower mean fitness, "
        "greater feature reduction and higher mean "
        "feature subset stability. These improvements "
        "came at the cost of additional optimisation time."
    )

    st.caption(
        "The OFAT design does not exhaustively evaluate "
        "all parameter combinations. The tuned configuration "
        "is the best observed configuration among those tested, "
        "not a guaranteed global optimum."
    )

    st.caption(
        "Runtime comparisons are descriptive because "
        "experiments were conducted across different "
        "Google Colab sessions."
    )
