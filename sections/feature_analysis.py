import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from utils.data_loader import (
    load_results,
    load_model_metadata,
    get_model_id,
    DATASET_NAMES,
    METHODS
)

from utils.styling import (
    page_header,
    style_chart,
    COLORS,
    METHOD_COLORS
)


def render():
    page_header(
        "Feature Analysis",
        "Explore selected feature subsets, selection "
        "frequency, optimisation stability and "
        "feature ablation analysis.",
        "06 / Feature Analysis"
    )


    # ==========================================
    # 2. LOAD EXPERIMENTAL RESULTS
    # ==========================================

    metadata = load_model_metadata()

    frequency = load_results(
        "feature_frequency_results.csv"
    )

    stability = load_results(
        "stability_results.csv"
    )

    stability_summary = load_results(
        "stability_summary.csv"
    )

    improvement = load_results(
        "final_improvement_summary.csv"
    )

    dataset = st.selectbox(
        "Select Dataset",
        list(DATASET_NAMES.keys()),
        key="feature_analysis_dataset"
    )

    dataset_frequency = frequency[
        frequency["Dataset"] == dataset
    ].copy()

    dataset_stability = stability[
        stability["Dataset"] == dataset
    ].copy()

    dataset_summary = stability_summary[
        stability_summary["Dataset"] == dataset
    ].copy()

    gain = improvement[
        improvement["Dataset"] == dataset
    ].iloc[0]

    all_features = metadata[
        get_model_id(dataset, "All Features")
    ]["input_features"]

    baseline_features = metadata[
        get_model_id(dataset, "Baseline BPSO")
    ]["selected_features"]

    tuned_features = metadata[
        get_model_id(dataset, "Tuned BPSO")
    ]["selected_features"]

    baseline_set = set(baseline_features)
    tuned_set = set(tuned_features)

    common_features = baseline_set & tuned_set

    union_features = baseline_set | tuned_set


    # ==========================================
    # 3. FEATURE ANALYSIS OVERVIEW
    # ==========================================

    st.header("Feature Analysis Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Original Features",
        len(all_features)
    )

    c2.metric(
        "Baseline BPSO Features",
        len(baseline_features)
    )

    c3.metric(
        "Tuned BPSO Features",
        len(tuned_features)
    )

    c4.metric(
        "Tuned Feature Reduction",
        f"{(1-len(tuned_features)/len(all_features))*100:.2f}%"
    )

    st.divider()


    # ==========================================
    # 4. FEATURE SUBSET COMPARISON
    # ==========================================

    st.header("Feature Subset Comparison")

    st.write(
        "Compare the final selected features across "
        "all four classification methods."
    )

    selection_matrix = []

    for method in METHODS:

        selected = metadata[
            get_model_id(dataset, method)
        ]["selected_features"]

        selection_matrix.append([
            int(feature in selected)
            for feature in all_features
        ])

    fig_matrix = go.Figure(
        data=go.Heatmap(
            z=selection_matrix,
            x=all_features,
            y=METHODS,
            text=selection_matrix,
            texttemplate="%{text}",
            colorscale=[
                [0, "#334155"],
                [1, "#2DD4BF"]
            ],
            zmin=0,
            zmax=1,
            showscale=False,
            xgap=2,
            ygap=3,
            hovertemplate=(
                "Method: %{y}<br>"
                "Feature: %{x}<br>"
                "Selected: %{z}"
                "<extra></extra>"
            )
        )
    )

    fig_matrix.update_layout(
        xaxis_title=None,
        yaxis_title=None,
        margin=dict(b=180)
    )

    fig_matrix.update_xaxes(
        tickangle=-60
    )

    fig_matrix.update_yaxes(
        autorange="reversed"
    )

    st.plotly_chart(
        style_chart(fig_matrix, 450),
        width="stretch"
    )

    st.caption(
        "1 = Selected feature | 0 = Excluded feature"
    )

    st.subheader("Selected Feature Details")

    method = st.selectbox(
        "Select Classification Method",
        METHODS,
        index=METHODS.index("Tuned BPSO"),
        key="feature_analysis_method"
    )

    model_info = metadata[
        get_model_id(dataset, method)
    ]

    selected = model_info["selected_features"]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Selected Features",
        len(selected)
    )

    c2.metric(
        "Excluded Features",
        len(all_features) - len(selected)
    )

    c3.metric(
        "Required Model Inputs",
        len(model_info["input_features"])
    )

    feature_table = pd.DataFrame({
        "Feature": all_features,
        "Status": [
            "Selected" if f in selected else "Excluded"
            for f in all_features
        ]
    })

    st.dataframe(
        feature_table,
        hide_index=True,
        width="stretch"
    )

    if method == "SelectKBest":

        st.info(
            "The SelectKBest pipeline requires all "
            "30 original input features because "
            "feature selection is performed internally."
        )

    st.download_button(
        "Download Selected Features",
        key="download_selected_features",
        data=pd.DataFrame({
            "Feature": selected
        }).to_csv(index=False).encode("utf-8"),
        file_name="selected_features.csv",
        mime="text/csv"
    )

    st.divider()


    # ==========================================
    # 5. FEATURE SELECTION FREQUENCY
    # ==========================================

    st.header("Feature Selection Frequency")

    st.write(
        "Selection frequency measures how often "
        "a feature was included in the best subset "
        "across five independent BPSO runs."
    )

    configuration = st.radio(
        "Select BPSO Configuration",
        ["BASE", "TUNED"],
        format_func=lambda x: (
            "Baseline BPSO"
            if x == "BASE"
            else "Tuned BPSO"
        ),
        horizontal=True,
        key="feature_analysis_configuration"
    )

    frequency_subset = dataset_frequency[
        dataset_frequency["Configuration"]
        == configuration
    ].copy()

    top_n = st.slider(
        "Number of Features to Display",
        min_value=5,
        max_value=30,
        value=15,
        step=5,
        key=f"feature_analysis_top_n_{dataset}"
    )

    frequency_subset = frequency_subset.sort_values(
        "Selection Frequency (%)",
        ascending=False
    )

    top_features = frequency_subset.head(top_n)

    color = (
        METHOD_COLORS["Baseline BPSO"]
        if configuration == "BASE"
        else METHOD_COLORS["Tuned BPSO"]
    )

    fig_frequency = px.bar(
        top_features,
        x="Selection Frequency (%)",
        y="Feature",
        orientation="h",
        text="Selection Frequency (%)",
        hover_data=["Selection Count"]
    )

    fig_frequency.update_traces(
        marker_color=color,
        texttemplate="%{text:.0f}%",
        textposition="outside"
    )

    fig_frequency.update_layout(
        xaxis_title="Selection Frequency (%)",
        yaxis_title=None,
        xaxis_range=[0, 115],
        yaxis=dict(
            autorange="reversed"
        )
    )

    st.plotly_chart(
        style_chart(
            fig_frequency,
            max(350, top_n * 30)
        ),
        width="stretch"
    )

    always_selected = frequency_subset[
        frequency_subset["Selection Frequency (%)"]
        == 100
    ]["Feature"].tolist()

    c1, c2 = st.columns(2)

    c1.metric(
        "Always Selected Features",
        len(always_selected)
    )

    c2.metric(
        "Independent Runs",
        5
    )

    if always_selected:

        st.write(
            "**Features selected in every run:**",
            ", ".join(always_selected)
        )

    else:

        st.write(
            "No feature was selected in every run."
        )

    st.caption(
        "Selection frequency reflects consistency "
        "across optimisation runs. It is not a "
        "direct measure of causal feature importance."
    )

    st.divider()


    # ==========================================
    # 6. FREQUENCY COMPARISON
    # ==========================================

    st.header("Baseline vs Tuned Selection Frequency")

    frequency_comparison = dataset_frequency.copy()

    frequency_comparison["Method"] = (
        frequency_comparison["Configuration"]
        .replace({
            "BASE": "Baseline BPSO",
            "TUNED": "Tuned BPSO"
        })
    )

    frequency_comparison = frequency_comparison[
        frequency_comparison["Method"].isin([
            "Baseline BPSO",
            "Tuned BPSO"
        ])
    ]

    show_selected_only = st.checkbox(
        "Hide features never selected by either configuration",
        value=True,
        key="feature_analysis_show_selected_only"
    )

    if show_selected_only:

        active_features = frequency_comparison.loc[
            frequency_comparison[
                "Selection Frequency (%)"
            ] > 0,
            "Feature"
        ].unique()

        frequency_comparison = frequency_comparison[
            frequency_comparison["Feature"].isin(
                active_features
            )
        ]

    fig_compare = px.bar(
        frequency_comparison,
        x="Selection Frequency (%)",
        y="Feature",
        color="Method",
        orientation="h",
        barmode="group",
        color_discrete_map=METHOD_COLORS
    )

    fig_compare.update_layout(
        xaxis_title="Selection Frequency (%)",
        yaxis_title=None,
        xaxis_range=[0, 105],
        legend_title=None
    )

    st.plotly_chart(
        style_chart(
            fig_compare,
            max(
                400,
                frequency_comparison[
                    "Feature"
                ].nunique() * 30
            )
        ),
        width="stretch"
    )

    st.dataframe(
        frequency_comparison[
            [
                "Feature",
                "Method",
                "Selection Count",
                "Selection Frequency (%)"
            ]
        ],
        hide_index=True,
        width="stretch"
    )

    st.divider()


    # ==========================================
    # 7. FEATURE SUBSET OVERLAP
    # ==========================================

    st.header("Final Feature Subset Overlap")

    st.write(
        "Compare the final best feature subsets "
        "produced by Baseline and Tuned BPSO."
    )

    baseline_only = baseline_set - tuned_set

    tuned_only = tuned_set - baseline_set

    jaccard = (
        len(common_features) / len(union_features)
        if union_features else 0
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Baseline Only",
        len(baseline_only)
    )

    c2.metric(
        "Common Features",
        len(common_features)
    )

    c3.metric(
        "Tuned Only",
        len(tuned_only)
    )

    c4.metric(
        "Jaccard Similarity",
        f"{jaccard:.4f}"
    )

    columns = st.columns(3)

    groups = [
        (
            "Baseline Only",
            baseline_only
        ),
        (
            "Common Features",
            common_features
        ),
        (
            "Tuned Only",
            tuned_only
        )
    ]

    for col, (title, features) in zip(
        columns, groups
    ):

        with col:

            with st.container(border=True):

                st.subheader(title)

                if features:

                    for feature in sorted(features):

                        st.write(f"• {feature}")

                else:

                    st.caption("No features")

    st.latex(
        r"J(A,B)=\frac{|A\cap B|}{|A\cup B|}"
    )

    st.caption(
        "This comparison uses the final best subsets "
        "only. It differs from the mean pairwise "
        "stability calculated across independent runs."
    )

    st.divider()


    # ==========================================
    # 8. FEATURE SUBSET STABILITY
    # ==========================================

    st.header("Feature Subset Stability")

    st.write(
        "Jaccard similarity evaluates the consistency "
        "of selected feature subsets across independent "
        "experimental runs."
    )

    baseline_stability = dataset_summary[
        dataset_summary["Configuration"] == "BASE"
    ].iloc[0]

    tuned_stability = dataset_summary[
        dataset_summary["Configuration"] == "TUNED"
    ].iloc[0]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Baseline Mean Jaccard",
        f"{baseline_stability['Mean_Jaccard']:.4f}"
    )

    c2.metric(
        "Tuned Mean Jaccard",
        f"{tuned_stability['Mean_Jaccard']:.4f}"
    )

    c3.metric(
        "Relative Improvement",
        f"{gain['Jaccard Improvement (%)']:.2f}%"
    )

    stability_plot = dataset_stability.copy()

    stability_plot["Method"] = (
        stability_plot["Configuration"]
        .replace({
            "BASE": "Baseline BPSO",
            "TUNED": "Tuned BPSO"
        })
    )

    fig_stability = px.box(
        stability_plot,
        x="Method",
        y="Jaccard Similarity",
        color="Method",
        points="all",
        color_discrete_map=METHOD_COLORS,
        hover_data=["Seed A", "Seed B"]
    )

    fig_stability.update_layout(
        showlegend=False,
        xaxis_title=None,
        yaxis_title="Jaccard Similarity",
        yaxis_range=[0, 1.05]
    )

    st.plotly_chart(
        style_chart(fig_stability, 420),
        width="stretch"
    )

    st.dataframe(
        dataset_summary.drop(
            columns=["Dataset"]
        ).round(5),
        hide_index=True,
        width="stretch"
    )

    st.caption(
        "Each configuration contains 10 pairwise "
        "comparisons derived from five independent runs."
    )

    st.divider()


    # ==========================================
    # 9. PAIRWISE SIMILARITY MATRIX
    # ==========================================

    st.header("Pairwise Similarity Matrix")

    matrix_config = st.radio(
        "Select Configuration",
        ["BASE", "TUNED"],
        format_func=lambda x: (
            "Baseline BPSO"
            if x == "BASE"
            else "Tuned BPSO"
        ),
        horizontal=True,
        key="feature_analysis_stability_matrix_config"
    )

    pairs = dataset_stability[
        dataset_stability["Configuration"]
        == matrix_config
    ]

    seeds = sorted(
        set(pairs["Seed A"])
        | set(pairs["Seed B"])
    )

    matrix = np.eye(len(seeds))

    seed_index = {
        seed: i
        for i, seed in enumerate(seeds)
    }

    for _, row in pairs.iterrows():

        i = seed_index[row["Seed A"]]
        j = seed_index[row["Seed B"]]

        similarity = row["Jaccard Similarity"]

        matrix[i, j] = similarity
        matrix[j, i] = similarity

    seed_labels = [
        f"Seed {int(seed)}"
        for seed in seeds
    ]

    fig_similarity = go.Figure(
        data=go.Heatmap(
            z=matrix,
            x=seed_labels,
            y=seed_labels,
            text=np.round(matrix, 3),
            texttemplate="%{text}",
            colorscale=[
                [0, "#1E293B"],
                [1, "#0D9488"]
            ],
            zmin=0,
            zmax=1,
            hovertemplate=(
                "%{x} vs %{y}<br>"
                "Jaccard: %{z:.4f}"
                "<extra></extra>"
            )
        )
    )

    fig_similarity.update_yaxes(
        autorange="reversed"
    )

    st.plotly_chart(
        style_chart(fig_similarity, 450),
        width="stretch"
    )

    st.caption(
        "Diagonal values equal 1 because each "
        "feature subset is identical to itself."
    )

    st.divider()

    # ==========================================
    # 10. FEATURE ABLATION ANALYSIS
    # ==========================================

    st.header("Feature Ablation Analysis")

    st.write(
        "Evaluate the conditional contribution of each "
        "feature selected by Tuned BPSO through "
        "leave-one-feature-out ablation analysis."
    )

    st.caption(
        "Each feature is individually removed and the "
        "remaining subset is evaluated using the original "
        "KNN classifier and three-fold cross-validation. "
        "Only training data is used."
    )

    # Load ablation results
    ablation_ranking = load_results(
        "feature_ablation_ranking.csv"
    )

    ablation_summary = load_results(
        "feature_ablation_summary.csv"
    )

    # Filter by selected dataset
    dataset_ablation = ablation_ranking[
        ablation_ranking["Dataset"] == dataset
    ].copy()

    dataset_ablation = dataset_ablation.sort_values(
        "Contribution Rank"
    )

    ablation_info = ablation_summary[
        ablation_summary["Dataset"] == dataset
    ].iloc[0]


    # ------------------------------------------
    # 10.1 ABLATION OVERVIEW
    # ------------------------------------------

    st.subheader("Ablation Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Reference CV Accuracy",
        f"{ablation_info['Reference CV Accuracy (%)']:.2f}%"
    )

    c2.metric(
        "Reference Fitness",
        f"{ablation_info['Reference Fitness']:.6f}"
    )

    c3.metric(
        "Positive Contributors",
        f"{int(ablation_info['Features with Positive Accuracy Contribution'])}"
        f"/{int(ablation_info['Original Selected Features'])}"
    )

    c4.metric(
        "Ablation Evaluations",
        int(ablation_info["Ablation Evaluations"])
    )


    # ------------------------------------------
    # 10.2 FEATURE CONTRIBUTION VISUALISATION
    # ------------------------------------------

    st.subheader("Feature Contribution Visualisation")

    accuracy_tab, fitness_tab = st.tabs([
        "CV Accuracy Drop",
        "Fitness Change"
    ], key="feature_analysis_ablation", on_change="rerun")

    if accuracy_tab.open:
        with accuracy_tab:

            fig_ablation_accuracy = px.bar(
                dataset_ablation,
                x="Accuracy Drop (pp)",
                y="Removed Feature",
                orientation="h",
                text="Accuracy Drop (pp)",
                hover_data=[
                    "Contribution Rank",
                    "Reference Accuracy (%)",
                    "Accuracy After Removal (%)"
                ]
            )

            fig_ablation_accuracy.update_traces(
                marker_color=METHOD_COLORS["Tuned BPSO"],
                texttemplate="%{text:.2f} pp",
                textposition="outside"
            )

            fig_ablation_accuracy.update_layout(
                xaxis_title="CV Accuracy Drop (Percentage Points)",
                yaxis_title=None,
                xaxis_range=[
                    0,
                    dataset_ablation["Accuracy Drop (pp)"].max() * 1.25
                ],
                yaxis=dict(autorange="reversed")
            )

            st.plotly_chart(
                style_chart(fig_ablation_accuracy, 380),
                width="stretch"
            )

            st.caption(
                "A larger accuracy drop indicates a greater "
                "conditional contribution within the selected subset."
            )


    if fitness_tab.open:
        with fitness_tab:

            fig_ablation_fitness = px.bar(
                dataset_ablation,
                x="Fitness Change",
                y="Removed Feature",
                orientation="h",
                text="Fitness Change",
                hover_data=[
                    "Reference Fitness",
                    "Ablated Fitness",
                    "Fitness Impact"
                ]
            )

            fig_ablation_fitness.update_traces(
                marker_color=METHOD_COLORS["Tuned BPSO"],
                texttemplate="%{text:.4f}",
                textposition="outside"
            )

            fig_ablation_fitness.update_layout(
                xaxis_title="Increase in Fitness After Removal",
                yaxis_title=None,
                xaxis_range=[
                    0,
                    dataset_ablation["Fitness Change"].max() * 1.25
                ],
                yaxis=dict(autorange="reversed")
            )

            st.plotly_chart(
                style_chart(fig_ablation_fitness, 380),
                width="stretch"
            )

            st.caption(
                "Positive fitness changes indicate that removing "
                "the feature worsens the optimisation objective. "
                "Lower fitness values are preferred."
            )


    # ------------------------------------------
    # 10.3 FEATURE CONTRIBUTION RANKING
    # ------------------------------------------

    st.subheader("Feature Contribution Ranking")

    ranking_columns = [
        "Contribution Rank",
        "Removed Feature",
        "Reference Accuracy (%)",
        "Accuracy After Removal (%)",
        "Accuracy Drop (pp)",
        "Fitness Change",
        "Fitness Impact"
    ]

    st.dataframe(
        dataset_ablation[ranking_columns].round(4),
        hide_index=True,
        width="stretch"
    )

    st.download_button(
        "Download Feature Ablation Results",
        data=dataset_ablation.to_csv(
            index=False
        ).encode("utf-8"),
        file_name="feature_ablation_results.csv",
        mime="text/csv",
        key="download_ablation_results"
    )


    # ------------------------------------------
    # 10.4 DOMAIN-BASED INTERPRETATION
    # ------------------------------------------

    st.subheader("Domain-Based Feature Interpretation")

    feature_interpretations = {

        "Breast Cancer": {

            "symmetry3": (
                "Worst nuclear symmetry",
                "Captures nuclear shape characteristics that "
                "may help distinguish benign and malignant samples."
            ),

            "texture3": (
                "Worst nuclear texture",
                "Captures variation in grayscale intensity "
                "associated with nuclear texture."
            ),

            "radius3": (
                "Worst nuclear radius",
                "Represents nuclear size characteristics "
                "relevant to classification."
            ),

            "perimeter1": (
                "Mean nuclear perimeter",
                "Provides information about the average "
                "size of nuclear boundaries."
            )
        },

        "Phishing Websites": {

            "SSLfinal_State": (
                "HTTPS and SSL certificate characteristics",
                "Provides information about connection security "
                "and certificate characteristics."
            ),

            "Prefix_Suffix": (
                "Presence of a hyphen in the domain name",
                "May help identify suspicious domain naming "
                "patterns associated with impersonation."
            ),

            "URL_of_Anchor": (
                "Characteristics of webpage anchor links",
                "May help identify inconsistent or "
                "suspicious hyperlink destinations."
            ),

            "URL_Length": (
                "Website URL length category",
                "May help identify unusually long URLs "
                "used to obscure suspicious addresses."
            )
        }
    }

    for _, ablation_row in dataset_ablation.iterrows():

        feature_name = ablation_row["Removed Feature"]

        description, relevance = (
            feature_interpretations[dataset][feature_name]
        )

        with st.expander(
            f"Rank {int(ablation_row['Contribution Rank'])}: "
            f"{feature_name}",
            expanded=(
                int(ablation_row["Contribution Rank"]) == 1
            )
        ):

            st.write("**Feature Description:**", description)

            st.write("**Domain Relevance:**", relevance)

            c1, c2 = st.columns(2)

            c1.metric(
                "CV Accuracy Drop",
                f"{ablation_row['Accuracy Drop (pp)']:.2f} pp"
            )

            c2.metric(
                "Fitness Increase",
                f"{ablation_row['Fitness Change']:.6f}"
            )

            st.write(
                f"Removing this feature reduced CV accuracy "
                f"from "
                f"{ablation_row['Reference Accuracy (%)']:.2f}% "
                f"to "
                f"{ablation_row['Accuracy After Removal (%)']:.2f}%."
            )


    if dataset == "Breast Cancer":

        st.caption(
            "Suffix 1 represents the mean measurement. "
            "Suffix 3 represents the mean of the three "
            "largest measurements (worst value)."
        )

        st.markdown(
            "[UCI Breast Cancer Wisconsin Dataset]"
            "(https://doi.org/10.24432/C5DW2B)"
        )

    else:

        st.caption(
            "HTTPS alone does not guarantee that "
            "a website is legitimate."
        )

        st.markdown(
            "[UCI Phishing Websites Dataset]"
            "(https://doi.org/10.24432/C51W2X)"
        )


    # ------------------------------------------
    # 10.5 ABLATION KEY FINDINGS
    # ------------------------------------------

    st.subheader("Ablation Analysis Key Findings")

    st.write(
        f"The most contributing feature is "
        f"**{ablation_info['Most Contributing Feature']}**, "
        f"with an accuracy drop of "
        f"**{ablation_info['Maximum Accuracy Drop (pp)']:.2f} "
        f"percentage points** after removal."
    )

    st.write(
        f"The least contributing feature is "
        f"**{ablation_info['Least Contributing Feature']}**, "
        f"with an accuracy drop of "
        f"**{ablation_info['Minimum Accuracy Drop (pp)']:.2f} "
        f"percentage points** after removal."
    )

    if (dataset_ablation["Fitness Change"] > 0).all():

        st.success(
            "Removing any individual selected feature "
            "worsens the original fitness value. "
            "The final subset is locally optimal with "
            "respect to single-feature removal."
        )

    st.info(
        "Although removing an additional feature increases "
        "feature reduction from 86.67% to 90%, the resulting "
        "accuracy loss outweighs the additional reduction "
        "benefit under the original fitness function."
    )

    with st.expander("Methodological Limitations"):

        st.write(
            "The ablation results measure conditional "
            "feature contributions within the final Tuned "
            "BPSO subset."
        )

        st.write(
            "The findings do not establish causality, "
            "statistical significance, independent feature "
            "importance or global optimality."
        )

        st.write(
            "The domain-based interpretations are intended "
            "for educational and experimental purposes, "
            "not medical diagnoses or definitive "
            "cybersecurity assessments."
        )

    st.divider()

    # ==========================================
    # 11. KEY FINDINGS
    # ==========================================

    st.header("Key Findings")

    st.write(
        f"Tuned BPSO selected "
        f"{len(tuned_features)} out of "
        f"{len(all_features)} original features."
    )

    st.write(
        f"The mean Jaccard similarity increased "
        f"from {baseline_stability['Mean_Jaccard']:.4f} "
        f"to {tuned_stability['Mean_Jaccard']:.4f}, "
        f"representing a relative improvement of "
        f"{gain['Jaccard Improvement (%)']:.2f}%."
    )

    st.info(
        "The tuned configuration demonstrated "
        "higher average feature subset similarity "
        "across independent runs."
    )

    st.caption(
        "Jaccard similarity is influenced by subset "
        "size. Pairwise comparisons also share runs "
        "and should not be treated as independent "
        "statistical observations."
    )
