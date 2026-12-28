import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from utils.data_loader import (
    load_results,
    load_pickle_results,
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
        "Model Performance",
        "Compare classification performance, feature "
        "reduction and computational efficiency.",
        "05 / Model Performance"
    )


    # ==========================================
    # 2. LOAD EXPERIMENTAL RESULTS
    # ==========================================

    results = load_results(
        "final_classification_summary.csv"
    )

    test_results = load_results(
        "final_test_results.csv"
    )

    confusion_matrices = load_pickle_results(
        "final_confusion_matrices.pkl"
    )

    classification_reports = load_pickle_results(
        "final_classification_reports.pkl"
    )

    storage = load_results(
        "model_storage_results.csv"
    )

    dataset = st.selectbox(
        "Select Dataset",
        list(DATASET_NAMES.keys()),
        key="model_performance_dataset"
    )

    filtered = results[
        results["Dataset"] == dataset
    ].copy()

    filtered_test = test_results[
        test_results["Dataset"] == dataset
    ].copy()

    filtered_storage = storage[
        storage["Dataset"] == dataset
    ].copy()

    baseline = filtered[
        filtered["Method"] == "All Features"
    ].iloc[0]

    tuned = filtered[
        filtered["Method"] == "Tuned BPSO"
    ].iloc[0]

    best_accuracy = filtered["Accuracy (%)"].max()

    best_methods = filtered.loc[
        filtered["Accuracy (%)"] == best_accuracy,
        "Method"
    ].tolist()


    # ==========================================
    # 3. PERFORMANCE OVERVIEW
    # ==========================================

    st.header("Performance Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Highest Test Accuracy",
        f"{best_accuracy:.2f}%"
    )

    c2.metric(
        "Tuned BPSO Accuracy",
        f"{tuned['Accuracy (%)']:.2f}%"
    )

    c3.metric(
        "Tuned Selected Features",
        int(tuned["Selected Features"])
    )

    c4.metric(
        "Tuned Feature Reduction",
        f"{tuned['Feature Reduction (%)']:.2f}%"
    )

    st.caption(
        "Highest accuracy achieved by: "
        + ", ".join(best_methods)
    )

    st.divider()


    # ==========================================
    # 4. CLASSIFICATION METRICS
    # ==========================================

    st.header("Classification Performance Comparison")

    metrics = [
        "Accuracy (%)",
        "Precision (%)",
        "Recall (%)",
        "F1-Score (%)"
    ]

    selected_metrics = st.multiselect(
        "Select Evaluation Metrics",
        metrics,
        default=metrics,
        key="model_performance_selected_metrics"
    )

    if selected_metrics:

        comparison = filtered.melt(
            id_vars=["Method"],
            value_vars=selected_metrics,
            var_name="Metric",
            value_name="Score"
        )

        fig = px.bar(
            comparison,
            x="Metric",
            y="Score",
            color="Method",
            barmode="group",
            color_discrete_map=METHOD_COLORS,
            category_orders={
                "Method": METHODS
            },
            text="Score"
        )

        fig.update_traces(
            texttemplate="%{text:.2f}%",
            textposition="outside"
        )

        fig.update_layout(
            xaxis_title=None,
            yaxis_title="Performance (%)",
            yaxis_range=[0, 115],
            legend_title=None
        )

        st.plotly_chart(
            style_chart(fig, 450),
            width="stretch"
        )

    else:

        st.info(
            "Select at least one evaluation metric."
        )

    st.subheader("Detailed Classification Results")

    st.dataframe(
        filtered.drop(
            columns=["Dataset"]
        ).round(2),
        hide_index=True,
        width="stretch"
    )

    with st.expander("Understanding Evaluation Metrics"):

        st.markdown("""
        - **Accuracy:** Proportion of correctly classified samples.
        - **Precision:** Proportion of positive predictions that are correct.
        - **Recall:** Proportion of actual positive samples correctly identified.
        - **F1-Score:** Harmonic mean of precision and recall.
        """)

        st.latex(
            r"Accuracy=\frac{TP+TN}{TP+TN+FP+FN}"
        )

        st.latex(
            r"Precision=\frac{TP}{TP+FP}"
        )

        st.latex(
            r"Recall=\frac{TP}{TP+FN}"
        )

        st.latex(
            r"F1=2\frac{Precision \times Recall}"
            r"{Precision+Recall}"
        )

    st.divider()


    # ==========================================
    # 5. FEATURE REDUCTION
    # ==========================================

    st.header("Feature Reduction Analysis")

    left, right = st.columns(2)

    with left:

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
            style_chart(fig_features, 380),
            width="stretch"
        )

    with right:

        st.subheader("Feature Reduction")

        fig_reduction = px.bar(
            filtered,
            x="Method",
            y="Feature Reduction (%)",
            color="Method",
            color_discrete_map=METHOD_COLORS,
            category_orders={"Method": METHODS},
            text="Feature Reduction (%)"
        )

        fig_reduction.update_traces(
            texttemplate="%{text:.2f}%",
            textposition="outside"
        )

        fig_reduction.update_layout(
            showlegend=False,
            xaxis_title=None,
            yaxis_title="Feature Reduction (%)",
            yaxis_range=[0, 105]
        )

        st.plotly_chart(
            style_chart(fig_reduction, 380),
            width="stretch"
        )

    st.subheader("Accuracy vs Feature Reduction")

    fig_tradeoff = px.scatter(
        filtered,
        x="Feature Reduction (%)",
        y="Accuracy (%)",
        color="Method",
        text="Method",
        color_discrete_map=METHOD_COLORS,
        hover_data=[
            "Selected Features",
            "F1-Score (%)"
        ]
    )

    fig_tradeoff.update_traces(
        marker=dict(size=16),
        textposition="top center"
    )

    fig_tradeoff.update_layout(
        showlegend=False,
        xaxis_title="Feature Reduction (%)",
        yaxis_title="Test Accuracy (%)",
        xaxis_range=[-5, 105],
        yaxis_range=[
            filtered["Accuracy (%)"].min() - 3,
            103
        ]
    )

    st.plotly_chart(
        style_chart(fig_tradeoff, 420),
        width="stretch"
    )

    st.caption(
        "Methods closer to the upper-right region "
        "provide a more favourable balance between "
        "accuracy and feature reduction."
    )

    st.divider()


    # ==========================================
    # 6. CONFUSION MATRIX
    # ==========================================

    st.header("Confusion Matrix Analysis")

    method = st.selectbox(
        "Select Classification Method",
        METHODS,
        index=METHODS.index("Tuned BPSO"),
        key="model_performance_method"
    )

    matrix = confusion_matrices[
        (dataset, method)
    ]

    labels = (
        ["Benign", "Malignant"]
        if dataset == "Breast Cancer"
        else ["Legitimate", "Phishing"]
    )

    tn, fp, fn, tp = matrix.ravel()

    left, right = st.columns([3, 2])

    with left:

        fig_matrix = go.Figure(
            data=go.Heatmap(
                z=matrix,
                x=labels,
                y=labels,
                text=matrix,
                texttemplate="%{text}",
                textfont=dict(size=24),
                colorscale=[
                    [0, "#1E293B"],
                    [1, "#0D9488"]
                ],
                showscale=True,
                hovertemplate=(
                    "Actual: %{y}<br>"
                    "Predicted: %{x}<br>"
                    "Samples: %{z}"
                    "<extra></extra>"
                )
            )
        )

        fig_matrix.update_layout(
            xaxis_title="Predicted Class",
            yaxis_title="Actual Class"
        )

        fig_matrix.update_yaxes(
            autorange="reversed"
        )

        st.plotly_chart(
            style_chart(fig_matrix, 400),
            width="stretch"
        )

    with right:

        st.subheader("Prediction Summary")

        c1, c2 = st.columns(2)

        c1.metric("True Negative", int(tn))
        c2.metric("False Positive", int(fp))

        c3, c4 = st.columns(2)

        c3.metric("False Negative", int(fn))
        c4.metric("True Positive", int(tp))

        st.caption(
            f"Positive class: {labels[1]}"
        )

        st.metric(
            "Total Test Samples",
            int(matrix.sum())
        )

    st.divider()


    # ==========================================
    # 7. CLASSIFICATION REPORT
    # ==========================================

    st.header("Classification Report")

    report = classification_reports[
        (dataset, method)
    ]

    if isinstance(report, dict):

        report_rows = []

        for label, values in report.items():

            if isinstance(values, dict):

                report_rows.append({
                    "Class / Average": label,
                    "Precision": values.get("precision"),
                    "Recall": values.get("recall"),
                    "F1-Score": values.get("f1-score"),
                    "Support": values.get("support")
                })

        report_df = pd.DataFrame(report_rows)

        report_df["Class / Average"] = (
            report_df["Class / Average"].replace({
                "0": labels[0],
                "1": labels[1]
            })
        )

        st.dataframe(
            report_df.round(4),
            hide_index=True,
            width="stretch"
        )

        if "accuracy" in report:

            st.metric(
                "Overall Accuracy",
                f"{report['accuracy'] * 100:.2f}%"
            )

    else:

        st.code(str(report), language="text")

    st.caption(
        "Classification report and confusion matrix "
        "are based on the original held-out test results."
    )

    st.divider()


    # ==========================================
    # 8. COMPUTATIONAL EFFICIENCY
    # ==========================================

    st.header("Computational Efficiency")

    timing = filtered_test[
        [
            "Method",
            "Training Time (s)",
            "Prediction Time (s)"
        ]
    ].copy()

    timing["Total Time (s)"] = (
        timing["Training Time (s)"]
        + timing["Prediction Time (s)"]
    )

    timing_long = timing.melt(
        id_vars=["Method"],
        value_vars=[
            "Training Time (s)",
            "Prediction Time (s)"
        ],
        var_name="Operation",
        value_name="Time (s)"
    )

    fig_time = px.bar(
        timing_long,
        x="Method",
        y="Time (s)",
        color="Operation",
        barmode="stack",
        category_orders={"Method": METHODS},
        color_discrete_sequence=[
            COLORS["primary"],
            COLORS["accent"]
        ]
    )

    fig_time.update_layout(
        xaxis_title=None,
        yaxis_title="Execution Time (seconds)",
        legend_title=None
    )

    st.plotly_chart(
        style_chart(fig_time, 400),
        width="stretch"
    )

    st.dataframe(
        timing.round(6),
        hide_index=True,
        width="stretch"
    )

    st.caption(
        "These measurements include final classifier "
        "training and prediction only. BPSO optimisation "
        "runtime is excluded."
    )

    st.info(
        "Fewer selected features do not necessarily "
        "guarantee faster execution. Runtime measurements "
        "are descriptive and may be influenced by the "
        "execution environment."
    )

    st.divider()


    # ==========================================
    # 9. MODEL STORAGE EFFICIENCY
    # ==========================================

    st.header("Model Storage Efficiency")

    all_storage = filtered_storage[
        filtered_storage["Method"] == "All Features"
    ].iloc[0]

    tuned_storage = filtered_storage[
        filtered_storage["Method"] == "Tuned BPSO"
    ].iloc[0]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "All Features Model",
        f"{all_storage['File Size (KB)']:.2f} KB"
    )

    c2.metric(
        "Tuned BPSO Model",
        f"{tuned_storage['File Size (KB)']:.2f} KB"
    )

    c3.metric(
        "Storage Reduction",
        f"{tuned_storage['Storage Reduction (%)']:.2f}%"
    )

    fig_storage = px.bar(
        filtered_storage,
        x="Method",
        y="File Size (KB)",
        color="Method",
        color_discrete_map=METHOD_COLORS,
        category_orders={"Method": METHODS},
        text="File Size (KB)"
    )

    fig_storage.update_traces(
        texttemplate="%{text:.2f} KB",
        textposition="outside"
    )

    fig_storage.update_layout(
        showlegend=False,
        xaxis_title=None,
        yaxis_title="Model File Size (KB)",
        yaxis_range=[
            0,
            filtered_storage["File Size (KB)"].max() * 1.2
        ]
    )

    st.plotly_chart(
        style_chart(fig_storage, 400),
        width="stretch"
    )

    st.caption(
        "Storage efficiency is measured using "
        "exported Joblib file sizes, not runtime "
        "memory consumption."
    )

    st.divider()


    # ==========================================
    # 10. PERFORMANCE TRADE-OFFS
    # ==========================================

    st.header("Performance Trade-offs")

    accuracy_change = (
        tuned["Accuracy (%)"]
        - baseline["Accuracy (%)"]
    )

    recall_change = (
        tuned["Recall (%)"]
        - baseline["Recall (%)"]
    )

    f1_change = (
        tuned["F1-Score (%)"]
        - baseline["F1-Score (%)"]
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Accuracy Change",
        f"{accuracy_change:+.2f} pp"
    )

    c2.metric(
        "Recall Change",
        f"{recall_change:+.2f} pp"
    )

    c3.metric(
        "F1-Score Change",
        f"{f1_change:+.2f} pp"
    )

    st.caption(
        "Tuned BPSO compared with the All Features "
        "baseline. pp = percentage points."
    )

    st.write(
        f"Tuned BPSO reduced the feature subset "
        f"from {int(baseline['Selected Features'])} "
        f"to {int(tuned['Selected Features'])} features, "
        f"while achieving a test accuracy of "
        f"{tuned['Accuracy (%)']:.2f}%."
    )

    st.info(
        "The optimisation objective prioritises a "
        "balance between classification performance "
        "and feature subset size. Tuned BPSO does not "
        "necessarily maximise held-out test accuracy."
    )

    if dataset == "Breast Cancer":

        st.warning(
            "Reduced recall means that more malignant "
            "samples may be incorrectly classified as "
            "benign. This application is intended for "
            "academic demonstration, not clinical diagnosis."
        )

    else:

        st.warning(
            "Reduced recall means that more phishing "
            "samples may be incorrectly classified as "
            "legitimate. This application is not intended "
            "for production cybersecurity decisions."
        )


    # ==========================================
    # 11. REPRODUCIBILITY NOTE
    # ==========================================

    with st.expander("Model Deployment Verification"):

        st.write(
            "All eight exported classification pipelines "
            "were successfully loaded and executed in "
            "the local Windows environment."
        )

        st.write(
            "Seven models reproduced their original "
            "Google Colab predictions exactly. The "
            "Phishing Websites SelectKBest model showed "
            "one prediction discrepancy among 1,168 "
            "test samples, with 99.9144% agreement."
        )

        st.write(
            "A nearest-neighbour distance tie was "
            "identified as a possible explanation. "
            "The original experimental results are "
            "retained throughout this dashboard."
        )

        st.caption(
            "No models were retrained or modified "
            "during deployment verification."
        )
