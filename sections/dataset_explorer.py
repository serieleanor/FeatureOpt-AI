import streamlit as st
import pandas as pd
import plotly.express as px

from utils.data_loader import (
    load_dataset,
    load_experimental_data,
    DATASET_NAMES
)

from utils.styling import (
    page_header,
    style_chart,
    COLORS
)


def render():
    page_header(
        "Dataset Explorer",
        "Explore dataset characteristics, preprocessing "
        "and experimental data distribution.",
        "02 / Dataset Explorer"
    )


    # ==========================================
    # 2. DATASET SELECTION
    # ==========================================

    dataset = st.selectbox(
        "Select Dataset",
        list(DATASET_NAMES.keys()),
        key="dataset_explorer_dataset"
    )

    raw = load_dataset(dataset, "raw")
    cleaned = load_dataset(dataset, "cleaned")

    experimental = load_experimental_data()[dataset]

    X_train = experimental["X_train"]
    X_test = experimental["X_test"]

    y_train = experimental["y_train"]
    y_test = experimental["y_test"]

    labels = (
        {0: "Benign", 1: "Malignant"}
        if dataset == "Breast Cancer"
        else {0: "Legitimate", 1: "Phishing"}
    )


    # ==========================================
    # 3. DATASET DESCRIPTION
    # ==========================================

    st.header("Dataset Overview")

    if dataset == "Breast Cancer":

        st.write(
            "The Breast Cancer Wisconsin (Diagnostic) "
            "dataset contains numerical features computed "
            "from digitised images of breast mass samples."
        )

        st.markdown(
            "[UCI Machine Learning Repository]"
            "(https://archive.ics.uci.edu/dataset/17/"
            "breast+cancer+wisconsin+diagnostic)"
        )

    else:

        st.write(
            "The Phishing Websites dataset contains "
            "website characteristics represented by "
            "discrete numerical values for distinguishing "
            "legitimate and phishing websites."
        )

        st.markdown(
            "[UCI Machine Learning Repository]"
            "(https://archive.ics.uci.edu/dataset/327/"
            "phishing+websites)"
        )


    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Original Records", f"{len(raw):,}")
    c2.metric("Cleaned Records", f"{len(cleaned):,}")
    c3.metric("Input Features", X_train.shape[1])
    c4.metric("Target Classes", 2)

    st.divider()


    # ==========================================
    # 4. DATA PREPROCESSING
    # ==========================================

    st.header("Data Preprocessing")

    removed = len(raw) - len(cleaned)

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Removed Records",
        f"{removed:,}"
    )

    c2.metric(
        "Missing Values (Raw)",
        int(raw.isna().sum().sum())
    )

    c3.metric(
        "Missing Values (Cleaned)",
        int(cleaned.isna().sum().sum())
    )

    if dataset == "Breast Cancer":

        preprocessing = pd.DataFrame({
            "Step": [
                "Identifier Removal",
                "Duplicate Checking",
                "Target Encoding",
                "Data Splitting",
                "Feature Scaling"
            ],
            "Description": [
                "Removed the patient ID column.",
                "Checked and removed exact duplicate records.",
                "Benign = 0, Malignant = 1.",
                "Stratified 80:20 train-test split.",
                "StandardScaler fitted within the ML pipeline."
            ]
        })

    else:

        preprocessing = pd.DataFrame({
            "Step": [
                "Duplicate Removal",
                "Conflicting Labels",
                "Target Encoding",
                "Group-aware Splitting",
                "Feature Scaling"
            ],
            "Description": [
                "Removed exact duplicate records.",
                "Retained conflicting-label feature groups.",
                "Legitimate = 0, Phishing = 1.",
                "Identical feature vectors kept within the same split.",
                "StandardScaler fitted within the ML pipeline."
            ]
        })

    st.dataframe(
        preprocessing,
        hide_index=True,
        width="stretch"
    )

    if dataset == "Phishing Websites":

        st.info(
            "Identical feature vectors may have different "
            "class labels. Group-aware splitting prevents "
            "identical feature vectors from appearing in "
            "both training and testing sets."
        )

    st.divider()


    # ==========================================
    # 5. CLASS DISTRIBUTION
    # ==========================================

    st.header("Class Distribution")

    combined_labels = pd.concat(
        [y_train, y_test],
        ignore_index=True
    )

    distribution = (
        combined_labels
        .map(labels)
        .value_counts()
        .rename_axis("Class")
        .reset_index(name="Records")
    )

    left, right = st.columns(2)

    with left:

        fig_class = px.pie(
            distribution,
            names="Class",
            values="Records",
            hole=0.55,
            color_discrete_sequence=[
                COLORS["primary"],
                COLORS["accent"]
            ]
        )

        fig_class.update_traces(
            textinfo="label+percent"
        )

        st.plotly_chart(
            style_chart(fig_class, 350),
            width="stretch"
        )

    with right:

        st.subheader("Class Summary")

        distribution["Percentage (%)"] = (
            distribution["Records"]
            / distribution["Records"].sum()
            * 100
        ).round(2)

        st.dataframe(
            distribution,
            hide_index=True,
            width="stretch"
        )

    st.divider()


    # ==========================================
    # 6. TRAIN-TEST SPLIT
    # ==========================================

    st.header("Training and Testing Split")

    total = len(X_train) + len(X_test)

    c1, c2, c3 = st.columns(3)

    c1.metric("Training Samples", f"{len(X_train):,}")
    c2.metric("Testing Samples", f"{len(X_test):,}")
    c3.metric("Total Samples", f"{total:,}")

    split_data = pd.DataFrame({
        "Split": ["Training", "Testing"],
        "Samples": [len(X_train), len(X_test)]
    })

    split_data["Percentage"] = (
        split_data["Samples"] / total * 100
    )

    fig_split = px.bar(
        split_data,
        x="Percentage",
        y="Split",
        orientation="h",
        color="Split",
        text="Percentage",
        color_discrete_sequence=[
            COLORS["primary"],
            COLORS["accent"]
        ]
    )

    fig_split.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="inside"
    )

    fig_split.update_layout(
        showlegend=False,
        xaxis_title="Percentage (%)",
        yaxis_title=None,
        xaxis_range=[0, 100]
    )

    st.plotly_chart(
        style_chart(fig_split, 250),
        width="stretch"
    )

    st.caption(
        "The held-out testing set was not used "
        "during feature subset optimisation."
    )

    st.divider()


    # ==========================================
    # 7. FEATURE EXPLORATION
    # ==========================================

    st.header("Feature Exploration")

    feature = st.selectbox(
        "Select Feature",
        X_train.columns.tolist(),
        key=f"dataset_explorer_feature_{dataset}"
    )

    feature_data = X_train.copy()

    feature_data["Class"] = (
        y_train.to_numpy()
    )

    feature_data["Class"] = (
        feature_data["Class"].map(labels)
    )

    left, right = st.columns(2)

    with left:

        st.subheader("Feature Distribution")

        fig_hist = px.histogram(
            feature_data,
            x=feature,
            color="Class",
            barmode="overlay",
            opacity=0.7,
            color_discrete_sequence=[
                COLORS["primary"],
                COLORS["accent"]
            ]
        )

        st.plotly_chart(
            style_chart(fig_hist),
            width="stretch"
        )

    with right:

        st.subheader("Distribution by Class")

        fig_box = px.box(
            feature_data,
            x="Class",
            y=feature,
            color="Class",
            color_discrete_sequence=[
                COLORS["primary"],
                COLORS["accent"]
            ]
        )

        st.plotly_chart(
            style_chart(fig_box),
            width="stretch"
        )

    st.caption(
        "Feature exploration uses the training dataset."
    )

    st.subheader("Descriptive Statistics")

    st.dataframe(
        X_train.describe().T.round(4),
        width="stretch"
    )

    st.divider()


    # ==========================================
    # 8. DATASET PREVIEW
    # ==========================================

    st.header("Dataset Preview")

    version = st.radio(
        "Dataset Version",
        ["Raw", "Cleaned", "Training", "Testing"],
        horizontal=True,
        key="dataset_explorer_version"
    )

    if version in ("Raw", "Cleaned"):
        preview = raw if version == "Raw" else cleaned
    else:
        preview = load_dataset(dataset, "train" if version == "Training" else "test")

    rows = st.slider(
        "Number of Rows",
        min_value=5,
        max_value=100,
        value=10,
        step=5,
        key="dataset_explorer_rows"
    )

    st.caption(
        f"Dataset dimensions: "
        f"{preview.shape[0]:,} rows × "
        f"{preview.shape[1]} columns"
    )

    st.dataframe(
        preview.head(rows),
        hide_index=True,
        width="stretch"
    )

    st.download_button(
        "Download Selected Dataset (CSV)",
        key="download_dataset",
        data=preview.to_csv(index=False).encode("utf-8"),
        file_name=(
            f"{DATASET_NAMES[dataset]}_"
            f"{version.lower()}.csv"
        ),
        mime="text/csv"
    )
