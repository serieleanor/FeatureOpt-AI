import streamlit as st
import pandas as pd
import numpy as np

from utils.data_loader import (
    load_model_metadata,
    get_model_id,
    load_model,
    load_experimental_data,
    DATASET_NAMES,
    METHODS
)

from utils.styling import (
    page_header,
    METHOD_COLORS
)


def render():
    page_header(
        "Prediction Lab",
        "Interact with trained classification models "
        "and compare predictions using different "
        "feature selection methods.",
        "07 / Prediction Lab"
    )

    metadata = load_model_metadata()
    experimental_data = load_experimental_data()


    # ==========================================
    # 3. DATASET AND MODEL SELECTION
    # ==========================================

    st.header("Prediction Configuration")

    left, right = st.columns(2)

    with left:

        dataset = st.selectbox(
            "Select Dataset",
            list(DATASET_NAMES.keys()),
            key="prediction_lab_dataset"
        )

    with right:

        method = st.selectbox(
            "Select Classification Method",
            METHODS,
            index=METHODS.index("Tuned BPSO"),
            key="prediction_lab_method"
        )

    model_id = get_model_id(dataset, method)
    model_info = metadata[model_id]

    input_features = model_info["input_features"]
    selected_features = model_info["selected_features"]

    class_labels = model_info["class_labels"]

    data = experimental_data[dataset]

    X_train = data["X_train"]
    X_test = data["X_test"]
    y_test = data["y_test"]

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Original Features",
        model_info["total_original_features"]
    )

    c2.metric(
        "Selected Features",
        len(selected_features)
    )

    c3.metric(
        "Required Inputs",
        len(input_features)
    )

    c4.metric(
        "Feature Reduction",
        f"{model_info['feature_reduction_percentage']:.2f}%"
    )

    if method == "SelectKBest":

        st.info(
            "SelectKBest requires all 30 original "
            "features because feature selection "
            "takes place inside the trained pipeline."
        )

    with st.expander("Model Information"):

        st.write("**Classifier:** K-Nearest Neighbours")
        st.write("**Number of neighbours:** 5")
        st.write("**Distance metric:** Euclidean")
        st.write("**Feature scaling:** StandardScaler")

        st.write(
            "**Selected features:**",
            ", ".join(selected_features)
        )

    st.divider()


    # ==========================================
    # 4. PREDICTION MODE
    # ==========================================

    st.header("Input Configuration")

    mode = st.radio(
        "Select Prediction Mode",
        [
            "Test Sample",
            "Manual Input"
        ],
        horizontal=True,
        key="prediction_lab_mode"
    )

    prediction_input = None
    actual_class = None
    full_sample = None


    # ==========================================
    # 5. TEST SAMPLE MODE
    # ==========================================

    if mode == "Test Sample":

        st.write(
            "Select an existing held-out test sample "
            "to evaluate the trained model."
        )

        sample_position = st.number_input(
            "Test Sample Position",
            min_value=0,
            max_value=len(X_test) - 1,
            value=0,
            step=1,
            key=f"prediction_lab_sample_{dataset}"
        )

        full_sample = X_test.iloc[
            [int(sample_position)]
        ].copy()

        actual_class = int(
            np.asarray(y_test)[int(sample_position)]
        )

        prediction_input = full_sample[
            input_features
        ].copy()

        st.subheader("Sample Feature Values")

        sample_table = pd.DataFrame({
            "Feature": input_features,
            "Value": prediction_input.iloc[0].values
        })

        st.dataframe(
            sample_table,
            hide_index=True,
            width="stretch"
        )

        with st.expander("View Actual Class"):

            st.write(
                "**Actual class:**",
                class_labels[str(actual_class)]
            )


    # ==========================================
    # 6. MANUAL INPUT MODE
    # ==========================================

    else:

        st.write(
            "Enter the feature values required "
            "by the selected classification model."
        )

        st.caption(
            "Default values are based on the "
            "training dataset."
        )

        values = {}

        columns = st.columns(3)

        for i, feature in enumerate(input_features):

            with columns[i % 3]:

                if dataset == "Phishing Websites":

                    options = sorted(
                        int(v)
                        for v in
                        X_train[feature].unique()
                    )

                    default = int(
                        X_train[feature].mode().iloc[0]
                    )

                    values[feature] = st.selectbox(
                        feature,
                        options=options,
                        index=options.index(default),
                        key=f"prediction_lab_{model_id}_{feature}"
                    )

                else:

                    default = float(
                        X_train[feature].median()
                    )

                    values[feature] = st.number_input(
                        feature,
                        min_value=0.0,
                        value=default,
                        format="%.6f",
                        key=f"prediction_lab_{model_id}_{feature}"
                    )

        prediction_input = pd.DataFrame(
            [values],
            columns=input_features
        )

        if dataset == "Phishing Websites":

            st.caption(
                "Inputs represent encoded website "
                "characteristics from the original "
                "dataset. Their meanings depend "
                "on the individual feature."
            )

        else:

            st.caption(
                "Inputs represent numerical "
                "measurements from the original "
                "Breast Cancer Wisconsin dataset."
            )

    st.divider()


    # ==========================================
    # 7. GENERATE LIVE PREDICTION
    # ==========================================

    st.header("Classification Prediction")

    if st.button(
        "Generate Prediction",
        key="generate_prediction",
        type="primary",
        width="stretch"
    ):

        try:

            model = load_model(model_id)
            prediction = int(
                model.predict(prediction_input)[0]
            )

            probabilities = model.predict_proba(
                prediction_input
            )[0]

            predicted_label = class_labels[
                str(prediction)
            ]

            st.subheader("Prediction Result")

            with st.container(border=True):

                st.caption("Predicted Class")
                st.title(predicted_label)

                st.write(
                    f"Generated using **{method}** "
                    f"with **{len(input_features)} "
                    f"input features**."
                )

            st.subheader("Neighbour Vote Distribution")

            for class_value, probability in zip(
                model.classes_,
                probabilities
            ):

                label = class_labels[
                    str(int(class_value))
                ]

                st.write(
                    f"**{label}: "
                    f"{probability * 100:.2f}%**"
                )

                st.progress(float(probability))

            st.caption(
                "KNN probabilities represent the "
                "proportion of neighbouring samples "
                "belonging to each class. They are "
                "not calibrated confidence estimates."
            )

            if actual_class is not None:

                c1, c2 = st.columns(2)

                c1.metric(
                    "Actual Class",
                    class_labels[str(actual_class)]
                )

                c2.metric(
                    "Predicted Class",
                    predicted_label
                )

                if prediction == actual_class:

                    st.success(
                        "Prediction matches the "
                        "actual test sample class."
                    )

                else:

                    st.warning(
                        "Prediction differs from the "
                        "actual test sample class."
                    )

        except Exception as error:

            st.error(
                f"Prediction could not be completed: "
                f"{error}"
            )

    st.divider()


    # ==========================================
    # 8. COMPARE ALL FOUR MODELS
    # ==========================================

    st.header("Multi-Model Prediction Comparison")

    if mode == "Test Sample":

        st.write(
            "Compare how all four classification "
            "methods predict the same test sample."
        )

        if st.button(
            "Compare All Models",
            key="compare_models",
            width="stretch"
        ):

            comparison_rows = []

            for comparison_method in METHODS:

                comparison_id = get_model_id(
                    dataset,
                    comparison_method
                )

                info = metadata[comparison_id]

                comparison_model = load_model(comparison_id)

                comparison_input = full_sample[
                    info["input_features"]
                ].copy()

                predicted = int(
                    comparison_model.predict(
                        comparison_input
                    )[0]
                )

                comparison_rows.append({
                    "Method": comparison_method,
                    "Selected Features": len(
                        info["selected_features"]
                    ),
                    "Required Inputs": len(
                        info["input_features"]
                    ),
                    "Predicted Class": class_labels[
                        str(predicted)
                    ],
                    "Actual Class": class_labels[
                        str(actual_class)
                    ],
                    "Result": (
                        "Correct"
                        if predicted == actual_class
                        else "Incorrect"
                    )
                })

            comparison_df = pd.DataFrame(
                comparison_rows
            )

            st.dataframe(
                comparison_df,
                hide_index=True,
                width="stretch"
            )

            correct = (
                comparison_df["Result"] == "Correct"
            ).sum()

            c1, c2 = st.columns(2)

            c1.metric(
                "Correct Predictions",
                f"{correct}/4"
            )

            c2.metric(
                "Actual Class",
                class_labels[str(actual_class)]
            )

            st.download_button(
                "Download Prediction Comparison",
                key="download_comparison",
                data=comparison_df.to_csv(
                    index=False
                ).encode("utf-8"),
                file_name="prediction_comparison.csv",
                mime="text/csv"
            )

            st.caption(
                "Results describe this individual "
                "test sample, not overall model accuracy."
            )

    else:

        st.info(
            "Switch to Test Sample mode to compare "
            "all four models using the same complete "
            "set of original feature values."
        )

    st.divider()


    # ==========================================
    # 9. DEPLOYMENT INFORMATION
    # ==========================================

    st.header("Deployment Information")

    st.write(
        "Predictions are generated using the "
        "original exported classification pipelines."
    )

    st.write(
        "No model retraining or BPSO optimisation "
        "is performed during prediction."
    )

    with st.expander("Reproducibility Limitation"):

        st.write(
            "During local Windows verification, "
            "seven of eight models reproduced "
            "the original Colab predictions exactly."
        )

        st.write(
            "The Phishing Websites SelectKBest model "
            "showed one prediction discrepancy "
            "among 1,168 test samples."
        )

        st.write(
            "A nearest-neighbour distance tie was "
            "identified as a possible explanation."
        )

        st.caption(
            "Live predictions may therefore differ "
            "from the archived experimental results "
            "in rare cases."
        )

    if dataset == "Breast Cancer":

        st.warning(
            "For academic demonstration only. "
            "This model is not a medical diagnostic "
            "tool and must not be used for clinical "
            "decision-making."
        )

    else:

        st.warning(
            "For academic demonstration only. "
            "This model does not scan live websites "
            "and must not be relied upon for "
            "production cybersecurity decisions."
        )
