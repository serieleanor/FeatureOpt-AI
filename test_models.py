
import json
import joblib
import numpy as np
import pandas as pd
import sklearn
import sys

from pathlib import Path
from sklearn.metrics import accuracy_score

# Project directories
BASE_DIR = Path(__file__).resolve().parent

MODELS_DIR = BASE_DIR / "Models"
DATASETS_DIR = BASE_DIR / "Datasets"
CONFIG_DIR = BASE_DIR / "Configuration"
RESULTS_DIR = BASE_DIR / "Results"

# Check environment
print("=" * 60)
print("FEATUREOPT AI - LOCAL MODEL VERIFICATION")
print("=" * 60)

print("Python:", sys.version.split()[0])
print("Scikit-learn:", sklearn.__version__)
print("NumPy:", np.__version__)
print("Joblib:", joblib.__version__)

# Load exported artefacts
with open(
    CONFIG_DIR / "model_metadata.json",
    encoding="utf-8"
) as file:
    metadata = json.load(file)

experimental_data = joblib.load(
    DATASETS_DIR / "experimental_data.joblib"
)

original_predictions = pd.read_pickle(
    RESULTS_DIR / "final_predictions.pkl"
)

original_results = pd.read_pickle(
    RESULTS_DIR / "final_test_results.pkl"
)

print("\nTesting exported models...\n")

records = []

for model_id, info in metadata.items():

    dataset = info["dataset"]
    method = info["method"]

    model = joblib.load(
        MODELS_DIR / info["model_filename"]
    )

    X_test = experimental_data[dataset]["X_test"][
        info["input_features"]
    ]

    y_test = experimental_data[dataset]["y_test"]

    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test, predictions
    )

    expected_accuracy = original_results.loc[
        (original_results["Dataset"] == dataset) &
        (original_results["Method"] == method),
        "Test Accuracy"
    ].iloc[0]

    predictions_match = np.array_equal(
        predictions,
        original_predictions[(dataset, method)]
    )

    accuracy_match = np.isclose(
        accuracy,
        expected_accuracy,
        rtol=0,
        atol=1e-12
    )

    feature_match = (
        model.feature_names_in_.tolist()
        == info["input_features"]
    )

    passed = (
        predictions_match
        and accuracy_match
        and feature_match
    )

    records.append({
        "Dataset": dataset,
        "Method": method,
        "Accuracy (%)": accuracy * 100,
        "Predictions Match": predictions_match,
        "Feature Order Match": feature_match,
        "Verified": passed
    })

    status = "PASSED" if passed else "FAILED"

    print(
        f"[{status}] {dataset} | {method} "
        f"| Accuracy: {accuracy * 100:.2f}%"
    )

verification = pd.DataFrame(records)

print("\n" + "=" * 60)

verified_count = int(
    verification["Verified"].sum()
)

print(f"Verified models: {verified_count}/8")

if len(verification) == 8 and verified_count == 8:
    print("All models are ready for Streamlit!")
else:
    print("Model compatibility requires investigation.")

print("=" * 60)

verification.to_csv(
    RESULTS_DIR / "local_model_verification.csv",
    index=False
)
