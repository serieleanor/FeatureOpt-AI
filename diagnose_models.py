
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.metrics import accuracy_score

BASE_DIR = Path(__file__).resolve().parent

# Load affected model
model = joblib.load(
    BASE_DIR / "Models" /
    "phishing_websites_selectkbest.joblib"
)

data = joblib.load(
    BASE_DIR / "Datasets" /
    "experimental_data.joblib"
)

original = pd.read_pickle(
    BASE_DIR / "Results" /
    "final_predictions.pkl"
)

X_test = data["Phishing Websites"]["X_test"]
y_test = data["Phishing Websites"]["y_test"]

original_pred = np.asarray(
    original[("Phishing Websites", "SelectKBest")]
)

local_pred = model.predict(X_test)

# Identify prediction differences
different = np.flatnonzero(
    original_pred != local_pred
)

print("=" * 60)
print("PREDICTION DISCREPANCY ANALYSIS")
print("=" * 60)

print("Total test samples:", len(y_test))
print("Different predictions:", len(different))

print(
    "Prediction agreement (%):",
    round(np.mean(original_pred == local_pred) * 100, 4)
)

print(
    "Original accuracy:",
    accuracy_score(y_test, original_pred)
)

print(
    "Local accuracy:",
    accuracy_score(y_test, local_pred)
)

print(
    "Feature order match:",
    model.feature_names_in_.tolist() == X_test.columns.tolist()
)

# Check KNN configuration
knn = model.named_steps["knn"]

print("\nKNN configuration:")
print("Algorithm:", knn.algorithm)
print("Fitted algorithm:", knn._fit_method)
print("Neighbours:", knn.n_neighbors)
print("Metric:", knn.metric)

# Inspect differing predictions
comparison = pd.DataFrame({
    "Test Position": different,
    "Actual": y_test.iloc[different].to_numpy(),
    "Colab Prediction": original_pred[different],
    "Local Prediction": local_pred[different]
})

print("\nDifferent prediction records:")
print(comparison.to_string(index=False))

# Investigate distance ties
if len(different) > 0:

    transformed = model[:-1].transform(
        X_test.iloc[different]
    )

    distances, indices = knn.kneighbors(
        transformed,
        n_neighbors=6
    )

    print("\nNeighbour distances:")

    for i, position in enumerate(different):

        print(f"\nTest position: {position}")
        print("Distances:", distances[i])
        print(
            "5th and 6th neighbour distance tie:",
            np.isclose(
                distances[i][4],
                distances[i][5],
                rtol=1e-10,
                atol=1e-12
            )
        )

print("\nDiagnostic completed.")
