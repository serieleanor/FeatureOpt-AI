# Dashboard runtime

Use Streamlit 1.68.0 and the repository root entry point `Overview.py`. Include the `sections/` and `utils/` packages with the existing research directories. The dashboard uses stateful tabs and loads trained models on demand.

# Model Deployment Verification

All eight exported classification pipelines were successfully loaded and executed in the local Windows environment using Python 3.13.17 and Scikit-learn 1.6.1.

Seven models reproduced their original Google Colab predictions exactly. The Phishing Websites SelectKBest model exhibited a single prediction discrepancy among 1,168 test samples, resulting in 99.9144% prediction agreement.

Diagnostic analysis identified a numerical distance tie between the fifth and sixth nearest neighbours for the affected test sample. This suggests that platform-dependent numerical computation and nearest-neighbour tie handling may explain the discrepancy.

The original experimental results are retained for academic reporting. No models were retrained or modified during deployment verification.

All eight models remain functional for application demonstration, with the identified reproducibility limitation documented.