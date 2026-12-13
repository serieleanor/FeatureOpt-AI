
# FeatureOpt AI

### Binary Particle Swarm Optimisation for Feature Selection in Machine Learning Classification

An interactive machine learning application that demonstrates Binary Particle Swarm Optimisation (BPSO) for feature subset selection, dimensionality reduction and classification performance evaluation.

Developed for ISP611 — Optimisation, Universiti Teknologi MARA (UiTM).

## Project Overview

FeatureOpt AI investigates the effectiveness of BPSO in selecting informative feature subsets while balancing classification accuracy and dimensionality reduction.

The project compares four feature selection approaches using a K-Nearest Neighbours (KNN) classifier.

- All Features
- SelectKBest
- Baseline BPSO
- Tuned BPSO

## Key Highlights

- 80 experimental optimisation runs
- 2 benchmark datasets
- 8 trained classification models
- 8 BPSO configurations
- 5 independent runs per configuration per dataset
- Up to 86.67% feature reduction in the final selected models
- Interactive seven-page Streamlit application

## Datasets

| Dataset | Original Records | Cleaned Records | Features |
|---|---:|---:|---:|
| Breast Cancer Wisconsin (Diagnostic) | 569 | 569 | 30 |
| Phishing Websites | 11,055 | 5,849 | 30 |

Source: UCI Machine Learning Repository

- [Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic)
- [Phishing Websites](https://archive.ics.uci.edu/dataset/327/phishing+websites)

## Methodology

1. Dataset collection and preprocessing
2. Training and testing data partitioning
3. Baseline classification using all features
4. Filter-based feature selection using SelectKBest
5. Binary Particle Swarm Optimisation
6. Parameter sensitivity analysis
7. Final model training and evaluation
8. Interactive application development

## Fitness Function

The BPSO fitness function minimises:

Fitness = 0.9(1 - CV Accuracy) + 0.1(Selected Features / Total Features)

The objective balances classification performance and feature subset size.

## BPSO Configuration

| Parameter | Baseline | Tuned |
|---|---:|---:|
| Swarm Size | 30 | 30 |
| Maximum Iterations | 50 | 100 |
| Inertia Weight | 0.7 | 0.9 |
| Cognitive Coefficient | 1.5 | 1.5 |
| Social Coefficient | 1.5 | 1.5 |

## Experimental Results

### Breast Cancer

| Method | Features | Accuracy | Feature Reduction |
|---|---:|---:|---:|
| All Features | 30 | 95.61% | 0.00% |
| SelectKBest | 20 | 96.49% | 33.33% |
| Baseline BPSO | 7 | 96.49% | 76.67% |
| Tuned BPSO | 4 | 93.86% | 86.67% |

### Phishing Websites

| Method | Features | Accuracy | Feature Reduction |
|---|---:|---:|---:|
| All Features | 30 | 93.49% | 0.00% |
| SelectKBest | 25 | 93.15% | 16.67% |
| Baseline BPSO | 5 | 91.70% | 83.33% |
| Tuned BPSO | 4 | 91.61% | 86.67% |

### Key Findings

- Tuned BPSO achieved an 86.67% feature reduction for both datasets in the final selected models.
- Mean optimisation fitness improved by 16.51% for Breast Cancer and 11.20% for Phishing Websites compared with Baseline BPSO.
- Feature subset stability improved after parameter tuning.
- Greater feature reduction involved a trade-off in classification accuracy.
- Baseline BPSO achieved the same Breast Cancer test accuracy as SelectKBest while using fewer features.

## Application Features

| Page | Description |
|---|---|
| Overview | Project background, objectives and key findings |
| Dataset Explorer | Dataset characteristics and preprocessing |
| BPSO Optimisation | Fitness function and convergence analysis |
| Sensitivity Analysis | BPSO parameter evaluation |
| Model Performance | Classification performance comparison |
| Feature Analysis | Selected features and subset stability |
| Prediction Lab | Interactive predictions using trained models |

## Technology Stack

- Python
- NumPy
- Pandas
- Scikit-learn
- SciPy
- Matplotlib
- Seaborn
- Plotly
- Streamlit
- Joblib
- Google Colab
- Visual Studio Code

## Installation

Python 3.13 is recommended.

Create a virtual environment:

    python -m venv .venv

Activate the environment on Windows:

    .\.venv\Scripts\Activate.ps1

Install dependencies:

    python -m pip install -r requirements.txt

Run the application:

    python -m streamlit run Overview.py

Open http://localhost:8501 in your browser.

## Project Structure

    FeatureOpt_AI/
    ├── .streamlit/
    │   └── config.toml
    ├── Configuration/
    ├── Datasets/
    ├── Figures/
    ├── Models/
    ├── Results/
    ├── pages/
    ├── utils/
    ├── Overview.py
    ├── requirements.txt
    ├── README.md
    ├── deployment_notes.md
    ├── test_models.py
    ├── diagnose_models.py
    └── test_app.py

## System Testing

All seven application pages passed automated initial page-loading tests.

All eight exported classification pipelines were successfully loaded and executed in the local Windows environment.

Seven models reproduced their original experimental predictions exactly. The Phishing Websites SelectKBest model achieved 99.9144% prediction agreement, with one discrepancy potentially attributable to nearest-neighbour distance tie handling.

The original experimental results are retained for academic reporting.

Further details are available in deployment_notes.md.

## Limitations

- BPSO does not guarantee a globally optimal feature subset.
- Optimisation performance depends on parameter configuration.
- Feature reduction does not necessarily improve classification accuracy.
- Runtime measurements may vary across computing environments.
- The application uses previously trained models and experimental results.

## Disclaimer

This project is developed for academic and educational purposes only.

The Breast Cancer classification model is not intended for clinical diagnosis. The Phishing Websites classification model does not scan live websites and must not be relied upon for production cybersecurity decisions.

## Academic Information

**Course:** ISP611 — Optimisation

**Institution:** Universiti Teknologi MARA (UiTM)

**Faculty:** Faculty of Computer and Mathematical Sciences

**Year:** 2026


## Dataset Attribution and Licensing

Both datasets are licensed under the Creative Commons Attribution 4.0 International (CC BY 4.0) licence.

- Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993). Breast Cancer Wisconsin (Diagnostic) [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5DW2B

- Mohammad, R. & McCluskey, L. (2012). Phishing Websites [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C51W2X

Licence: https://creativecommons.org/licenses/by/4.0/

The original datasets have been adapted through data cleaning, duplicate removal where applicable, label encoding, data partitioning and feature selection for academic research purposes.

The dataset licences do not extend to the original FeatureOpt AI source code.