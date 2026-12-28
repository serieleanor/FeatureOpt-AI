
# FeatureOpt AI

### Binary Particle Swarm Optimisation for Feature Selection in Machine Learning Classification

An interactive machine learning application that demonstrates Binary Particle Swarm Optimisation (BPSO) for feature subset selection, dimensionality reduction and classification performance evaluation.

Developed for ISP611 — Optimisation, Universiti Teknologi MARA (UiTM).

## Run FeatureOpt AI V2

From the repository root in PowerShell, use the existing virtual environment.

~~~powershell
.\.venv\Scripts\python.exe -m streamlit run Overview.py
~~~

Open the dashboard at its root URL and select a tab. The former individual page URLs have been retired.
The entry point loads one module from `sections/` per render. Each section has its own dataset selector. State persists across tab changes within a session. Changing prediction inputs clears the previous output.

Run the dashboard checks directly with `.\.venv\Scripts\python.exe -B test_app.py`. They exercise real model inference and inspect CSV payloads in memory. Run this script individually because `test_models.py` writes a verification record.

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
- 8 leave-one-feature-out ablation evaluations
- 12 exported experimental visualisations
- Up to 86.67% feature reduction in the final selected models
- Interactive Streamlit dashboard with seven horizontal tabs
- Domain-based interpretation of selected features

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
8. Feature selection frequency and subset stability analysis
9. Feature ablation analysis and domain-based interpretation
10. Interactive application development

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

| Method | Features | Test Accuracy | Feature Reduction |
|---|---:|---:|---:|
| All Features | 30 | 95.61% | 0.00% |
| SelectKBest | 20 | 96.49% | 33.33% |
| Baseline BPSO | 7 | 96.49% | 76.67% |
| Tuned BPSO | 4 | 93.86% | 86.67% |

### Phishing Websites

| Method | Features | Test Accuracy | Feature Reduction |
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

## Feature Ablation Analysis

A leave-one-feature-out ablation analysis was conducted to evaluate the conditional contribution of each feature selected by Tuned BPSO.

Each selected feature was individually removed from the final four-feature subset. The remaining three features were evaluated using the original KNN classifier, preprocessing pipeline, three-fold cross-validation partitions and fitness function.

Only training data was used during the ablation analysis. The original held-out test results and trained models remain unchanged.

### Ablation Summary

| Metric | Breast Cancer | Phishing Websites |
|---|---:|---:|
| Original Selected Features | 4 | 4 |
| Reference CV Accuracy | 96.93% | 91.48% |
| Reference Fitness | 0.041004 | 0.090018 |
| Ablation Evaluations | 4 | 4 |
| Positive Accuracy Contributors | 4/4 | 4/4 |
| Positive Fitness Contributors | 4/4 | 4/4 |
| Most Contributing Feature | symmetry3 | SSLfinal_State |
| Maximum Accuracy Drop | 3.96 pp | 10.55 pp |

### Breast Cancer Feature Contribution

| Rank | Removed Feature | CV Accuracy After Removal | Accuracy Drop |
|---:|---|---:|---:|
| 1 | symmetry3 | 92.97% | 3.96 pp |
| 2 | texture3 | 93.19% | 3.73 pp |
| 3 | radius3 | 96.05% | 0.88 pp |
| 4 | perimeter1 | 96.49% | 0.44 pp |

### Phishing Websites Feature Contribution

| Rank | Removed Feature | CV Accuracy After Removal | Accuracy Drop |
|---:|---|---:|---:|
| 1 | SSLfinal_State | 80.93% | 10.55 pp |
| 2 | Prefix_Suffix | 85.63% | 5.84 pp |
| 3 | URL_of_Anchor | 88.57% | 2.91 pp |
| 4 | URL_Length | 90.99% | 0.49 pp |

Note: pp denotes percentage points.

### Feature Contribution Visualisations

![Feature Ablation Accuracy Drop](Figures/feature_ablation_accuracy_drop.png)

![Feature Ablation Fitness Change](Figures/feature_ablation_fitness_change.png)

### Ablation Key Findings

- Removing any individual selected feature reduced cross-validation accuracy for both datasets.
- Removing any individual selected feature worsened the original fitness value.
- symmetry3 demonstrated the largest conditional contribution within the Breast Cancer feature subset.
- SSLfinal_State demonstrated the largest conditional contribution within the Phishing Websites feature subset.
- Although removing an additional feature increased feature reduction from 86.67% to 90%, the resulting accuracy loss outweighed the additional reduction benefit under the original fitness function.
- The findings support retaining all four selected features under the defined optimisation objective.

The final subsets are locally optimal with respect to single-feature removal. This does not establish global optimality, causal feature importance or statistical significance.

## Application Features

| Page | Description |
|---|---|
| Overview | Project background, objectives and key findings |
| Dataset Explorer | Dataset characteristics and preprocessing |
| BPSO Optimisation | Fitness function and convergence analysis |
| Sensitivity Analysis | BPSO parameter evaluation |
| Model Performance | Classification performance comparison |
| Feature Analysis | Selected features, selection frequency, subset stability, ablation analysis, contribution rankings and domain-based interpretation |
| Prediction Lab | Interactive predictions using trained models |

The application provides interactive visualisations, dataset selection, model comparisons and downloadable experimental results through a consistent interface.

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

## System Testing

All seven application pages passed automated initial page-loading tests following the integration of feature ablation analysis and interface updates.

All eight exported classification pipelines were successfully loaded and executed in the local Windows environment.

Seven models reproduced their original experimental predictions exactly. The Phishing Websites SelectKBest model achieved 99.9144% prediction agreement, with one discrepancy potentially attributable to nearest-neighbour distance tie handling.

The original experimental results are retained for academic reporting.

All eight additional ablation result files and two ablation visualisations were exported and integrated into the application repository's local working directory.

Further details regarding model reproducibility are available in deployment_notes.md.

## Limitations

- BPSO does not guarantee a globally optimal feature subset.
- Optimisation performance depends on parameter configuration.
- Feature reduction does not necessarily improve classification accuracy.
- Runtime measurements may vary across computing environments.
- Feature ablation measures conditional contributions within the selected subset rather than independent or causal feature importance.
- Single-feature removal does not evaluate every possible feature combination.
- Domain-based interpretations provide contextual explanations rather than definitive evidence of causal relationships.
- The application uses previously trained models and experimental results.
- Automated page-loading tests do not cover every interactive application function.

## Disclaimer

This project is developed for academic and educational purposes only.

The Breast Cancer classification model is not intended for clinical diagnosis. The Phishing Websites classification model does not scan live websites and must not be relied upon for production cybersecurity decisions.


## Dataset Attribution and Licensing

Both datasets are licensed under the Creative Commons Attribution 4.0 International (CC BY 4.0) licence.

- Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993). Breast Cancer Wisconsin (Diagnostic) [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5DW2B

- Mohammad, R. & McCluskey, L. (2012). Phishing Websites [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C51W2X

Licence: https://creativecommons.org/licenses/by/4.0/

The original datasets have been adapted through data cleaning, duplicate removal where applicable, label encoding, data partitioning and feature selection for academic research purposes.

The dataset licences do not extend to the original FeatureOpt AI source code.
