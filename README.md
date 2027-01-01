# FeatureOpt AI

### Binary Particle Swarm Optimisation for Feature Selection in Machine Learning Classification

An interactive machine learning application that demonstrates Binary Particle Swarm Optimisation (BPSO) for feature selection, dimensionality reduction and classification performance evaluation using K-Nearest Neighbours (KNN).

## Live Demo
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://featureopt-ai.streamlit.app/)

## Project Highlights

- 80 BPSO experimental runs across two benchmark datasets
- 8 parameter configurations with 5 independent runs each per dataset
- 8 trained classification models
- 8 leave-one-feature-out ablation evaluations
- 86.67% feature reduction for both datasets
- Interactive seven-page Streamlit application

## Datasets

| Dataset | Original Records | Cleaned Records | Features |
|---|---:|---:|---:|
| Breast Cancer Wisconsin (Diagnostic) | 569 | 569 | 30 |
| Phishing Websites | 11,055 | 5,849 | 30 |

**Source:** UCI Machine Learning Repository

- [Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic)
- [Phishing Websites](https://archive.ics.uci.edu/dataset/327/phishing+websites)

## Methodology

1. Data preprocessing and train-test splitting
2. Baseline classification using All Features and SelectKBest
3. BPSO-based feature selection using KNN and 3-fold cross-validation
4. Parameter sensitivity analysis using One Factor at a Time (OFAT)
5. Tuned BPSO and final model evaluation
6. Feature stability and ablation analysis
7. Streamlit application development

### Fitness Function

`Fitness = 0.9(1 - CV Accuracy) + 0.1(Selected Features / Total Features)`

The objective is to minimise classification error while reducing the number of selected features.

### BPSO Configuration

| Parameter | Baseline | Tuned |
|---|---:|---:|
| Swarm Size | 30 | 30 |
| Maximum Iterations | 50 | 100 |
| Inertia Weight | 0.7 | 0.9 |
| Cognitive Coefficient | 1.5 | 1.5 |
| Social Coefficient | 1.5 | 1.5 |

## Experimental Results

| Method | BC Features | BC Test Accuracy | PW Features | PW Test Accuracy |
|---|---:|---:|---:|---:|
| All Features | 30 | 95.61% | 30 | 93.49% |
| SelectKBest | 20 | 96.49% | 25 | 93.15% |
| Baseline BPSO | 7 | 96.49% | 5 | 91.70% |
| Tuned BPSO | 4 | 93.86% | 4 | 91.61% |

*BC: Breast Cancer · PW: Phishing Websites*

### Key Findings

- Tuned BPSO reduced 30 features to 4 for both datasets, achieving **86.67% feature reduction**.
- Mean optimisation fitness improved by **16.51% for Breast Cancer** and **11.20% for Phishing Websites**.
- Parameter tuning improved average feature subset stability.
- Baseline BPSO matched SelectKBest's Breast Cancer test accuracy using only 7 instead of 20 features.
- Greater feature reduction involved a trade-off in classification accuracy and optimisation time.

## Feature Ablation Analysis

Each feature selected by Tuned BPSO was individually removed and evaluated using KNN and 3-fold cross-validation on training data.

| Breast Cancer | CV Accuracy Drop | Phishing Websites | CV Accuracy Drop |
|---|---:|---|---:|
| symmetry3 | 3.96 pp | SSLfinal_State | 10.55 pp |
| texture3 | 3.73 pp | Prefix_Suffix | 5.84 pp |
| radius3 | 0.88 pp | URL_of_Anchor | 2.91 pp |
| perimeter1 | 0.44 pp | URL_Length | 0.49 pp |

*pp: percentage points*

Removing any selected feature decreased CV accuracy and increased fitness, supporting the retention of all four features under the defined optimisation objective.

![Feature Ablation Accuracy Drop](Figures/feature_ablation_accuracy_drop.png)

![Feature Ablation Fitness Change](Figures/feature_ablation_fitness_change.png)

## Application Features

| Page | Description |
|---|---|
| Overview | Project objectives and key findings |
| Dataset Explorer | Dataset characteristics and preprocessing |
| BPSO Optimisation | Fitness function and convergence analysis |
| Sensitivity Analysis | BPSO parameter evaluation |
| Model Performance | Classification performance comparison |
| Feature Analysis | Selected features, stability and ablation analysis |
| Prediction Lab | Interactive predictions using trained models |

## Technology Stack

- **Machine Learning:** Python, Scikit-learn, NumPy, Pandas, SciPy
- **Visualisation:** Matplotlib, Seaborn, Plotly
- **Application:** Streamlit, Joblib
- **Development:** Google Colab, Visual Studio Code

## Getting Started

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Launch the application:

```bash
streamlit run Overview.py
```

## System Testing

- All seven application pages passed automated initial page-loading tests.
- All eight exported classification pipelines loaded and executed successfully.
- Seven models reproduced their original predictions exactly, while the Phishing Websites SelectKBest model achieved 99.9144% prediction agreement.

See [deployment_notes.md](deployment_notes.md) for reproducibility details.

## Limitations

- BPSO does not guarantee global optimality.
- OFAT does not comprehensively evaluate parameter interactions.
- Feature reduction does not necessarily improve classification accuracy.
- Feature ablation measures conditional contributions, not causal feature importance.
- The application uses previously trained models and experimental results.

## Disclaimer

Developed for academic and educational purposes only. The application is not intended for clinical diagnosis, live website scanning or production cybersecurity decisions.

## Dataset Attribution and Licensing

Both datasets are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

- Wolberg et al. (1993). Breast Cancer Wisconsin (Diagnostic). https://doi.org/10.24432/C5DW2B
- Mohammad & McCluskey (2012). Phishing Websites. https://doi.org/10.24432/C51W2X

The datasets were adapted through preprocessing and feature selection for academic research. Dataset licences do not extend to the original FeatureOpt AI source code.
