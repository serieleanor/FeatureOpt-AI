
import json
import joblib
import pandas as pd
import streamlit as st

from pathlib import Path


# ==========================================
# 1. PROJECT DIRECTORIES
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATASETS_DIR = BASE_DIR / "Datasets"
RESULTS_DIR = BASE_DIR / "Results"
MODELS_DIR = BASE_DIR / "Models"
CONFIG_DIR = BASE_DIR / "Configuration"
FIGURES_DIR = BASE_DIR / "Figures"


# ==========================================
# 2. DATASET CONFIGURATION
# ==========================================

DATASET_NAMES = {
    "Breast Cancer": "breast_cancer",
    "Phishing Websites": "phishing_websites"
}

METHODS = [
    "All Features",
    "SelectKBest",
    "Baseline BPSO",
    "Tuned BPSO"
]


# ==========================================
# 3. LOAD DATASETS
# ==========================================

@st.cache_data
def load_dataset(dataset, version="cleaned"):

    prefix = DATASET_NAMES[dataset]

    file_path = (
        DATASETS_DIR / f"{prefix}_{version}.csv"
    )

    return pd.read_csv(file_path)


@st.cache_resource
def load_experimental_data():

    return joblib.load(
        DATASETS_DIR / "experimental_data.joblib"
    )


# ==========================================
# 4. LOAD EXPERIMENTAL RESULTS
# ==========================================

@st.cache_data
def load_results(filename):

    return pd.read_csv(
        RESULTS_DIR / filename
    )


@st.cache_data
def load_pickle_results(filename):

    return pd.read_pickle(
        RESULTS_DIR / filename
    )


# ==========================================
# 5. LOAD CONFIGURATION
# ==========================================

@st.cache_data
def load_configuration(filename):

    with open(
        CONFIG_DIR / filename,
        encoding="utf-8"
    ) as file:

        return json.load(file)


@st.cache_data
def load_model_metadata():

    return load_configuration(
        "model_metadata.json"
    )


@st.cache_data
def load_experiment_settings():

    return load_configuration(
        "experiment_settings.json"
    )


# ==========================================
# 6. LOAD TRAINED MODELS
# ==========================================

@st.cache_resource
def load_model(model_id):

    metadata = load_model_metadata()

    model_info = metadata[model_id]

    return joblib.load(
        MODELS_DIR / model_info["model_filename"]
    )


def get_model_id(dataset, method):

    metadata = load_model_metadata()

    for model_id, info in metadata.items():

        if (
            info["dataset"] == dataset
            and info["method"] == method
        ):
            return model_id

    raise ValueError(
        f"Model not found: {dataset} - {method}"
    )


# ==========================================
# 7. LOAD FIGURES
# ==========================================

def get_figure_path(filename):

    return FIGURES_DIR / filename
