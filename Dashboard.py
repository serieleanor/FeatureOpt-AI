"""Standalone results view. Run with streamlit run Dashboard.py."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from utils.data_loader import (
    DATASET_NAMES, METHODS, get_model_id, load_model_metadata,
    load_pickle_results, load_results,
)
from utils.styling import COLORS, METHOD_COLORS, setup_page, style_chart


TEAL = COLORS["primary"]
CONFIGS = {"BASE": "Baseline BPSO", "TUNED": "Tuned BPSO"}


def panel(title, fig, height=224):
    with st.container(border=True):
        st.markdown(f"**{title}**")
        style_chart(fig, height)
        fig.update_layout(margin=dict(l=4, r=14, t=36 if fig.layout.showlegend else 10, b=4))
        st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})


def bars(title, values, fmt=".2f", limit=None):
    colors = [METHOD_COLORS.get(label, TEAL) for label in values.index]
    fig = go.Figure(go.Bar(
        y=values.index.tolist(), x=values.tolist(), orientation="h",
        marker_color=colors, text=[format(x, fmt) for x in values],
        textposition="inside" if limit == 100 else "outside", cliponaxis=False, hovertemplate="%{y} · %{x}<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed", automargin=True)
    fig.update_xaxes(range=[0, limit or values.max() * 1.38])
    panel(title, fig, 190)


def render():
    heading, selector = st.columns([3, 1], vertical_alignment="center")
    with heading:
        st.markdown('<div class="section-label">FEATUREOPT AI &nbsp; / &nbsp; EXPERIMENTAL RESULTS</div>',
                    unsafe_allow_html=True)
        st.title("Feature Selection Performance", anchor=False)
    dataset = selector.selectbox("Dataset", list(DATASET_NAMES))

    def results(name):
        frame = load_results(name + ".csv")
        return frame.loc[frame["Dataset"] == dataset]

    scores = results("final_classification_summary").set_index("Method").loc[METHODS]
    tuned = scores.loc["Tuned BPSO"]
    opt = results("final_optimisation_summary").set_index("Configuration").loc[list(CONFIGS)]
    change = results("final_improvement_summary").iloc[0]
    selected = load_model_metadata()[get_model_id(dataset, "Tuned BPSO")]["input_features"]
    n = int(opt.loc["TUNED", "Runs"])
    st.caption(f"TUNED BPSO   ·   {dataset}   ·   {len(selected)} of "
               f"{int(scores.loc['All Features', 'Selected Features'])} features retained")
    cards = st.columns(4)
    cards[0].metric("Feature reduction", f"{tuned['Feature Reduction (%)']:.2f}%")
    cards[1].metric("Held-out test accuracy", f"{tuned['Accuracy (%)']:.2f}%")
    cards[2].metric("Fitness Improvement", f"{change['Fitness Improvement (%)']:.2f}%",
                    help="Reduction in mean fitness relative to baseline BPSO.")
    cards[3].metric("Subset Stability", f"{opt.loc['TUNED', 'Mean_Jaccard']:.3f}",
                    help="Mean pairwise Jaccard similarity across tuned BPSO runs.")

    st.subheader("Classification Performance")
    left, right = st.columns([2, 3])
    with left:
        bars("Held-out accuracy (%)", scores["Accuracy (%)"], limit=100)
    with right:
        table = scores.drop(columns=["Feature Reduction (%)", "Accuracy (%)"]).rename(
            columns={"Selected Features": "Features"})
        st.markdown("**Held-out classification metrics**")
        st.dataframe(table.style.format({k: "{:.2f}" for k in table if "%" in k}),
                     width="stretch", height="content")

    matrices = load_pickle_results("final_confusion_matrices.pkl")
    labels = ["Benign", "Malignant"] if dataset == "Breast Cancer" else ["Legitimate", "Phishing"]
    st.caption("CONFUSION MATRICES   ·   Rows show actual classes. Columns show predicted classes.")
    for col, method in zip(st.columns(4), METHODS):
        with col:
            matrix = np.asarray(matrices[dataset, method])
            fig = go.Figure(go.Heatmap(
                z=matrix.tolist(), x=labels, y=labels, texttemplate="%{z}",
                textfont=dict(size=16, color="white"), xgap=3, ygap=3,
                colorscale=["#1E293B", "#0F766E"], showscale=False,
                zmin=0, zmax=int(matrix.sum()),
                hovertemplate="Actual %{y}<br>Predicted %{x}<br>%{z} samples<extra></extra>",
            ))
            fig.update_yaxes(autorange="reversed", automargin=True)
            panel(method, fig, 154)

    st.subheader("BPSO Optimisation")
    ranked = results("bpso_ranked_configurations")
    best = ranked.loc[ranked["Rank"].idxmin()]
    params = load_results("bpso_final_configuration.csv").set_index("Parameter")["Proposed Tuned"]
    st.markdown(
        f"**Best sensitivity trial** · {best['Swarm Size']} particles, {best['Iterations']} iterations, "
        f"inertia {best['Inertia Weight']} (mean fitness {best['Mean_Fitness']:.5f})  &nbsp; | &nbsp;  **Final tuned configuration** · "
        f"{params['Swarm Size']:.0f} particles, {params['Maximum Iterations']:.0f} iterations, "
        f"inertia {params['Inertia Weight']}"
    )
    left, right = st.columns(2)
    comparison = opt.rename(index=CONFIGS)
    with left:
        bars("Mean fitness · lower is better", comparison["Mean_Fitness"], ".5f")
    with right:
        runs = load_pickle_results("final_experiment_runs.pkl")
        runs = runs[runs["Dataset"] == dataset]
        fig = go.Figure()
        for code, method in CONFIGS.items():
            histories = runs.loc[runs["Configuration"] == code, "Convergence"]
            mean = np.mean(np.stack(histories), axis=0)
            fig.add_scatter(x=list(range(len(mean))), y=mean.tolist(), name=method,
                            mode="lines", line_color=METHOD_COLORS[method])
        fig.update_layout(showlegend=True, xaxis_title="Iteration", hovermode="x unified")
        panel(f"Mean best fitness over {n} runs", fig, 190)

    st.subheader("Parameter Sensitivity")
    st.caption("Mean fitness with one parameter varied at a time. Teal marks the lowest tested mean in each series.")
    for col, field, codes in zip(st.columns(3), ["Swarm Size", "Iterations", "Inertia Weight"],
                                 [("P10", "P50"), ("T25", "T100"), ("W04", "W09")]):
        series = ranked[ranked["Configuration"].isin(["BASE", *codes])].sort_values(field)
        values = series["Mean_Fitness"]
        fig = go.Figure(go.Scatter(
            x=series[field].tolist(), y=values.tolist(), mode="lines+markers+text",
            line_color=COLORS["accent"], marker_size=10,
            marker_color=[TEAL if v == values.min() else COLORS["accent"] for v in values],
            text=[f"{v:.5f}" for v in values], textposition="top center",
        ))
        span = values.max() - values.min()
        fig.update_yaxes(range=[values.min() - span * .2, values.max() + span * .4])
        fig.update_xaxes(type="category", range=[-0.45, 2.45])
        with col:
            panel("Maximum iterations" if field == "Iterations" else field, fig, 174)

    st.subheader("Feature Analysis")
    st.markdown("**Tuned subset** &nbsp; " + " &nbsp; ".join(f"`{f}`" for f in selected))
    freq = results("feature_frequency_results")
    freq = freq[freq["Configuration"] == "TUNED"].set_index("Feature")
    ablation = results("feature_ablation_ranking").sort_values("Contribution Rank").set_index("Removed Feature")
    st.caption("Selection frequency across tuned runs and the effect of removing each feature from the final subset.")
    a, b, c = st.columns(3)
    with a:
        bars("Selection frequency (%)", freq.loc[ablation.index, "Selection Frequency (%)"], ".0f", 100)
    with b:
        bars("CV accuracy drop (percentage points)", ablation["Accuracy Drop (pp)"])
    with c:
        bars("Fitness change after removal", ablation["Fitness Change"], ".5f")

    st.subheader("Stability and Computational Efficiency")
    a, b, c = st.columns(3)
    with a:
        bars("Mean Jaccard similarity", comparison["Mean_Jaccard"], ".3f", 1)
    with b:
        bars("Mean optimisation runtime (s)", comparison["Mean_Runtime"], ".1f")
    with c:
        storage = results("model_storage_results").set_index("Method")
        bars("Model storage (KB)", storage.loc[METHODS, "File Size (KB)"], ".1f")

    st.subheader("Key Findings and Research Limitations")
    a, b = st.columns(2, border=True)
    accuracy = scores["Accuracy (%)"]
    leaders = " and ".join(accuracy.index[accuracy == accuracy.max()])
    largest_drop = ablation["Accuracy Drop (pp)"].idxmax()
    effect = ablation.loc[largest_drop]
    a.markdown(f"**Key findings**\n\n{leaders} achieved the highest test accuracy "
               f"({accuracy.max():.2f}%). Tuned BPSO retained {len(selected)} features and scored "
               f"{accuracy.max() - tuned['Accuracy (%)']:.2f} percentage points below that result. "
               f"Tuning improved subset stability but increased mean optimisation time by "
               f"{change['Runtime Increase (%)']:.1f}% compared with baseline BPSO.\n\n"
               f"**Feature ablation** showed the largest drop in cross-validation accuracy "
               f"when `{largest_drop}` was removed. Accuracy fell by "
               f"{effect['Accuracy Drop (pp)']:.2f} percentage points and fitness worsened "
               f"by {effect['Fitness Change']:.5f}.")
    b.markdown(f"**Research limitations**\n\nThe search covered a limited parameter grid and {n} runs "
               "per configuration. Pairwise stability comparisons share runs. Ablation effects depend "
               "on the other retained features. Test scores reflect one held-out split.")
    if dataset == "Phishing Websites":
        b.caption("Local SelectKBest verification differed by one prediction. The original experimental scores are shown.")


setup_page("Experimental results")
st.navigation([st.Page(render, title="Experimental results")], position="hidden").run()
