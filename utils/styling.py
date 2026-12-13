
import streamlit as st
import plotly.graph_objects as go


# ==========================================
# 1. COLOUR PALETTE
# ==========================================

COLORS = {
    "primary": "#2DD4BF",
    "background": "#0F172A",
    "surface": "#1E293B",
    "text": "#F8FAFC",
    "muted": "#94A3B8",
    "accent": "#38BDF8",
    "success": "#22C55E",
    "warning": "#F59E0B",
    "danger": "#EF4444",
    "border": "#334155"
}

METHOD_COLORS = {
    "All Features": "#64748B",
    "SelectKBest": "#38BDF8",
    "Baseline BPSO": "#A78BFA",
    "Tuned BPSO": "#2DD4BF"
}

DATASET_COLORS = {
    "Breast Cancer": "#F472B6",
    "Phishing Websites": "#38BDF8"
}


# ==========================================
# 2. PAGE CONFIGURATION
# ==========================================

def setup_page(title, icon="🧬"):

    st.set_page_config(
        page_title=f"{title} | FeatureOpt AI",
        page_icon=icon,
        layout="wide",
        initial_sidebar_state="expanded"
    )

    apply_custom_css()

    st.sidebar.title("FeatureOpt AI")
    st.sidebar.caption("ISP611 — Optimisation")

    st.sidebar.divider()

    st.sidebar.markdown(
        "**Binary Particle Swarm Optimisation**"
    )

    st.sidebar.caption(
        "Feature Selection in Machine Learning"
    )


# ==========================================
# 3. CUSTOM CSS
# ==========================================

def apply_custom_css():

    st.markdown("""
        <style>

        .block-container {
            padding-top: 2.5rem;
            padding-bottom: 2rem;
            max-width: 1500px;
        }

        [data-testid="stMetric"] {
            background-color: #1E293B;
            border: 1px solid #334155;
            border-radius: 12px;
            padding: 18px;
        }

        [data-testid="stMetricValue"] {
            color: #2DD4BF;
            font-weight: 700;
        }

        [data-testid="stMetricLabel"] {
            color: #CBD5E1;
        }

        [data-testid="stSidebar"] {
            border-right: 1px solid #334155;
        }

        h1 {
            font-weight: 800 !important;
            letter-spacing: -1px;
        }

        h2, h3 {
            font-weight: 600 !important;
        }

        .page-description {
            color: #94A3B8;
            font-size: 1.05rem;
            margin-bottom: 1.5rem;
        }

        .section-label {
            color: #2DD4BF;
            font-size: 0.8rem;
            font-weight: 700;
            letter-spacing: 2px;
            text-transform: uppercase;
        }

        </style>
    """, unsafe_allow_html=True)


# ==========================================
# 4. PAGE HEADER
# ==========================================

def page_header(title, description, label=None):

    if label:
        st.markdown(
            f'<div class="section-label">{label}</div>',
            unsafe_allow_html=True
        )

    st.title(title)

    st.markdown(
        f'<div class="page-description">'
        f'{description}</div>',
        unsafe_allow_html=True
    )

    st.divider()


# ==========================================
# 5. PLOTLY CHART STYLING
# ==========================================

def style_chart(fig, height=400):

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="Arial",
            color=COLORS["text"],
            size=13
        ),
        height=height,
        margin=dict(
            l=20,
            r=20,
            t=50,
            b=20
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0
        ),
        hoverlabel=dict(
            bgcolor=COLORS["surface"],
            font_color=COLORS["text"]
        )
    )

    fig.update_xaxes(
        gridcolor=COLORS["border"],
        zeroline=False
    )

    fig.update_yaxes(
        gridcolor=COLORS["border"],
        zeroline=False
    )

    return fig


# ==========================================
# 6. PAGE FOOTER
# ==========================================

def page_footer():

    st.divider()

    st.caption(
        "FeatureOpt AI | ISP611 Optimisation | "
        "Universiti Teknologi MARA (UiTM)"
    )

    st.caption(
        "Experimental results are based on "
        "the original Google Colab experiments."
    )
