# =============================================================================
# FILE      : app.py
# PROJECT   : Customer Segmentation Using K-Means Clustering
# GROUP     : Group 9 | TechCrush AI/ML Programme
# PURPOSE   : Streamlit web app that deploys the trained K-Means model.
#             Tab 1 — Predict the segment of a new customer
#             Tab 2 — Visualise all cluster insights from the notebook
# DEPLOY    : streamlit run app.py  OR  Streamlit Cloud (share.streamlit.io)
# =============================================================================

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import joblib
import warnings
from sklearn.preprocessing import StandardScaler, LabelEncoder, MinMaxScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, silhouette_samples, davies_bouldin_score
from sklearn.decomposition import PCA
from scipy.cluster.hierarchy import dendrogram, linkage

warnings.filterwarnings("ignore")


# =============================================================================
# PAGE CONFIG
# Must be the very first Streamlit call in the script
# =============================================================================
st.set_page_config(
    page_title="Customer Segmentation | Group 9",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =============================================================================
# GLOBAL STYLE
# Custom CSS injected into the app for consistent dark-themed aesthetics
# =============================================================================
st.markdown("""
<style>
    /* Main background and font */
    .stApp { background-color: #0d1117; color: #e6edf3; }

    /* Sidebar */
    [data-testid="stSidebar"] { background-color: #161b22; border-right: 1px solid #30363d; }

    /* Metric cards */
    [data-testid="stMetric"] {
        background-color: #161b22;
        border: 1px solid #30363d;
        border-radius: 10px;
        padding: 16px;
    }

    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] { background-color: #161b22; border-radius: 8px; }
    .stTabs [data-baseweb="tab"] { color: #8b949e; }
    .stTabs [aria-selected="true"] { color: #58a6ff !important; border-bottom: 2px solid #58a6ff; }

    /* Buttons */
    .stButton > button {
        background-color: #238636;
        color: white;
        border: none;
        border-radius: 6px;
        font-weight: 600;
        padding: 10px 24px;
        font-size: 15px;
        width: 100%;
    }
    .stButton > button:hover { background-color: #2ea043; }

    /* Segment result card */
    .segment-card {
        background: linear-gradient(135deg, #161b22, #1c2128);
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 24px 28px;
        margin-top: 16px;
    }

    /* Section headers */
    .section-label {
        font-size: 11px;
        letter-spacing: 2px;
        text-transform: uppercase;
        color: #58a6ff;
        font-family: monospace;
        margin-bottom: 6px;
    }

    /* Divider */
    hr { border-color: #30363d; }
</style>
""", unsafe_allow_html=True)


# =============================================================================
# CONSTANTS
# Segment names, actions, colours, and descriptions — derived from
# Section 8 of the notebook. These must match the trained model's
# cluster ID assignments exactly.
# =============================================================================

# Five cluster colours matching the notebook palette
CLUSTER_COLORS = ["#E84C4C", "#4C9BE8", "#4CE8A2", "#E8C44C", "#B04CE8"]

# Segment names mapped to cluster IDs (from Section 8 of notebook)
SEGMENT_NAMES = {
    0: "Careful Spenders",
    1: "Budget Conscious",
    2: "Target Audience",
    3: "High Value",
    4: "Impulsive Spenders",
}

# Business profile descriptions per segment
SEGMENT_PROFILES = {
    0: "Mid income, low spending. Conservative buyers who are cautious about expenditure.",
    1: "Low income, low spending. Price-sensitive customers who prioritise necessity over luxury.",
    2: "Mid income, mid spending. The core mainstream shoppers — the mall's bread-and-butter audience.",
    3: "High income, high spending. The premium loyal customers every business wants to retain.",
    4: "Low income, high spending. Impulsive shoppers who spend beyond their means.",
}

# Recommended business actions per segment
SEGMENT_ACTIONS = {
    0: "Offer value bundles, loyalty programmes, and discount incentives.",
    1: "Focus on affordable product lines. Avoid premium marketing for this group.",
    2: "Broad marketing campaigns. Core audience for seasonal promotions and new launches.",
    3: "VIP treatment, premium products, exclusive memberships, and personalised offers.",
    4: "Targeted flash sales and limited-time offers to capture impulse purchase behaviour.",
}

# Emoji icons for visual flair per segment
SEGMENT_ICONS = {
    0: "🧮",
    1: "💰",
    2: "🎯",
    3: "💎",
    4: "⚡",
}

# Random seed for reproducibility
RANDOM_STATE = 42


# =============================================================================
# DATA LOADER
# Loads and preprocesses the Mall Customers dataset.
# Cached with st.cache_data so it only runs once per session.
# =============================================================================

@st.cache_data
def load_and_preprocess_data():
    """
    Load Mall_Customers.csv, encode Gender, and return both the raw
    dataframe and the two scaled feature matrices used for clustering.
    """
    # Load the raw dataset
    df = pd.read_csv("Mall_Customers.csv")

    # Drop CustomerID — no clustering value
    df_clean = df.drop(columns=["CustomerID"])

    # Encode Gender: Female -> 0, Male -> 1
    le = LabelEncoder()
    df_clean["Gender"] = le.fit_transform(df_clean["Gender"])

    # Feature Set A (2D): primary model features
    X_2d = df_clean[["Annual Income (k$)", "Spending Score (1-100)"]].values

    # Feature Set B (Full): all four features for the extended model
    X_full = df_clean[["Age", "Annual Income (k$)", "Spending Score (1-100)", "Gender"]].values

    # Scale both feature sets
    scaler_2d = StandardScaler()
    X_2d_scaled = scaler_2d.fit_transform(X_2d)

    scaler_full = StandardScaler()
    X_full_scaled = scaler_full.fit_transform(X_full)

    return df, df_clean, X_2d, X_2d_scaled, X_full_scaled, scaler_2d


# =============================================================================
# MODEL LOADER
# Loads the saved K-Means model and scaler from disk.
# Cached with st.cache_resource so the model loads once and stays in memory.
# =============================================================================

@st.cache_resource
def load_model():
    """
    Load the trained KMeans model and StandardScaler from .pkl files.
    These files must be in the same directory as app.py.
    Returns the model and scaler, or None if files are not found.
    """
    try:
        model = joblib.load("kmeans_primary_model.pkl")
        scaler = joblib.load("scaler_2d.pkl")
        return model, scaler
    except FileNotFoundError:
        return None, None


# =============================================================================
# PREDICTION FUNCTION
# Takes raw customer inputs, scales them, and returns the cluster prediction.
# This is the deployed version of predict_segment() from Section 12.
# =============================================================================

def predict_segment(model, scaler, annual_income: float, spending_score: float) -> dict:
    """
    Predict the customer segment for a new customer.

    Parameters
    ----------
    model         : Loaded KMeans model
    scaler        : Loaded StandardScaler (fitted on training data)
    annual_income : Customer's annual income in thousands (e.g. 60 for $60k)
    spending_score: Customer's spending score (1 to 100)

    Returns
    -------
    dict with cluster_id, segment_name, profile, recommendation, and icon
    """
    # Build input array and scale using the training scaler
    input_data = np.array([[annual_income, spending_score]])
    input_scaled = scaler.transform(input_data)

    # Predict cluster
    cluster_id = int(model.predict(input_scaled)[0])

    return {
        "cluster_id"    : cluster_id,
        "segment_name"  : SEGMENT_NAMES[cluster_id],
        "profile"       : SEGMENT_PROFILES[cluster_id],
        "recommendation": SEGMENT_ACTIONS[cluster_id],
        "icon"          : SEGMENT_ICONS[cluster_id],
        "color"         : CLUSTER_COLORS[cluster_id],
    }


# =============================================================================
# PLOT HELPERS
# All visualisation functions mirror the notebook plots from Sections 3–10.
# Each function returns a matplotlib Figure object rendered by st.pyplot().
# =============================================================================

def set_plot_style():
    """Apply consistent dark plot style matching the app theme."""
    plt.rcParams.update({
        "figure.facecolor"  : "#0d1117",
        "axes.facecolor"    : "#161b22",
        "axes.edgecolor"    : "#30363d",
        "axes.labelcolor"   : "#e6edf3",
        "xtick.color"       : "#8b949e",
        "ytick.color"       : "#8b949e",
        "text.color"        : "#e6edf3",
        "grid.color"        : "#21262d",
        "grid.linestyle"    : "--",
        "grid.alpha"        : 0.5,
        "axes.titlecolor"   : "#e6edf3",
        "axes.titlesize"    : 12,
        "axes.titleweight"  : "bold",
    })


def plot_hero_cluster(df, X_2d, labels, centroids_original):
    """
    PLOT 12 equivalent: Hero scatter plot of Annual Income vs Spending Score,
    colour-coded by cluster, with centroids marked.
    """
    set_plot_style()
    fig, ax = plt.subplots(figsize=(9, 6))
    fig.patch.set_facecolor("#0d1117")

    for cluster_id in range(5):
        mask = labels == cluster_id
        ax.scatter(
            X_2d[mask, 0], X_2d[mask, 1],
            c=CLUSTER_COLORS[cluster_id],
            label=f"Cluster {cluster_id}: {SEGMENT_NAMES[cluster_id]}",
            s=80, alpha=0.85, edgecolors="white", linewidth=0.4,
        )

    ax.scatter(
        centroids_original[:, 0], centroids_original[:, 1],
        marker="*", s=320, c="white", zorder=10, label="Centroids",
    )

    ax.set_title("K-Means Clusters: Annual Income vs Spending Score  (k=5)", pad=14)
    ax.set_xlabel("Annual Income (k$)")
    ax.set_ylabel("Spending Score (1-100)")
    ax.legend(fontsize=9, framealpha=0.2, facecolor="#161b22", edgecolor="#30363d")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_elbow(k_range, wcss):
    """PLOT 8 equivalent: WCSS (Inertia) vs k — the Elbow Method."""
    set_plot_style()
    fig, ax = plt.subplots(figsize=(8, 4))
    fig.patch.set_facecolor("#0d1117")

    ax.plot(list(k_range), wcss, marker="o", color="#58a6ff",
            linewidth=2.5, markersize=8, markerfacecolor="white", markeredgewidth=2)
    ax.axvline(x=5, color="#E84C4C", linestyle="--", linewidth=1.5, label="Optimal k=5")
    ax.set_title("Elbow Method: WCSS vs Number of Clusters", pad=12)
    ax.set_xlabel("Number of Clusters (k)")
    ax.set_ylabel("Within-Cluster Sum of Squares (WCSS)")
    ax.legend(framealpha=0.2, facecolor="#161b22", edgecolor="#30363d")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_silhouette_scores(k_range, silhouette_scores):
    """PLOT 9 equivalent: Average Silhouette Score vs k."""
    set_plot_style()
    fig, ax = plt.subplots(figsize=(8, 4))
    fig.patch.set_facecolor("#0d1117")

    ax.plot(list(k_range), silhouette_scores, marker="s", color="#4CE8A2",
            linewidth=2.5, markersize=8, markerfacecolor="white", markeredgewidth=2)
    best_k = list(k_range)[silhouette_scores.index(max(silhouette_scores))]
    ax.axvline(x=best_k, color="#E8C44C", linestyle="--", linewidth=1.5,
               label=f"Best k={best_k}")
    ax.set_title("Silhouette Score vs Number of Clusters", pad=12)
    ax.set_xlabel("Number of Clusters (k)")
    ax.set_ylabel("Average Silhouette Score")
    ax.legend(framealpha=0.2, facecolor="#161b22", edgecolor="#30363d")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_silhouette_detail(X_2d_scaled, labels, avg_score):
    """PLOT 13 equivalent: Per-sample silhouette coefficient plot."""
    set_plot_style()
    sample_vals = silhouette_samples(X_2d_scaled, labels)

    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor("#0d1117")
    y_lower = 10

    for cluster_id in range(5):
        vals = sample_vals[labels == cluster_id]
        vals.sort()
        y_upper = y_lower + len(vals)
        ax.fill_betweenx(np.arange(y_lower, y_upper), 0, vals,
                         facecolor=CLUSTER_COLORS[cluster_id],
                         edgecolor=CLUSTER_COLORS[cluster_id], alpha=0.85)
        ax.text(-0.05, y_lower + 0.5 * len(vals),
                f"C{cluster_id}", fontsize=9, color="white")
        y_lower = y_upper + 10

    ax.axvline(x=avg_score, color="white", linestyle="--", linewidth=1.5,
               label=f"Avg = {avg_score:.3f}")
    ax.set_title("Silhouette Plot: Per-Sample Coefficients (k=5)", pad=12)
    ax.set_xlabel("Silhouette Coefficient")
    ax.set_ylabel("Cluster")
    ax.legend(framealpha=0.2, facecolor="#161b22", edgecolor="#30363d")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_cluster_sizes(df):
    """PLOT 14 equivalent: Bar chart of customer count per cluster."""
    set_plot_style()
    counts = df["Cluster"].value_counts().sort_index()

    fig, ax = plt.subplots(figsize=(7, 4))
    fig.patch.set_facecolor("#0d1117")

    bars = ax.bar(counts.index, counts.values,
                  color=CLUSTER_COLORS, edgecolor="white", linewidth=0.8, width=0.6)
    for bar, count in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1, str(count),
                ha="center", va="bottom", fontweight="bold", color="white", fontsize=11)

    ax.set_title("Cluster Size Distribution", pad=12)
    ax.set_xlabel("Cluster ID")
    ax.set_ylabel("Number of Customers")
    ax.set_xticks(counts.index)
    ax.set_xticklabels([f"C{i}\n{SEGMENT_NAMES[i]}" for i in counts.index], fontsize=9)
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    return fig


def plot_feature_boxplots(df):
    """PLOT 15 equivalent: Feature distributions per cluster as box plots."""
    set_plot_style()
    features = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.patch.set_facecolor("#0d1117")

    for i, feature in enumerate(features):
        data = [df[df["Cluster"] == c][feature].values for c in range(5)]
        bp = axes[i].boxplot(data, patch_artist=True, notch=False)
        for patch, color in zip(bp["boxes"], CLUSTER_COLORS):
            patch.set_facecolor(color)
            patch.set_alpha(0.85)
        for element in ["whiskers", "caps", "fliers"]:
            for item in bp[element]:
                item.set_color("#8b949e")
        for median in bp["medians"]:
            median.set_color("white")
            median.set_linewidth(2)

        axes[i].set_title(f"{feature} by Cluster", pad=10)
        axes[i].set_xlabel("Cluster")
        axes[i].set_ylabel(feature)
        axes[i].set_xticklabels([f"C{c}" for c in range(5)])
        axes[i].grid(True, alpha=0.3, axis="y")

    fig.suptitle("Feature Distributions Across Clusters", fontsize=13,
                 fontweight="bold", color="white", y=1.01)
    fig.tight_layout()
    return fig


def plot_radar(cluster_profile):
    """PLOT 17 equivalent: Radar/spider chart comparing all clusters."""
    set_plot_style()
    radar_features = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]

    radar_data = cluster_profile[radar_features].copy()
    scaler = MinMaxScaler()
    normalised = pd.DataFrame(
        scaler.fit_transform(radar_data),
        columns=radar_features, index=radar_data.index,
    )

    N = len(radar_features)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#161b22")

    for cluster_id in range(5):
        values = normalised.loc[cluster_id].values.tolist()
        values += values[:1]
        ax.plot(angles, values, color=CLUSTER_COLORS[cluster_id],
                linewidth=2.5, label=f"C{cluster_id}: {SEGMENT_NAMES[cluster_id]}")
        ax.fill(angles, values, color=CLUSTER_COLORS[cluster_id], alpha=0.12)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(radar_features, fontsize=11, color="white")
    ax.set_yticklabels([], color="white")
    ax.tick_params(colors="white")
    ax.spines["polar"].set_color("#30363d")
    ax.grid(color="#30363d", linewidth=0.8)
    ax.set_title("Radar Chart: Cluster Feature Comparison (Normalised)",
                 fontweight="bold", pad=24, color="white", fontsize=12)
    ax.legend(loc="upper right", bbox_to_anchor=(1.45, 1.12),
              fontsize=9, framealpha=0.2, facecolor="#161b22", edgecolor="#30363d",
              labelcolor="white")
    fig.tight_layout()
    return fig


def plot_pca(X_full_scaled, labels_full):
    """PLOT 19 equivalent: PCA 2D projection of 4-feature extended model."""
    set_plot_style()
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X_full_scaled)
    explained = pca.explained_variance_ratio_

    fig, ax = plt.subplots(figsize=(9, 6))
    fig.patch.set_facecolor("#0d1117")

    for cluster_id in range(5):
        mask = labels_full == cluster_id
        ax.scatter(X_pca[mask, 0], X_pca[mask, 1],
                   c=CLUSTER_COLORS[cluster_id],
                   label=f"Cluster {cluster_id}: {SEGMENT_NAMES[cluster_id]}",
                   s=80, alpha=0.85, edgecolors="white", linewidth=0.4)

    ax.set_title(
        f"Extended Model: PCA Projection (All 4 Features, k=5)\n"
        f"Explained Variance: {sum(explained)*100:.1f}%  "
        f"(PC1={explained[0]*100:.1f}%, PC2={explained[1]*100:.1f}%)",
        pad=12,
    )
    ax.set_xlabel(f"PC1 ({explained[0]*100:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({explained[1]*100:.1f}% variance)")
    ax.legend(fontsize=9, framealpha=0.2, facecolor="#161b22", edgecolor="#30363d")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_correlation_heatmap(df):
    """PLOT 4 equivalent: Correlation heatmap of numeric features."""
    set_plot_style()
    numeric_cols = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
    corr = df[numeric_cols].corr()

    fig, ax = plt.subplots(figsize=(6, 5))
    fig.patch.set_facecolor("#0d1117")

    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                linewidths=0.5, ax=ax, square=True,
                cbar_kws={"shrink": 0.8},
                annot_kws={"color": "white", "size": 12})
    ax.set_title("Correlation Heatmap of Numeric Features", pad=12)
    ax.tick_params(colors="white")
    fig.tight_layout()
    return fig


# =============================================================================
# SIDEBAR
# Project info and model status shown in the sidebar on all tabs
# =============================================================================

def render_sidebar(model_loaded):
    with st.sidebar:
        st.markdown(
            "<div class='section-label'>Group 9 · TechCrush AI/ML</div>",
            unsafe_allow_html=True,
        )
        st.markdown("## 🛍️ Customer Segmentation")
        st.markdown("**K-Means Clustering**")
        st.markdown("---")

        # Model status indicator
        if model_loaded:
            st.success("✅ Model loaded and ready")
        else:
            st.error("❌ Model files not found")
            st.markdown("""
            **To fix this:**
            1. Run **Section 11** of the notebook in Colab
            2. Download `kmeans_primary_model.pkl` and `scaler_2d.pkl`
            3. Place them in the same folder as `app.py`
            4. Restart the app
            """)

        st.markdown("---")

        # Dataset info
        st.markdown("**📦 Dataset**")
        st.markdown("""
        Mall Customer Segmentation  
        *Kaggle — vjchoudhary7*
        - 200 customers
        - 5 features
        - 0 null values
        """)

        st.markdown("---")

        # Segment legend
        st.markdown("**🏷️ The 5 Segments**")
        for cid, name in SEGMENT_NAMES.items():
            color = CLUSTER_COLORS[cid]
            icon = SEGMENT_ICONS[cid]
            st.markdown(
                f"<div style='display:flex;align-items:center;gap:8px;margin-bottom:6px'>"
                f"<div style='width:12px;height:12px;border-radius:50%;"
                f"background:{color};flex-shrink:0'></div>"
                f"<span style='font-size:13px;color:#e6edf3'>{icon} {name}</span>"
                f"</div>",
                unsafe_allow_html=True,
            )

        st.markdown("---")
        st.markdown(
            "<div style='font-size:11px;color:#8b949e;font-family:monospace'>"
            "Group 9 · TechCrush AI/ML<br>"
            "Mall Customer Segmentation<br>"
            "K-Means Clustering</div>",
            unsafe_allow_html=True,
        )


# =============================================================================
# TAB 1: SEGMENT PREDICTOR
# User enters Annual Income and Spending Score via sliders and gets
# an instant segment prediction with profile and recommendation.
# =============================================================================

def render_predictor_tab(model, scaler, model_loaded):
    st.markdown("### 🎯 Predict Customer Segment")
    st.markdown(
        "Enter a customer's **Annual Income** and **Spending Score** below. "
        "The model will instantly classify them into one of 5 segments."
    )
    st.markdown("---")

    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.markdown("**Customer Inputs**")

        annual_income = st.slider(
            "Annual Income (k$)",
            min_value=15,
            max_value=137,
            value=60,
            step=1,
            help="Customer's annual income in thousands of dollars",
        )

        spending_score = st.slider(
            "Spending Score (1-100)",
            min_value=1,
            max_value=100,
            value=50,
            step=1,
            help="Score assigned by the mall based on customer behaviour (1=low, 100=high)",
        )

        st.markdown("&nbsp;")
        predict_btn = st.button("🔍 Predict Segment", disabled=not model_loaded)

    with col2:
        st.markdown("**How to interpret the inputs**")
        st.markdown("""
        | Input | Meaning |
        |-------|---------|
        | **Annual Income** | The customer's yearly income in $k (e.g. 60 = $60,000) |
        | **Spending Score** | A mall-assigned score: 1 = spends very little, 100 = spends a lot |

        The model uses only these two features to assign the customer to one of 5 segments.
        Each segment has a distinct business profile and a recommended marketing action.
        """)

    st.markdown("---")

    # Show prediction result
    if predict_btn and model_loaded:
        result = predict_segment(model, scaler, annual_income, spending_score)
        cid = result["cluster_id"]
        color = result["color"]

        # Main result card
        st.markdown(
            f"""
            <div class="segment-card" style="border-left: 4px solid {color}">
                <div style="display:flex;align-items:center;gap:12px;margin-bottom:12px">
                    <span style="font-size:36px">{result['icon']}</span>
                    <div>
                        <div style="font-size:11px;letter-spacing:2px;text-transform:uppercase;
                             color:{color};font-family:monospace">Cluster {cid}</div>
                        <div style="font-size:26px;font-weight:700;color:#e6edf3">
                            {result['segment_name']}
                        </div>
                    </div>
                </div>
                <div style="color:#8b949e;font-size:14px;margin-bottom:14px;line-height:1.6">
                    {result['profile']}
                </div>
                <div style="background:#21262d;border-radius:8px;padding:12px 16px">
                    <div style="font-size:11px;letter-spacing:1.5px;text-transform:uppercase;
                         color:{color};font-family:monospace;margin-bottom:6px">
                         Recommended Action
                    </div>
                    <div style="color:#e6edf3;font-size:14px;line-height:1.5">
                        {result['recommendation']}
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Metric summary row
        st.markdown("&nbsp;")
        m1, m2, m3 = st.columns(3)
        m1.metric("Annual Income", f"${annual_income}k")
        m2.metric("Spending Score", f"{spending_score}/100")
        m3.metric("Assigned Cluster", f"Cluster {cid} — {result['segment_name']}")

    elif not model_loaded:
        st.warning("Model files not found. See sidebar for setup instructions.")
    else:
        # Default state before button is pressed
        st.markdown(
            "<div style='background:#161b22;border:1px dashed #30363d;border-radius:10px;"
            "padding:32px;text-align:center;color:#8b949e'>"
            "Adjust the sliders above and click <strong style='color:#58a6ff'>"
            "Predict Segment</strong> to see the result."
            "</div>",
            unsafe_allow_html=True,
        )


# =============================================================================
# TAB 2: CLUSTER VISUALISATIONS
# Displays all major plots from the notebook grouped into logical sub-sections:
#   A. Hero cluster plot
#   B. Optimisation plots (Elbow + Silhouette)
#   C. Cluster analysis (sizes, box plots, radar)
#   D. Extended model (PCA)
#   E. EDA (correlation heatmap)
# =============================================================================

def render_visualisations_tab(df, X_2d, X_2d_scaled, X_full_scaled):

    # ── Attach cluster labels if not present ──────────────────────────────────
    # Re-run KMeans here so the app is self-contained and doesn't require
    # the cluster labels to already be in the dataframe
    kmeans_viz = KMeans(n_clusters=5, init="k-means++", n_init=10,
                        max_iter=300, random_state=RANDOM_STATE)
    kmeans_viz.fit(X_2d_scaled)
    labels = kmeans_viz.labels_
    centroids_original_viz = StandardScaler().fit(X_2d).inverse_transform(
        kmeans_viz.cluster_centers_
    )
    # Inverse transform properly using a fresh scaler fitted on X_2d
    scaler_viz = StandardScaler().fit(X_2d)
    centroids_original_viz = scaler_viz.inverse_transform(kmeans_viz.cluster_centers_)

    df_viz = df.copy()
    df_viz["Cluster"] = labels
    df_viz["Segment"] = df_viz["Cluster"].map(SEGMENT_NAMES)

    # Extended model labels for PCA plot
    kmeans_full_viz = KMeans(n_clusters=5, init="k-means++", n_init=10,
                             max_iter=300, random_state=RANDOM_STATE)
    kmeans_full_viz.fit(X_full_scaled)
    labels_full = kmeans_full_viz.labels_

    # Cluster profile table for radar chart
    profile_cols = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
    cluster_profile = df_viz.groupby("Cluster")[profile_cols].mean()

    # ── Pre-compute optimisation metrics ──────────────────────────────────────
    k_range = range(2, 13)
    wcss, silhouette_scores_list = [], []
    for k in k_range:
        km = KMeans(n_clusters=k, init="k-means++", n_init=10,
                    max_iter=300, random_state=RANDOM_STATE)
        km.fit(X_2d_scaled)
        wcss.append(km.inertia_)
        silhouette_scores_list.append(silhouette_score(X_2d_scaled, km.labels_))

    avg_silhouette = silhouette_score(X_2d_scaled, labels)

    # ── A. Hero Plot ─────────────────────────────────────────────────────────
    st.markdown("### 🗺️ Primary Cluster Plot")
    st.markdown(
        "The hero visual of the project. Each dot is a customer, coloured by their assigned segment. "
        "Stars mark the cluster centroids."
    )
    fig_hero = plot_hero_cluster(df_viz, X_2d, labels, centroids_original_viz)
    st.pyplot(fig_hero, use_container_width=True)
    plt.close(fig_hero)

    st.markdown("---")

    # ── B. Optimisation Plots ─────────────────────────────────────────────────
    st.markdown("### 📐 How We Chose k = 5")
    st.markdown(
        "Four independent methods were used to confirm that **k = 5** is the optimal number of clusters."
    )

    col1, col2 = st.columns(2, gap="medium")
    with col1:
        st.markdown("**Elbow Method (WCSS)**")
        st.markdown(
            "The curve bends most sharply at k=5. Adding more clusters "
            "beyond this yields diminishing improvement."
        )
        fig_elbow = plot_elbow(k_range, wcss)
        st.pyplot(fig_elbow, use_container_width=True)
        plt.close(fig_elbow)

    with col2:
        st.markdown("**Silhouette Score**")
        st.markdown(
            "The highest average silhouette score is achieved at k=5, "
            "confirming tight, well-separated clusters."
        )
        fig_sil = plot_silhouette_scores(k_range, silhouette_scores_list)
        st.pyplot(fig_sil, use_container_width=True)
        plt.close(fig_sil)

    # Key metrics row
    st.markdown("&nbsp;")
    m1, m2, m3 = st.columns(3)
    m1.metric("Optimal k", "5", "Confirmed by 4 methods")
    m2.metric("Silhouette Score", f"{avg_silhouette:.4f}", "Target > 0.5")
    m3.metric(
        "Davies-Bouldin Score",
        f"{davies_bouldin_score(X_2d_scaled, labels):.4f}",
        "Lower is better",
        delta_color="inverse",
    )

    st.markdown("---")

    # ── C. Cluster Analysis ───────────────────────────────────────────────────
    st.markdown("### 🔬 Cluster Analysis")

    # Silhouette detail plot
    st.markdown("**Per-Sample Silhouette Coefficients**")
    st.markdown(
        "Each horizontal bar represents one customer. "
        "Bars extending close to 1.0 mean that customer is well-matched to their cluster."
    )
    fig_sil_detail = plot_silhouette_detail(X_2d_scaled, labels, avg_silhouette)
    st.pyplot(fig_sil_detail, use_container_width=True)
    plt.close(fig_sil_detail)

    st.markdown("&nbsp;")

    col1, col2 = st.columns([1, 1], gap="medium")
    with col1:
        st.markdown("**Cluster Size Distribution**")
        fig_sizes = plot_cluster_sizes(df_viz)
        st.pyplot(fig_sizes, use_container_width=True)
        plt.close(fig_sizes)

    with col2:
        st.markdown("**Radar Chart: Multi-Feature Comparison**")
        fig_radar = plot_radar(cluster_profile)
        st.pyplot(fig_radar, use_container_width=True)
        plt.close(fig_radar)

    st.markdown("&nbsp;")

    # Feature box plots
    st.markdown("**Feature Distributions Across Clusters**")
    st.markdown(
        "Shows the spread of Age, Annual Income, and Spending Score within each cluster. "
        "Clear separation confirms meaningful segmentation."
    )
    fig_box = plot_feature_boxplots(df_viz)
    st.pyplot(fig_box, use_container_width=True)
    plt.close(fig_box)

    st.markdown("---")

    # ── D. Cluster Profile Table ──────────────────────────────────────────────
    st.markdown("### 📋 Segment Profile Table")
    st.markdown(
        "Mean feature values per cluster. Use this to verify segment names "
        "match the actual cluster profiles."
    )

    profile_display = cluster_profile.copy().round(2)
    profile_display.insert(0, "Segment", [SEGMENT_NAMES[i] for i in profile_display.index])
    profile_display.insert(1, "Icon", [SEGMENT_ICONS[i] for i in profile_display.index])
    profile_display["Recommended Action"] = [
        SEGMENT_ACTIONS[i] for i in profile_display.index
    ]
    st.dataframe(
        profile_display,
        use_container_width=True,
        height=240,
    )

    st.markdown("---")

    # ── E. Extended Model + PCA ───────────────────────────────────────────────
    st.markdown("### 🔭 Extended Model: All 4 Features + PCA")
    st.markdown(
        "The extended model trains K-Means on all four features (Age, Income, "
        "Spending Score, Gender). Since this is 4-dimensional, **PCA** projects "
        "the data down to 2D for visualisation while retaining maximum variance."
    )
    fig_pca = plot_pca(X_full_scaled, labels_full)
    st.pyplot(fig_pca, use_container_width=True)
    plt.close(fig_pca)

    st.markdown("---")

    # ── F. EDA: Correlation Heatmap ───────────────────────────────────────────
    st.markdown("### 📊 EDA: Correlation Heatmap")
    st.markdown(
        "Very low correlation between all numeric features confirms each carries "
        "independent information. No feature is redundant."
    )
    col1, col2 = st.columns([1, 1])
    with col1:
        fig_corr = plot_correlation_heatmap(df)
        st.pyplot(fig_corr, use_container_width=True)
        plt.close(fig_corr)
    with col2:
        st.markdown("&nbsp;")
        st.markdown("**Key EDA takeaways:**")
        st.markdown("""
        - Age and Income have near-zero correlation
        - Income and Spending Score are the most informative pair for clustering
        - The 5 natural groupings are visible in the Income vs Spending Score scatter before any algorithm runs
        - No extreme outliers were found in any feature
        - Slightly more female customers than male in this dataset
        """)


# =============================================================================
# MAIN APP
# Entry point. Loads data and model, renders sidebar, then renders tabs.
# =============================================================================

def main():
    # Load data
    df, df_clean, X_2d, X_2d_scaled, X_full_scaled, scaler_data = load_and_preprocess_data()

    # Load model
    model, scaler = load_model()
    model_loaded = model is not None and scaler is not None

    # Sidebar
    render_sidebar(model_loaded)

    # Page header
    st.markdown(
        "<div class='section-label'>Group 9 · TechCrush AI/ML Programme</div>",
        unsafe_allow_html=True,
    )
    st.title("🛍️ Customer Segmentation")
    st.markdown(
        "**K-Means Clustering** on the Mall Customer Segmentation dataset.  "
        "Use the **Predictor** tab to classify a new customer, or the "
        "**Visualisations** tab to explore all cluster insights."
    )
    st.markdown("---")

    # Two tabs
    tab1, tab2 = st.tabs(["🎯  Segment Predictor", "📊  Cluster Visualisations"])

    with tab1:
        render_predictor_tab(model, scaler, model_loaded)

    with tab2:
        render_visualisations_tab(df, X_2d, X_2d_scaled, X_full_scaled)


# =============================================================================
# RUN
# =============================================================================
if __name__ == "__main__":
    main()
