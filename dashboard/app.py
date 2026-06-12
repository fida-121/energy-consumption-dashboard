import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import numpy as np
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# PAGE CONFIG & GLOBAL STYLE
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Appliances Energy Prediction",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
button[data-baseweb="tab"] {
    font-size: 0.95rem;
    font-weight: 600;
    padding: 0.6rem 1.4rem;
}
[data-testid="metric-container"] {
    background: rgba(127,119,221,0.08);
    border: 1px solid rgba(127,119,221,0.25);
    border-radius: 10px;
    padding: 16px 20px;
}
h2, h3 { letter-spacing: -0.3px; }
.st-caption { opacity: 0.65; font-size: 0.82rem; }
hr { border-color: rgba(127,119,221,0.2) !important; }
</style>
""", unsafe_allow_html=True)

ACCENT  = "#7F77DD"
GREEN   = "#5DCAA5"
ORANGE  = "#D85A30"

# ─────────────────────────────────────────────
# GLOBAL PLOT THEME  ← all text white, transparent bg
# ─────────────────────────────────────────────
PLOT_DEFAULTS = {
    "figure.facecolor":   "none",
    "axes.facecolor":     "none",
    "axes.edgecolor":     "#CCCCCC",
    "axes.labelcolor":    "#FFFFFF",
    "axes.titlecolor":    "#FFFFFF",
    "xtick.color":        "#CCCCCC",
    "ytick.color":        "#CCCCCC",
    "text.color":         "#FFFFFF",
    "legend.facecolor":   "#1a1a2e",
    "legend.edgecolor":   "#555555",
    "legend.labelcolor":  "#FFFFFF",
    "grid.color":         "#333355",
}
plt.rcParams.update(PLOT_DEFAULTS)


def style_ax(ax, title=None, xlabel=None, ylabel=None):
    """Apply consistent white-on-dark styling to any Axes object."""
    ax.set_facecolor("none")
    for spine in ax.spines.values():
        spine.set_edgecolor("#CCCCCC")
    ax.tick_params(colors="#CCCCCC", labelcolor="#FFFFFF")
    if title:
        ax.set_title(title, fontsize=12, fontweight="bold", color="#FFFFFF", pad=10)
    if xlabel:
        ax.set_xlabel(xlabel, color="#FFFFFF")
    if ylabel:
        ax.set_ylabel(ylabel, color="#FFFFFF")
    return ax


# ─────────────────────────────────────────────
# LOADING
# ─────────────────────────────────────────────
@st.cache_data
def load_data():
    try:
        return pd.read_csv('data/cleaned_data.csv')
    except Exception:
        st.error("Could not find `data/cleaned_data.csv`. Run the export cell in the notebook first.")
        return pd.DataFrame()

@st.cache_resource
def load_models():
    try:
        reg    = joblib.load('models/regression_model.pkl')
        cls    = joblib.load('models/classification_model.pkl')
        scaler = joblib.load('models/scaler.pkl')
        return reg, cls, scaler
    except Exception as e:
        st.error(f"Missing model file in `models/`. Error: {e}")
        return None, None, None

df = load_data()
reg_model, cls_model, scaler = load_models()

if df.empty or reg_model is None:
    st.stop()

numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚡ Final Project")
    st.markdown("**Energy Prediction Dashboard**")
    st.divider()
    st.markdown("**Dataset:** Appliances Energy Prediction")
    st.markdown("**Source:** UCI ML Repository (#374)")
    st.markdown("**Rows:** 19,735 sensor readings")
    st.markdown("**Interval:** Every 10 minutes")
    st.divider()
    st.markdown("**Course:** MCT-341L")
    st.markdown("**Instructor:** Dr. Muhammad Ahsan Naeem")
    st.markdown("**Group:** MC-15 & MC-42")
    st.divider()
    st.caption("Models loaded from disk — not retrained")

# ─────────────────────────────────────────────
# PAGE HEADER
# ─────────────────────────────────────────────
st.markdown("# ⚡ Appliances Energy Prediction")
st.markdown("*End-to-End Data Science Pipeline · MCT-341L Final Project*")
st.divider()

tabs = st.tabs([
    "📋  Dataset Overview",
    "🔍  Exploratory Analysis",
    "🤖  Model Prediction",
    "🗂️  Cluster Explorer",
])

# ═══════════════════════════════════════════════
# TAB A — DATASET OVERVIEW
# ═══════════════════════════════════════════════
with tabs[0]:
    st.markdown("## 📋 Dataset Overview")
    st.markdown(
        "High-level summary of the Appliances Energy dataset. "
        "All readings are taken every **10 minutes** from a low-energy house in Stamford, Belgium."
    )
    st.divider()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Rows",       f"{df.shape[0]:,}")
    c2.metric("Total Features",   df.shape[1])
    c3.metric("Missing Values",   int(df.isnull().sum().sum()))
    c4.metric("Recording Period", "~4.5 months")

    st.divider()

    with st.expander("📄 View Cleaned Dataset (first 100 rows)", expanded=False):
        st.dataframe(df.head(100), use_container_width=True)

    st.divider()

    st.markdown("### 📊 Feature Distribution Explorer")
    col_left, col_right = st.columns([1, 2])
    with col_left:
        col_hist = st.selectbox("Select a feature to inspect:", numeric_cols, key="tab_a_hist")

    if col_hist:
        series   = df[col_hist].dropna()
        skew_val = float(series.skew())
        kurt_val = float(series.kurt())

        with col_right:
            st.metric("Skewness (γ₁)", f"{skew_val:.3f}")

        col_plot, col_stats = st.columns([2, 1])
        with col_plot:
            fig, ax = plt.subplots(figsize=(8, 4))
            fig.patch.set_alpha(0)
            sns.histplot(series, kde=True, color=ACCENT, alpha=0.7, ax=ax)
            style_ax(ax,
                     title=f"Distribution of {col_hist}  (γ₁ = {skew_val:.2f})",
                     xlabel=col_hist, ylabel="Count")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
            st.caption(
                f"Histogram with KDE overlay for **{col_hist}**. "
                f"Skewness = {skew_val:.3f} "
                f"({'right-skewed' if skew_val>1 else 'left-skewed' if skew_val<-1 else 'approximately symmetric'})."
            )

        with col_stats:
            st.markdown("**Descriptive Statistics**")
            stats_df = pd.DataFrame({
                "Statistic": ["Mean","Median","Std Dev","Min","Max","Skewness","Kurtosis"],
                "Value": [
                    f"{series.mean():.3f}", f"{series.median():.3f}",
                    f"{series.std():.3f}",  f"{series.min():.3f}",
                    f"{series.max():.3f}",  f"{skew_val:.3f}", f"{kurt_val:.3f}",
                ]
            })
            st.dataframe(stats_df, hide_index=True, use_container_width=True)

    st.divider()

    st.markdown("### 🌡️ Full Correlation Heatmap")
    num_df = df[numeric_cols]
    corr   = num_df.corr()
    mask   = np.triu(np.ones_like(corr, dtype=bool))

    fig, ax = plt.subplots(figsize=(14, 10))
    fig.patch.set_alpha(0)
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f",
        cmap="coolwarm", linewidths=0.4, linecolor="#333355",
        annot_kws={"size": 6, "color": "#FFFFFF"}, ax=ax,
        vmin=-1, vmax=1,
    )
    style_ax(ax, title="Pearson Correlation Matrix — All Numerical Features")
    ax.tick_params(axis='x', colors="#CCCCCC", labelcolor="#FFFFFF", rotation=45)
    ax.tick_params(axis='y', colors="#CCCCCC", labelcolor="#FFFFFF", rotation=0)
    # Colorbar text
    cbar = ax.collections[0].colorbar
    cbar.ax.yaxis.set_tick_params(color="#CCCCCC", labelcolor="#FFFFFF")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="#FFFFFF")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption(
        "Upper triangle masked for clarity. Warm colours (red) = strong positive correlation; "
        "cool colours (blue) = negative correlation."
    )


# ═══════════════════════════════════════════════
# TAB B — EXPLORATORY ANALYSIS
# ═══════════════════════════════════════════════
with tabs[1]:
    st.markdown("## 🔍 Exploratory Analysis")
    st.markdown("Interactively explore feature relationships. Use the controls below to customise the scatter plot.")
    st.divider()

    ctrl1, ctrl2, ctrl3 = st.columns(3)
    with ctrl1:
        x_ax = st.selectbox("X-axis feature:", numeric_cols, index=0, key="eda_x")
    with ctrl2:
        default_y = 1 if len(numeric_cols) > 1 else 0
        y_ax = st.selectbox("Y-axis feature:", numeric_cols, index=default_y, key="eda_y")
    with ctrl3:
        cat_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
        colour_options = ["(none)"] + cat_cols
        if 'consumption_level' in df.columns:
            colour_options = ["(none)", "consumption_level"] + [c for c in cat_cols if c != "consumption_level"]
        colour_by = st.selectbox("Colour by (categorical):", colour_options, key="eda_colour")

    show_trend = st.checkbox("Show linear trend line", value=True)

    with st.expander("🔎 Filter data range (zoom into a sub-population)", expanded=False):
        filter_col = st.selectbox("Filter column:", numeric_cols, key="eda_filter_col")
        fmin   = float(df[filter_col].min())
        fmax   = float(df[filter_col].max())
        frange = st.slider(f"Range of {filter_col}:", min_value=fmin, max_value=fmax,
                           value=(fmin, fmax), key="eda_slider")
        plot_df = df[(df[filter_col] >= frange[0]) & (df[filter_col] <= frange[1])]
        st.caption(f"Showing {len(plot_df):,} of {len(df):,} rows after filter.")

    st.divider()

    if x_ax == y_ax:
        st.warning("⚠️ Please select two different features for X and Y axes.")
    else:
        plot_sample = plot_df.sample(min(3000, len(plot_df)), random_state=42)

        fig, ax = plt.subplots(figsize=(10, 6))
        fig.patch.set_alpha(0)

        hue_col = None if colour_by == "(none)" else (colour_by if colour_by in plot_sample.columns else None)
        sns.scatterplot(
            data=plot_sample, x=x_ax, y=y_ax,
            hue=hue_col, palette="viridis" if hue_col else None,
            alpha=0.45, s=18, ax=ax,
            color=GREEN if hue_col is None else None,
        )

        if show_trend:
            valid = plot_sample[[x_ax, y_ax]].dropna()
            if len(valid) > 2:
                m, b = np.polyfit(valid[x_ax], valid[y_ax], 1)
                xs   = np.linspace(valid[x_ax].min(), valid[x_ax].max(), 200)
                ax.plot(xs, m*xs + b, color=ORANGE, lw=2, ls="--", label=f"Trend (slope={m:.3f})")

        r_val = plot_sample[[x_ax, y_ax]].corr().iloc[0, 1]
        style_ax(ax, title=f"{y_ax}  vs  {x_ax}   (Pearson r = {r_val:.3f})",
                 xlabel=x_ax, ylabel=y_ax)

        if hue_col or show_trend:
            leg = ax.legend(fontsize=9)
            if leg:
                leg.get_frame().set_facecolor("#1a1a2e")
                leg.get_frame().set_edgecolor("#555555")
                for text in leg.get_texts():
                    text.set_color("#FFFFFF")

        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.caption(
            f"Scatter of **{y_ax}** vs **{x_ax}** "
            f"({'with' if show_trend else 'without'} trend). "
            f"Pearson r = {r_val:.3f}. Sampled up to 3,000 points."
        )

        if 'consumption_level' in df.columns:
            st.divider()
            st.markdown("### 📦 Feature Distribution by Consumption Level")
            box_col = st.selectbox("Feature to compare across classes:", numeric_cols, key="box_col")

            fig2, ax2 = plt.subplots(figsize=(8, 4))
            fig2.patch.set_alpha(0)
            sns.boxplot(data=df, x='consumption_level', y=box_col,
                        palette=["#5DCAA5","#7F77DD","#D85A30"], ax=ax2)
            style_ax(ax2, title=f"{box_col} by Consumption Level Class",
                     xlabel="Consumption Level", ylabel=box_col)
            plt.tight_layout()
            st.pyplot(fig2)
            plt.close(fig2)
            st.caption(
                f"Box plot showing how **{box_col}** differs across Low / Medium / High classes. "
                "Well-separated boxes indicate a strong discriminating feature."
            )


# ═══════════════════════════════════════════════
# TAB C — MODEL PREDICTION
# ═══════════════════════════════════════════════
with tabs[2]:
    st.markdown("## 🤖 Model Prediction Simulator")
    st.markdown(
        "Adjust the sensor inputs below. All remaining features are held at their **training-set mean** "
        "as a neutral baseline. Both models predict simultaneously."
    )
    st.divider()

    if hasattr(scaler, 'feature_names_in_'):
        expected_features = list(scaler.feature_names_in_)
    else:
        expected_features = numeric_cols.copy()

    TARGET_COLS = {'Appliances','log_appliances','consumption_level',
                   'consumption_level_enc','cluster','plot_cluster'}

    input_data = {
        col: float(df[col].mean()) if col in df.columns else 0.0
        for col in expected_features
    }
    ui_cols = [c for c in expected_features if c not in TARGET_COLS]

    st.markdown("### 🎛️ Sensor Input Controls")
    st.caption("Sliders show the full observed range. Default value = training-set mean.")

    slider_cols = st.columns(3)
    for i, col in enumerate(ui_cols[:9]):
        col_min  = float(df[col].min())  if col in df.columns else 0.0
        col_max  = float(df[col].max())  if col in df.columns else 100.0
        col_mean = float(df[col].mean()) if col in df.columns else 50.0
        label    = col.replace("_"," ").replace("RH","Humidity").replace("T_out","Outside Temp")
        input_data[col] = slider_cols[i % 3].slider(
            label, min_value=col_min, max_value=col_max, value=col_mean, key=f"slider_{col}"
        )

    st.divider()
    predict_btn = st.button("⚡ Predict Energy State", type="primary", use_container_width=True)

    if predict_btn:
        try:
            input_df     = pd.DataFrame([input_data])[expected_features]
            input_scaled = scaler.transform(input_df)

            reg_pred  = reg_model.predict(input_scaled)[0]
            cls_pred  = cls_model.predict(input_scaled)[0]
            cls_proba = cls_model.predict_proba(input_scaled)[0]

            CLASS_MAP = {
                0: ('Low Load',    '🟢', 'success'),
                1: ('Medium Load', '🟡', 'warning'),
                2: ('High Load',   '🔴', 'error'),
            }
            label, icon, sev = CLASS_MAP.get(cls_pred, ('Unknown','❓','info'))

            st.divider()
            st.markdown("### 📊 Prediction Results")

            r1, r2 = st.columns(2)
            r1.metric("🔌 Predicted Consumption", f"{reg_pred:.2f} Wh",
                      delta=f"{reg_pred - df['Appliances'].mean():.1f} Wh vs avg"
                            if 'Appliances' in df.columns else None)
            if sev == 'success':
                r2.success(f"{icon} **Predicted State: {label}**")
            elif sev == 'warning':
                r2.warning(f"{icon} **Predicted State: {label}**")
            else:
                r2.error(f"{icon} **Predicted State: {label}**")

            st.markdown("#### Class Probability Breakdown")
            labels_list = ['Low Load','Medium Load','High Load'][:len(cls_proba)]
            prob_df = pd.DataFrame({"Class": labels_list, "Probability": cls_proba}).set_index("Class")
            st.bar_chart(prob_df, color=ACCENT, use_container_width=True)
            st.caption("Bar chart showing the model's confidence for each state. Taller bars = higher confidence.")

            # Horizontal probability chart
            fig_p, ax_p = plt.subplots(figsize=(7, 3))
            fig_p.patch.set_alpha(0)
            colours = [GREEN, ACCENT, ORANGE][:len(cls_proba)]
            bars = ax_p.barh(labels_list, cls_proba, color=colours, height=0.45)
            for bar, prob in zip(bars, cls_proba):
                ax_p.text(prob + 0.01, bar.get_y() + bar.get_height()/2,
                          f"{prob*100:.1f}%", va='center',
                          fontsize=10, fontweight='bold', color="#FFFFFF")
            ax_p.set_xlim(0, 1.15)
            style_ax(ax_p, title="Predicted Class Probabilities", xlabel="Probability")
            plt.tight_layout()
            st.pyplot(fig_p)
            plt.close(fig_p)

        except Exception as e:
            st.error(f"Prediction error: {e}")


# ═══════════════════════════════════════════════
# TAB D — CLUSTER EXPLORER
# ═══════════════════════════════════════════════
with tabs[3]:
    st.markdown("## 🗂️ Cluster Explorer")
    st.markdown(
        "K-Means discovered natural operating regimes **without** using the consumption labels. "
        "Select a cluster to highlight it and inspect what makes it distinctive."
    )
    st.divider()

    if 'cluster' not in df.columns:
        st.warning("⚠️ No `cluster` column found. Did you attach cluster labels in Phase 8 before exporting?")
        st.stop()

    try:
        cluster_ids   = sorted(df['cluster'].dropna().unique().astype(int).tolist())
        num_df_cl     = df.select_dtypes(include=['number'])
        if 'cluster' not in num_df_cl.columns:
            num_df_cl = pd.concat([num_df_cl, df[['cluster']]], axis=1)

        cluster_means = num_df_cl.groupby('cluster').mean()
        overall_means = num_df_cl.drop(columns=['cluster'], errors='ignore').mean()

        sel_cluster = st.selectbox(
            "Select a cluster to highlight:",
            options=cluster_ids,
            format_func=lambda x: f"Cluster {x}",
            key="cluster_sel"
        )

        st.divider()

        # ── PCA scatter ───────────────────────────
        st.markdown("### 🔵 PCA Scatter — All Clusters")
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler as SKScaler

        feat_cols = [c for c in num_df_cl.columns if c != 'cluster']
        X_pca_raw = num_df_cl[feat_cols].dropna()
        pca_idx   = X_pca_raw.index

        sk_sc  = SKScaler()
        X_sc   = sk_sc.fit_transform(X_pca_raw)
        pca    = PCA(n_components=2, random_state=42)
        coords = pca.fit_transform(X_sc)
        var_exp= pca.explained_variance_ratio_

        pca_df = pd.DataFrame(coords, columns=["PC1","PC2"], index=pca_idx)
        pca_df['cluster'] = df.loc[pca_idx, 'cluster'].values

        fig_pca, ax_pca = plt.subplots(figsize=(10, 6))
        fig_pca.patch.set_alpha(0)

        palette_full = sns.color_palette("viridis", len(cluster_ids))
        for cid, col in zip(cluster_ids, palette_full):
            sub = pca_df[pca_df['cluster'] == cid]
            if cid == sel_cluster:
                ax_pca.scatter(sub["PC1"], sub["PC2"], color=col, alpha=0.7,
                               s=22, label=f"Cluster {cid} ★ (selected)", zorder=3)
            else:
                ax_pca.scatter(sub["PC1"], sub["PC2"], color="#444466", alpha=0.25,
                               s=10, zorder=1)

        for cid, col in zip(cluster_ids, palette_full):
            cx = pca_df[pca_df['cluster'] == cid][["PC1","PC2"]].mean()
            ax_pca.scatter(cx["PC1"], cx["PC2"], marker="*", s=280,
                           color=col, edgecolors="#CCCCCC", linewidths=0.8,
                           zorder=5, label=f"Centroid {cid}")

        style_ax(ax_pca,
                 title=(f"PCA Projection — Cluster {sel_cluster} highlighted\n"
                        f"(PC1 = {var_exp[0]*100:.1f}% variance, PC2 = {var_exp[1]*100:.1f}% variance)"),
                 xlabel=f"PC1 ({var_exp[0]*100:.1f}% variance explained)",
                 ylabel=f"PC2 ({var_exp[1]*100:.1f}% variance explained)")

        leg = ax_pca.legend(fontsize=8, loc="best")
        if leg:
            leg.get_frame().set_facecolor("#1a1a2e")
            leg.get_frame().set_edgecolor("#555555")
            for text in leg.get_texts():
                text.set_color("#FFFFFF")

        plt.tight_layout()
        st.pyplot(fig_pca)
        plt.close(fig_pca)
        st.caption(
            f"PCA scatter. Cluster **{sel_cluster}** shown in full colour; others greyed out. "
            "★ markers indicate cluster centroids projected into PCA space."
        )

        st.divider()

        # ── Comparison table ──────────────────────
        st.markdown(f"### 📊 Cluster {sel_cluster} — Feature Comparison vs Overall Mean")
        sel_means  = cluster_means.loc[sel_cluster] if sel_cluster in cluster_means.index else overall_means
        comparison = pd.DataFrame({
            f"Cluster {sel_cluster} Mean": sel_means,
            "Overall Mean": overall_means,
        }).round(3)
        comparison["Delta"]  = (comparison[f"Cluster {sel_cluster} Mean"] - comparison["Overall Mean"]).round(3)
        comparison["% Diff"] = ((comparison["Delta"] / overall_means.replace(0, np.nan)) * 100).round(1).astype(str) + "%"
        st.dataframe(comparison.drop(index=['cluster'], errors='ignore'), use_container_width=True)

        # ── Delta bar chart ───────────────────────
        st.markdown(f"### 📐 What Makes Cluster {sel_cluster} Distinctive?")
        delta_series = comparison["Delta"].drop(index=['cluster'], errors='ignore').sort_values()
        if len(delta_series) > 15:
            delta_series = pd.concat([delta_series.head(7), delta_series.tail(8)])

        fig_d, ax_d = plt.subplots(figsize=(10, 5))
        fig_d.patch.set_alpha(0)
        bar_colours = [ORANGE if v < 0 else GREEN for v in delta_series.values]
        ax_d.barh(delta_series.index, delta_series.values, color=bar_colours, height=0.55)
        ax_d.axvline(0, color="#CCCCCC", lw=1, ls="--", alpha=0.7)
        style_ax(ax_d,
                 title=f"Cluster {sel_cluster}: Feature Deviation from Overall Mean",
                 xlabel="Delta (Cluster Mean − Overall Mean)")
        ax_d.tick_params(axis='y', labelcolor="#FFFFFF")
        plt.tight_layout()
        st.pyplot(fig_d)
        plt.close(fig_d)
        st.caption(
            f"Green bars = above average; orange bars = below average for Cluster **{sel_cluster}**. "
            "Longer bars indicate the most distinguishing features."
        )

        st.divider()
        st.markdown("### 🗃️ All Cluster Average Feature Values")
        st.dataframe(cluster_means.round(3), use_container_width=True)
        st.caption("Each row = one cluster; each column = mean feature value for that cluster's members.")

    except Exception as e:
        st.error(f"Cluster Explorer error: {e}")