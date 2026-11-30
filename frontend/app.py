"""
Streamlit Web Command Center for the Autonomous Data Auditing & ML-Readiness Engine.
Features:
- Deterministic Data Hygiene & Statistical ML-Readiness Profiling
- Zero-PII Gemini Executive Risk Reports
- Interactive Graph Studio (Univariate, Bivariate, Multivariate Plotly analysis)
- Sweetviz Before-vs-After HTML Report Generator
- D-Tale Interactive Data Studio & Grid Server
- One-click Sanitized Dataset Export
"""

from __future__ import annotations
import sys
import io
import time
from pathlib import Path

# Ensure project root is on sys.path so 'backend' and 'frontend' are always discoverable
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import requests
import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np

from backend.app.core.ingestion import load_dataset
from backend.app.core.cleaner import DataCleaner
from backend.app.core.profiler import MLReadinessProfiler
from backend.app.core.insight_agent import InsightAgent
from frontend.components.visualizer import (
    plot_distribution_diff,
    plot_correlation_heatmap,
    plot_class_imbalance,
    plot_univariate_numeric,
    plot_univariate_categorical,
    plot_bivariate_num_num,
    plot_bivariate_num_cat,
    plot_bivariate_cat_cat,
    plot_3d_scatter,
    plot_parallel_coordinates,
    plot_scatter_matrix,
    plot_bubble_chart,
)

# -----------------------------------------------------------------------------
# Streamlit App Configuration & Styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="AutoAudit: ML-Readiness & EDA Studio",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 800;
        color: #0f172a;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #64748b;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 0.9rem;
        text-align: center;
    }
    .metric-val {
        font-size: 1.7rem;
        font-weight: 700;
        color: #0f172a;
    }
    .metric-lbl {
        font-size: 0.8rem;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .grade-badge-a { background-color: #dcfce7; color: #15803d; padding: 0.3rem 0.8rem; border-radius: 9999px; font-weight: 700; }
    .grade-badge-b { background-color: #dbeafe; color: #1d4ed8; padding: 0.3rem 0.8rem; border-radius: 9999px; font-weight: 700; }
    .grade-badge-c { background-color: #fef9c3; color: #a16207; padding: 0.3rem 0.8rem; border-radius: 9999px; font-weight: 700; }
    .grade-badge-f { background-color: #fee2e2; color: #b91c1c; padding: 0.3rem 0.8rem; border-radius: 9999px; font-weight: 700; }
    .stat-box {
        background-color: #f1f5f9;
        border-left: 4px solid #3b82f6;
        padding: 0.8rem 1rem;
        border-radius: 4px;
        margin-bottom: 1rem;
        font-size: 0.95rem;
    }
</style>
""", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Sidebar Configuration
# -----------------------------------------------------------------------------
st.sidebar.title("⚙️ Engine Controls")

API_BASE_URL = "http://127.0.0.1:8000/api/v1"
def check_backend_health():
    try:
        res = requests.get(f"{API_BASE_URL}/health", timeout=1.0)
        if res.status_code == 200:
            return True, res.json()
    except Exception:
        pass
    return False, None

is_online, health_data = check_backend_health()
if is_online:
    gemini_status = "Connected 🟢" if health_data.get("gemini_configured") else "Local Fallback 🟡"
    st.sidebar.success(f"FastAPI Backend: Online 🟢\n\nGemini API: {gemini_status}")
else:
    st.sidebar.info("FastAPI: Standalone Local Mode 💡")

st.sidebar.markdown("---")
st.sidebar.subheader("Benchmark Datasets")
use_sample_churn = st.sidebar.button("📂 Messy Churn (Classification)", use_container_width=True)
use_sample_housing = st.sidebar.button("🏠 Collinear Housing (Regression)", use_container_width=True)

st.sidebar.markdown("---")
with st.sidebar.expander("🛠️ Advanced Cleaning Parameters", expanded=False):
    null_threshold = st.slider("High-Null Drop Ratio", 0.20, 0.90, 0.50, 0.05)
    iqr_multiplier = st.slider("IQR Outlier Multiplier", 1.0, 3.0, 1.5, 0.1)
    auto_cast = st.checkbox("Auto-cast Dates & Numerics", value=True)
    drop_dups = st.checkbox("Prune Exact Duplicates", value=True)


# -----------------------------------------------------------------------------
# Main Header
# -----------------------------------------------------------------------------
st.markdown('<div class="main-header">🛡️ Autonomous Data Auditing & ML-Readiness Engine</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Deterministic Data Hygiene + Statistical Profiling + Interactive EDA Studio + Gemini AI</div>', unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Dataset Selection
# -----------------------------------------------------------------------------
raw_df: pd.DataFrame | None = None
uploaded_filename: str = ""

uploaded_file = st.file_uploader(
    "Upload raw dataset to audit (.csv, .xlsx, .tsv):",
    type=["csv", "xlsx", "tsv", "txt"]
)

sample_dir = Path(__file__).resolve().parent.parent / "sample_data"

if use_sample_churn:
    path = sample_dir / "messy_churn.csv"
    if path.exists():
        raw_df, _ = load_dataset(path)
        uploaded_filename = "messy_churn.csv"
        st.session_state["raw_df"] = raw_df
        st.session_state["filename"] = uploaded_filename
        st.session_state.pop("audit_results", None)
        st.success(f"Loaded: `{uploaded_filename}` ({raw_df.shape[0]} rows, {raw_df.shape[1]} columns)")

elif use_sample_housing:
    path = sample_dir / "housing_collinear.csv"
    if path.exists():
        raw_df, _ = load_dataset(path)
        uploaded_filename = "housing_collinear.csv"
        st.session_state["raw_df"] = raw_df
        st.session_state["filename"] = uploaded_filename
        st.session_state.pop("audit_results", None)
        st.success(f"Loaded: `{uploaded_filename}` ({raw_df.shape[0]} rows, {raw_df.shape[1]} columns)")

elif uploaded_file is not None:
    try:
        raw_df, _ = load_dataset(uploaded_file.getvalue(), filename=uploaded_file.name)
        uploaded_filename = uploaded_file.name
        st.session_state["raw_df"] = raw_df
        st.session_state["filename"] = uploaded_filename
        st.session_state.pop("audit_results", None)
    except Exception as e:
        st.error(f"Error reading file: {e}")

elif "raw_df" in st.session_state:
    raw_df = st.session_state["raw_df"]
    uploaded_filename = st.session_state.get("filename", "dataset.csv")


# -----------------------------------------------------------------------------
# Audit Pipeline Trigger
# -----------------------------------------------------------------------------
if raw_df is not None:
    st.markdown("---")
    col_tgt, col_btn = st.columns([3, 1])

    with col_tgt:
        all_cols = ["(None / Unsupervised)"] + list(raw_df.columns)
        default_idx = 0
        for cand in ["churn", "price", "target"]:
            if cand in all_cols:
                default_idx = all_cols.index(cand)
                break

        target_choice = st.selectbox(
            "Select Target Variable (Optional — triggers class balance / regression diagnostics):",
            options=all_cols,
            index=default_idx
        )
        selected_target = None if target_choice == "(None / Unsupervised)" else target_choice

    with col_btn:
        st.write("")
        st.write("")
        run_audit = st.button("🚀 Run Autonomous Audit", type="primary", use_container_width=True)

    if run_audit:
        with st.spinner("Executing deterministic data hygiene & statistical ML-readiness profiling..."):
            start_t = time.perf_counter()

            # 1. Cleaner
            cleaner = DataCleaner(
                null_drop_threshold=null_threshold,
                iqr_multiplier=iqr_multiplier,
                drop_duplicates=drop_dups,
                auto_cast_types=auto_cast,
            )
            clean_df, clean_report = cleaner.clean(raw_df)

            # 2. Profiler
            profiler = MLReadinessProfiler()
            profile_report = profiler.profile(clean_df, target_column=selected_target)

            # 3. Insight Agent
            insight_agent = InsightAgent()
            narrative_data = insight_agent.generate_audit_narrative(clean_report, profile_report)

            elapsed_t = round(time.perf_counter() - start_t, 2)

            st.session_state["audit_results"] = {
                "clean_df": clean_df,
                "clean_report": clean_report,
                "profile_report": profile_report,
                "narrative": narrative_data,
                "elapsed_t": elapsed_t,
                "target": selected_target,
            }


# -----------------------------------------------------------------------------
# Presentation Layer: Tabs for Every Analysis Phase
# -----------------------------------------------------------------------------
if "audit_results" in st.session_state and raw_df is not None:
    results = st.session_state["audit_results"]
    clean_df: pd.DataFrame = results["clean_df"]
    clean_report: dict = results["clean_report"]
    profile_report: dict = results["profile_report"]
    narrative_data: dict = results["narrative"]
    elapsed_t: float = results["elapsed_t"]
    target_col = results["target"]

    st.markdown("---")

    # 1. Top Scorecard Banner
    score = profile_report.get("readiness_score", 80)
    grade = narrative_data.get("health_grade", "B")
    grade_class = f"grade-badge-{grade.lower()}" if grade.lower() in ["a", "b", "c", "f"] else "grade-badge-b"

    st.markdown(f"""
    <div style="display: flex; align-items: center; justify-content: space-between; background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 1rem 1.5rem; margin-bottom: 1.5rem;">
        <div>
            <h3 style="margin: 0; color: #0f172a;">Executive Health Verdict: <span class="{grade_class}">Grade {grade}</span></h3>
            <p style="margin: 0.3rem 0 0 0; color: #64748b;">ML-Readiness Score: <strong>{score} / 100</strong> • Audited in <strong>{elapsed_t}s</strong> ({narrative_data.get('status', 'ready')})</p>
        </div>
        <div style="text-align: right;">
            <span style="font-size: 0.85rem; color: #64748b; font-weight: 600;">ZERO-PII LLM AUDIT</span><br/>
            <span style="font-size: 0.85rem; color: #10b981;">0 Raw Rows Transmitted 🔒</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # 2. Executive KPI Cards
    kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
    with kpi1:
        st.markdown(f"""<div class="metric-card"><div class="metric-lbl">Initial Shape</div><div class="metric-val">{clean_report['initial_shape']['rows']} × {clean_report['initial_shape']['columns']}</div></div>""", unsafe_allow_html=True)
    with kpi2:
        st.markdown(f"""<div class="metric-card"><div class="metric-lbl">Sanitized Shape</div><div class="metric-val">{clean_report['final_shape']['rows']} × {clean_report['final_shape']['columns']}</div></div>""", unsafe_allow_html=True)
    with kpi3:
        initial_nulls = clean_report['initial_null_cells']
        final_nulls = clean_report['final_null_cells']
        st.markdown(f"""<div class="metric-card"><div class="metric-lbl">Nulls Resolved</div><div class="metric-val" style="color: #10b981;">{initial_nulls} ➔ {final_nulls}</div></div>""", unsafe_allow_html=True)
    with kpi4:
        outliers_dict = clean_report.get("outliers_capped", {})
        total_outliers_capped = sum(v.get("total_capped", 0) for v in outliers_dict.values())
        st.markdown(f"""<div class="metric-card"><div class="metric-lbl">Outliers Clipped (IQR)</div><div class="metric-val" style="color: #f59e0b;">{total_outliers_capped}</div></div>""", unsafe_allow_html=True)
    with kpi5:
        dups = clean_report.get("duplicates_dropped", 0)
        st.markdown(f"""<div class="metric-card"><div class="metric-lbl">Duplicates Pruned</div><div class="metric-val" style="color: #3b82f6;">{dups}</div></div>""", unsafe_allow_html=True)

    st.write("")

    # 3. AI Executive Narrative Card
    st.subheader("🧠 Gemini Executive Risk Narrative & Preprocessing Roadmap")
    with st.container(border=True):
        st.markdown(narrative_data.get("narrative_markdown", "No narrative generated."))

    st.write("")

    # -------------------------------------------------------------------------
    # Multi-Panel Interactive Exploration Studio
    # -------------------------------------------------------------------------
    st.subheader("📊 Interactive Analytical Studio & Deep-Dive Panels")
    tabs = st.tabs([
        "📈 Data Hygiene & Risks",
        "📊 Univariate Analysis",
        "🔍 Bivariate Analysis",
        "🌐 Multivariate Analysis",
        "🍬 Sweetviz Automated EDA",
        "🔬 D-Tale Interactive Grid",
        "💾 Data Inspection & Export"
    ])

    # -------------------------------------------------------------------------
    # TAB 1: Data Hygiene & Risks
    # -------------------------------------------------------------------------
    with tabs[0]:
        st.markdown("#### Deterministic Outlier Capping & Multicollinearity Flags")
        num_cols = list(clean_df.select_dtypes(include=[np.number]).columns)
        if target_col in num_cols:
            num_cols.remove(target_col)

        if num_cols:
            c1, c2 = st.columns([2, 1])
            with c1:
                sel_feature = st.selectbox("Select feature to review Before vs After Winsorization:", num_cols, index=0)
                capped_info = clean_report.get("outliers_capped", {}).get(sel_feature)
                fig_diff = plot_distribution_diff(raw_df, clean_df, sel_feature, capped_info)
                st.plotly_chart(fig_diff, use_container_width=True)

            with c2:
                st.markdown("##### Outlier & Skew Diagnostics")
                dist_meta = profile_report.get("distribution_profile", {}).get(sel_feature, {})
                st.metric("Skewness", dist_meta.get("skewness", "N/A"))
                st.metric("Excess Kurtosis", dist_meta.get("excess_kurtosis", "N/A"))
                st.info(f"**Recommended Action:** {dist_meta.get('recommended_transform', 'StandardScaler')}")
                if capped_info:
                    st.warning(f"Capped {capped_info['total_capped']} values ({capped_info['below_lower_capped']} below, {capped_info['above_upper_capped']} above).")

        st.markdown("---")
        st.plotly_chart(plot_correlation_heatmap(clean_df), use_container_width=True)

        # Flagged Risks
        risks = profile_report.get("critical_risks", [])
        if risks:
            st.warning("⚠️ Critical Identified Blockers:")
            for r in risks:
                st.markdown(f"- {r}")

    # -------------------------------------------------------------------------
    # TAB 2: Univariate Analysis Studio
    # -------------------------------------------------------------------------
    with tabs[1]:
        st.markdown("#### Univariate Analysis Studio — Single Feature Deep Dive")
        feature_choice = st.selectbox("Select Feature to Examine:", options=list(clean_df.columns), key="uni_feat")

        is_numeric = pd.api.types.is_numeric_dtype(clean_df[feature_choice])
        col_controls, col_stats = st.columns([3, 1])

        if is_numeric:
            with col_controls:
                plot_type = st.radio(
                    "Choose Visualization Type:",
                    options=[
                        "Histogram with Marginal Box",
                        "Box Plot (Outliers Highlighted)",
                        "Violin Plot",
                        "Empirical Cumulative Distribution (ECDF)",
                        "Normal Q-Q Plot",
                    ],
                    horizontal=True
                )
                fig_uni = plot_univariate_numeric(clean_df, feature_choice, plot_type)
                st.plotly_chart(fig_uni, use_container_width=True)

            with col_stats:
                st.markdown("##### Descriptive Statistics")
                s = clean_df[feature_choice].dropna()
                st.metric("Mean", round(float(s.mean()), 2))
                st.metric("Median", round(float(s.median()), 2))
                st.metric("Std Dev", round(float(s.std()), 2))
                st.metric("IQR Range", round(float(s.quantile(0.75) - s.quantile(0.25)), 2))
                st.metric("Skewness", round(float(s.skew()), 2))
                st.metric("Kurtosis", round(float(s.kurtosis()), 2))
        else:
            with col_controls:
                plot_type = st.radio(
                    "Choose Categorical Visualization:",
                    options=["Frequency Bar Chart", "Donut Chart", "Treemap"],
                    horizontal=True
                )
                fig_uni = plot_univariate_categorical(clean_df, feature_choice, plot_type)
                st.plotly_chart(fig_uni, use_container_width=True)

            with col_stats:
                st.markdown("##### Category Summary")
                s = clean_df[feature_choice].dropna()
                st.metric("Total Records", len(s))
                st.metric("Distinct Categories", s.nunique())
                mode_val = s.mode().iloc[0] if not s.empty else "N/A"
                st.metric("Mode (Most Frequent)", str(mode_val))

    # -------------------------------------------------------------------------
    # TAB 3: Bivariate Analysis Studio
    # -------------------------------------------------------------------------
    with tabs[2]:
        st.markdown("#### Bivariate Analysis Studio — Relationship Between Two Features")
        b1, b2, b3 = st.columns(3)
        with b1:
            feat_x = st.selectbox("Select Feature X (Horizontal Axis):", options=list(clean_df.columns), index=0, key="biv_x")
        with b2:
            default_y_idx = 1 if len(clean_df.columns) > 1 else 0
            feat_y = st.selectbox("Select Feature Y (Vertical Axis):", options=list(clean_df.columns), index=default_y_idx, key="biv_y")
        with b3:
            color_candidates = ["(None)"] + list(clean_df.columns)
            color_choice = st.selectbox("Group / Color By (Optional Hue):", color_candidates, index=0, key="biv_color")
            selected_color = None if color_choice == "(None)" else color_choice

        is_x_num = pd.api.types.is_numeric_dtype(clean_df[feat_x])
        is_y_num = pd.api.types.is_numeric_dtype(clean_df[feat_y])

        # Case 1: Numeric vs Numeric
        if is_x_num and is_y_num:
            biv_plot_type = st.radio(
                "Select Numeric Bivariate Plot:",
                options=["Scatter with OLS Trendline", "2D Density Contour", "2D Hexbin Heatmap"],
                horizontal=True
            )
            fig_biv, stats_biv = plot_bivariate_num_num(clean_df, feat_x, feat_y, color_col=selected_color, plot_type=biv_plot_type)

            st.markdown(f"""
            <div class="stat-box">
                📐 <strong>Statistical Relationship Metrics:</strong> &nbsp;&nbsp;
                <strong>Pearson r:</strong> {stats_biv['pearson_r']} (p = {stats_biv['pearson_p_value']}) &nbsp;|&nbsp;
                <strong>Spearman ρ:</strong> {stats_biv['spearman_rho']} &nbsp;|&nbsp;
                <strong>Linear R²:</strong> {stats_biv['r_squared']}
            </div>
            """, unsafe_allow_html=True)
            st.plotly_chart(fig_biv, use_container_width=True)

        # Case 2: Numeric vs Categorical
        elif (is_x_num and not is_y_num) or (not is_x_num and is_y_num):
            num_feat = feat_x if is_x_num else feat_y
            cat_feat = feat_y if is_x_num else feat_x

            biv_plot_type = st.radio(
                "Select Categorical-Numeric Plot:",
                options=["Grouped Box Plot", "Violin Plot with Embedded Box", "Mean Aggregated Bar Chart", "Strip / Jitter Plot"],
                horizontal=True
            )
            fig_biv = plot_bivariate_num_cat(clean_df, num_col=num_feat, cat_col=cat_feat, color_col=selected_color, plot_type=biv_plot_type)
            st.plotly_chart(fig_biv, use_container_width=True)

        # Case 3: Categorical vs Categorical
        else:
            biv_plot_type = st.radio(
                "Select Categorical Comparison Plot:",
                options=["Stacked Normalized Bar Chart", "Grouped Bar Chart", "Contingency Matrix Heatmap"],
                horizontal=True
            )
            fig_biv = plot_bivariate_cat_cat(clean_df, cat_x=feat_x, cat_y=feat_y, plot_type=biv_plot_type)
            st.plotly_chart(fig_biv, use_container_width=True)

    # -------------------------------------------------------------------------
    # TAB 4: Multivariate Analysis Studio
    # -------------------------------------------------------------------------
    with tabs[3]:
        st.markdown("#### Multivariate Analysis Studio — Exploring 3+ Dimensions Simultaneously")
        multi_type = st.radio(
            "Select Multivariate Technique:",
            options=["3D Scatter Space", "Parallel Coordinates Profile", "Pairwise Scatter Matrix (Pairplot)", "4D Bubble Chart"],
            horizontal=True
        )

        num_features = list(clean_df.select_dtypes(include=[np.number]).columns)

        if multi_type == "3D Scatter Space":
            if len(num_features) >= 3:
                m1, m2, m3, m4 = st.columns(4)
                with m1:
                    x3d = st.selectbox("3D Axis X:", num_features, index=0, key="3d_x")
                with m2:
                    y3d = st.selectbox("3D Axis Y:", num_features, index=1, key="3d_y")
                with m3:
                    z3d = st.selectbox("3D Axis Z:", num_features, index=2, key="3d_z")
                with m4:
                    c3d = st.selectbox("Color Hue:", ["(None)"] + list(clean_df.columns), index=0, key="3d_c")
                    c3d_val = None if c3d == "(None)" else c3d

                fig_3d = plot_3d_scatter(clean_df, x3d, y3d, z3d, color_col=c3d_val)
                st.plotly_chart(fig_3d, use_container_width=True)
            else:
                st.info("Requires at least 3 numeric columns for 3D scatter visualization.")

        elif multi_type == "Parallel Coordinates Profile":
            if len(num_features) >= 2:
                sel_dims = st.multiselect("Select Dimensions for Parallel Coordinates:", num_features, default=num_features[: min(5, len(num_features))])
                color_hue = st.selectbox("Color Dimension:", ["(None)"] + num_features, index=0, key="par_c")
                color_hue_val = None if color_hue == "(None)" else color_hue

                if len(sel_dims) >= 2:
                    fig_par = plot_parallel_coordinates(clean_df, sel_dims, color_col=color_hue_val)
                    st.plotly_chart(fig_par, use_container_width=True)
                else:
                    st.info("Please select at least 2 dimensions.")
            else:
                st.info("Insufficient numeric features for parallel coordinates.")

        elif multi_type == "Pairwise Scatter Matrix (Pairplot)":
            if len(num_features) >= 2:
                sel_dims = st.multiselect("Select Dimensions to cross-plot:", num_features, default=num_features[: min(4, len(num_features))], key="splom_dims")
                color_hue = st.selectbox("Color Feature:", ["(None)"] + list(clean_df.columns), index=0, key="splom_c")
                color_hue_val = None if color_hue == "(None)" else color_hue

                if len(sel_dims) >= 2:
                    fig_splom = plot_scatter_matrix(clean_df, sel_dims, color_col=color_hue_val)
                    st.plotly_chart(fig_splom, use_container_width=True)
                else:
                    st.info("Select at least 2 features.")
            else:
                st.info("Insufficient numeric features.")

        elif multi_type == "4D Bubble Chart":
            if len(num_features) >= 3:
                b1, b2, b3, b4 = st.columns(4)
                with b1:
                    bx = st.selectbox("Bubble X:", num_features, index=0, key="bub_x")
                with b2:
                    by = st.selectbox("Bubble Y:", num_features, index=1, key="bub_y")
                with b3:
                    bsize = st.selectbox("Bubble Size (Numeric):", num_features, index=2, key="bub_s")
                with b4:
                    bcolor = st.selectbox("Bubble Color:", ["(None)"] + list(clean_df.columns), index=0, key="bub_c")
                    bcolor_val = None if bcolor == "(None)" else bcolor

                # Ensure bubble size is strictly positive
                clean_bubble_df = clean_df.copy()
                if (clean_bubble_df[bsize] <= 0).any():
                    clean_bubble_df[bsize] = clean_bubble_df[bsize] - clean_bubble_df[bsize].min() + 1

                fig_bub = plot_bubble_chart(clean_bubble_df, bx, by, size_col=bsize, color_col=bcolor_val)
                st.plotly_chart(fig_bub, use_container_width=True)
            else:
                st.info("Requires at least 3 numeric features for bubble charts.")

    # -------------------------------------------------------------------------
    # TAB 5: Sweetviz Automated EDA Integration
    # -------------------------------------------------------------------------
    with tabs[4]:
        st.markdown("#### 🍬 Sweetviz Automated EDA Report Generator")
        st.markdown("Generate an interactive HTML audit comparing your **Raw Dataset** vs. **Cleaned Sanitized Dataset**.")

        col_sw_btn, col_sw_dl = st.columns([2, 1])
        with col_sw_btn:
            gen_sweetviz = st.button("🚀 Generate Sweetviz Comparison Report", type="primary")

        sweetviz_html_path = sample_dir / "sweetviz_audit_report.html"

        if gen_sweetviz:
            with st.spinner("Generating Sweetviz comparison report (analyzing raw vs sanitized data)..."):
                try:
                    import sweetviz as sv
                    # Compare raw vs cleaned
                    report = sv.compare(
                        [raw_df, "Raw Dataset"],
                        [clean_df, "Sanitized Cleaned Dataset"],
                        target_feat=target_col if target_col in clean_df.columns else None
                    )
                    report.show_html(filepath=str(sweetviz_html_path), open_browser=False)
                    st.success("Sweetviz report generated successfully!")
                except Exception as e:
                    st.error(f"Sweetviz generation encountered an issue: {e}")

        if sweetviz_html_path.exists():
            html_content = sweetviz_html_path.read_text(encoding="utf-8")
            st.download_button(
                label="📥 Download Sweetviz HTML Report",
                data=html_content,
                file_name="sweetviz_audit_report.html",
                mime="text/html"
            )
            st.markdown("##### Interactive Preview:")
            components.html(html_content, height=850, scrolling=True)
        else:
            st.info("Click 'Generate Sweetviz Comparison Report' above to build the full visual audit.")

    # -------------------------------------------------------------------------
    # TAB 6: D-Tale Interactive Grid Integration
    # -------------------------------------------------------------------------
    with tabs[5]:
        st.markdown("#### 🔬 D-Tale Interactive Data Grid Studio")
        st.markdown("Launch a local D-Tale instance to explore, filter, pivot, and interact with the sanitized dataset.")

        dtale_col1, dtale_col2 = st.columns([2, 1])
        with dtale_col1:
            start_dtale = st.button("🚀 Launch D-Tale Grid Session", type="primary")

        if start_dtale or "dtale_instance" in st.session_state:
            try:
                import dtale
                if "dtale_instance" not in st.session_state:
                    d = dtale.show(clean_df)
                    st.session_state["dtale_instance"] = d
                else:
                    d = st.session_state["dtale_instance"]

                dtale_url = d._url
                st.success(f"D-Tale is active! URL: [Open in New Tab]({dtale_url})")
                components.iframe(dtale_url, height=800, scrolling=True)
            except Exception as e:
                st.error(f"D-Tale startup issue: {e}")
        else:
            st.info("Click 'Launch D-Tale Grid Session' above to activate the embedded interactive grid.")

    # -------------------------------------------------------------------------
    # TAB 7: Data Inspection & Export
    # -------------------------------------------------------------------------
    with tabs[6]:
        st.markdown("#### 💾 Inspect & Export Sanitized Dataset")
        t_view_clean, t_view_raw = st.tabs(["Sanitized Clean Data (First 100 Rows)", "Original Raw Data (First 100 Rows)"])
        with t_view_clean:
            st.dataframe(clean_df.head(100), use_container_width=True)
        with t_view_raw:
            st.dataframe(raw_df.head(100), use_container_width=True)

        csv_buf = io.StringIO()
        clean_df.to_csv(csv_buf, index=False)
        st.download_button(
            label="📥 Download Sanitized CSV Dataset",
            data=csv_buf.getvalue().encode("utf-8"),
            file_name=f"sanitized_{uploaded_filename}",
            mime="text/csv",
            type="primary"
        )
