"""
Streamlit Web Dashboard for the Autonomous Data Auditing & ML-Readiness Engine.
Provides interactive Before vs After KPI scorecards, Plotly distribution overlays,
Gemini AI executive risk reports, and one-click sanitized CSV exports.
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
import pandas as pd

from backend.app.core.ingestion import load_dataset
from backend.app.core.cleaner import DataCleaner
from backend.app.core.profiler import MLReadinessProfiler
from backend.app.core.insight_agent import InsightAgent
from frontend.components.visualizer import (
    plot_distribution_diff,
    plot_correlation_heatmap,
    plot_class_imbalance,
)

# -----------------------------------------------------------------------------
# Streamlit App Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="AutoAudit: ML-Readiness Engine",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1e293b;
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
        padding: 1rem;
        text-align: center;
    }
    .metric-val {
        font-size: 1.8rem;
        font-weight: 700;
        color: #0f172a;
    }
    .metric-lbl {
        font-size: 0.85rem;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .grade-badge-a { background-color: #dcfce7; color: #15803d; padding: 0.3rem 0.8rem; border-radius: 9999px; font-weight: 700; }
    .grade-badge-b { background-color: #dbeafe; color: #1d4ed8; padding: 0.3rem 0.8rem; border-radius: 9999px; font-weight: 700; }
    .grade-badge-c { background-color: #fef9c3; color: #a16207; padding: 0.3rem 0.8rem; border-radius: 9999px; font-weight: 700; }
    .grade-badge-f { background-color: #fee2e2; color: #b91c1c; padding: 0.3rem 0.8rem; border-radius: 9999px; font-weight: 700; }
    .risk-pill {
        background-color: #fff1f2;
        border: 1px solid #fecdd3;
        border-radius: 6px;
        padding: 0.5rem 0.8rem;
        margin-bottom: 0.4rem;
        font-size: 0.9rem;
        color: #9f1239;
    }
</style>
""", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Helper: FastAPI Backend Probe
# -----------------------------------------------------------------------------
API_BASE_URL = "http://127.0.0.1:8000/api/v1"

def check_backend_health():
    try:
        res = requests.get(f"{API_BASE_URL}/health", timeout=1.0)
        if res.status_code == 200:
            return True, res.json()
    except Exception:
        pass
    return False, None


# -----------------------------------------------------------------------------
# Sidebar Configuration
# -----------------------------------------------------------------------------
st.sidebar.title("⚙️ Engine Controls")

is_online, health_data = check_backend_health()
if is_online:
    gemini_status = "Connected 🟢" if health_data.get("gemini_configured") else "Local Fallback 🟡"
    st.sidebar.success(f"FastAPI Backend: Online 🟢\n\nGemini API: {gemini_status}")
else:
    st.sidebar.info("FastAPI Backend: Offline (Running in Standalone Local Mode) 💡")

st.sidebar.markdown("---")
st.sidebar.subheader("Demo Datasets")
use_sample = st.sidebar.button("📂 Load 'Messy Churn' Benchmark", use_container_width=True)

st.sidebar.markdown("---")
with st.sidebar.expander("🛠️ Advanced Cleaning Parameters", expanded=False):
    null_threshold = st.slider("High-Null Drop Ratio", min_value=0.20, max_value=0.90, value=0.50, step=0.05,
                               help="Columns with missing values exceeding this threshold are dropped.")
    iqr_multiplier = st.slider("IQR Outlier Multiplier", min_value=1.0, max_value=3.0, value=1.5, step=0.1,
                               help="Tukey boxplot outlier boundary: [Q1 - k*IQR, Q3 + k*IQR]. Default 1.5.")
    auto_cast = st.checkbox("Auto-cast Dates & Numerics", value=True)
    drop_dups = st.checkbox("Prune Exact Duplicates", value=True)


# -----------------------------------------------------------------------------
# Main Header
# -----------------------------------------------------------------------------
st.markdown('<div class="main-header">🛡️ Autonomous Data Auditing & ML-Readiness Engine</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Deterministic Data Hygiene (Imputation, Winsorization, VIF) + Zero-PII Gemini Reasoning Layer</div>', unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Data Ingestion Source
# -----------------------------------------------------------------------------
raw_df: pd.DataFrame | None = None
uploaded_filename: str = ""

uploaded_file = st.file_uploader(
    "Upload a raw dataset to audit (.csv, .xlsx, .tsv):",
    type=["csv", "xlsx", "tsv", "txt"],
    help="Upload your dataset. Files are processed locally or streamed directly to the audit engine."
)

if use_sample:
    sample_path = Path(__file__).resolve().parent.parent / "sample_data" / "messy_churn.csv"
    if sample_path.exists():
        raw_df, _ = load_dataset(sample_path)
        uploaded_filename = "messy_churn.csv"
        st.session_state["raw_df"] = raw_df
        st.session_state["filename"] = uploaded_filename
        st.success(f"Loaded synthetic benchmark dataset: `{uploaded_filename}` ({raw_df.shape[0]} rows, {raw_df.shape[1]} columns)")
    else:
        st.error("Sample dataset not found on disk. Please run the sample generator.")

elif uploaded_file is not None:
    try:
        raw_df, _ = load_dataset(uploaded_file.getvalue(), filename=uploaded_file.name)
        uploaded_filename = uploaded_file.name
        st.session_state["raw_df"] = raw_df
        st.session_state["filename"] = uploaded_filename
    except Exception as e:
        st.error(f"Error reading uploaded file: {e}")

elif "raw_df" in st.session_state:
    raw_df = st.session_state["raw_df"]
    uploaded_filename = st.session_state.get("filename", "dataset.csv")


# -----------------------------------------------------------------------------
# Audit Execution
# -----------------------------------------------------------------------------
if raw_df is not None:
    st.markdown("---")
    col_tgt, col_btn = st.columns([3, 1])

    with col_tgt:
        all_cols = ["(None / Unsupervised)"] + list(raw_df.columns)
        default_idx = all_cols.index("churn") if "churn" in all_cols else 0
        target_choice = st.selectbox(
            "Select Target Variable (Optional — enables class balance & leakage diagnostics):",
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

            # 1. Cleaner Execution
            cleaner = DataCleaner(
                null_drop_threshold=null_threshold,
                iqr_multiplier=iqr_multiplier,
                drop_duplicates=drop_dups,
                auto_cast_types=auto_cast,
            )
            clean_df, clean_report = cleaner.clean(raw_df)

            # 2. Profiler Execution
            profiler = MLReadinessProfiler()
            profile_report = profiler.profile(clean_df, target_column=selected_target)

            # 3. Insight Agent Execution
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
# Results Presentation
# -----------------------------------------------------------------------------
if "audit_results" in st.session_state and raw_df is not None:
    results = st.session_state["audit_results"]
    clean_df = results["clean_df"]
    clean_report = results["clean_report"]
    profile_report = results["profile_report"]
    narrative_data = results["narrative"]
    elapsed_t = results["elapsed_t"]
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
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-lbl">Initial Shape</div>
            <div class="metric-val">{clean_report['initial_shape']['rows']} × {clean_report['initial_shape']['columns']}</div>
        </div>
        """, unsafe_allow_html=True)

    with kpi2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-lbl">Sanitized Shape</div>
            <div class="metric-val">{clean_report['final_shape']['rows']} × {clean_report['final_shape']['columns']}</div>
        </div>
        """, unsafe_allow_html=True)

    with kpi3:
        initial_nulls = clean_report['initial_null_cells']
        final_nulls = clean_report['final_null_cells']
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-lbl">Nulls Resolved</div>
            <div class="metric-val" style="color: #10b981;">{initial_nulls} ➔ {final_nulls}</div>
        </div>
        """, unsafe_allow_html=True)

    with kpi4:
        outliers_dict = clean_report.get("outliers_capped", {})
        total_outliers_capped = sum(v.get("total_capped", 0) for v in outliers_dict.values())
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-lbl">Outliers Clipped (IQR)</div>
            <div class="metric-val" style="color: #f59e0b;">{total_outliers_capped}</div>
        </div>
        """, unsafe_allow_html=True)

    with kpi5:
        dups = clean_report.get("duplicates_dropped", 0)
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-lbl">Duplicates Pruned</div>
            <div class="metric-val" style="color: #3b82f6;">{dups}</div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")

    # 3. AI Executive Narrative Card
    st.subheader("🧠 Gemini Executive Risk Narrative & Preprocessing Roadmap")
    with st.container(border=True):
        st.markdown(narrative_data.get("narrative_markdown", "No narrative available."))

    st.write("")

    # 4. Interactive Visual Diagnostics Tabs
    st.subheader("📊 Statistical Diagnostics & Data Quality Visualizer")
    tab_dist, tab_corr, tab_target, tab_clean_log = st.tabs([
        "📈 Distribution Impact (IQR Outliers)",
        "🔥 Multicollinearity & Correlations",
        "🎯 Target Balance & Leakage",
        "📋 Data Hygiene Audit Log"
    ])

    with tab_dist:
        numeric_cols = list(clean_df.select_dtypes(include=["number"]).columns)
        if target_col in numeric_cols:
            numeric_cols.remove(target_col)

        if numeric_cols:
            sel_col = st.selectbox("Select feature to inspect distribution changes:", options=numeric_cols, index=0)
            capped_meta = clean_report.get("outliers_capped", {}).get(sel_col)
            fig_dist = plot_distribution_diff(raw_df, clean_df, sel_col, capped_info=capped_meta)
            st.plotly_chart(fig_dist, use_container_width=True)

            col_skew, col_kurt = st.columns(2)
            dist_info = profile_report.get("distribution_profile", {}).get(sel_col, {})
            with col_skew:
                st.metric("Skewness (Fisher-Pearson)", dist_info.get("skewness", "N/A"),
                          help="Normal is ~0. |skew| > 1.5 indicates severe skewness requiring Yeo-Johnson/Log transform.")
            with col_kurt:
                st.metric("Excess Kurtosis", dist_info.get("excess_kurtosis", "N/A"),
                          help="Normal is ~0. >3.0 indicates fat tails / heavy outlier propensity.")
        else:
            st.info("No continuous numeric features found for distribution plotting.")

    with tab_corr:
        fig_corr = plot_correlation_heatmap(clean_df)
        st.plotly_chart(fig_corr, use_container_width=True)

        flagged_pairs = profile_report.get("correlation_profile", [])
        if flagged_pairs:
            st.warning(f"⚠️ Found {len(flagged_pairs)} feature pairs with severe redundancy (|r| > 0.85):")
            for pair in flagged_pairs:
                st.markdown(f"- **{pair['feature_1']}** & **{pair['feature_2']}** (Pearson $r = {pair['pearson_r']}$) ➔ *{pair['action']}*")
        else:
            st.success("✅ No collinear feature pairs exceeding $|r| > 0.85$ were detected.")

        vif_info = profile_report.get("vif_profile", {})
        high_vif = [c for c, d in vif_info.items() if d.get("risk_flag")]
        if high_vif:
            st.error(f"🚨 Features with severe Variance Inflation Factor (VIF > 5.0): {', '.join(high_vif)}")

    with tab_target:
        target_info = profile_report.get("target_profile")
        if target_info and target_info.get("type") == "classification":
            col_t1, col_t2 = st.columns([1, 1])
            with col_t1:
                fig_t = plot_class_imbalance(target_info)
                st.plotly_chart(fig_t, use_container_width=True)
            with col_t2:
                st.markdown("#### Target Classification Health")
                st.markdown(f"- **Class Counts:** `{target_info.get('class_counts')}`")
                st.markdown(f"- **Imbalance Ratio:** **{target_info.get('imbalance_ratio')}** ({target_info.get('minority_percentage')} minority)")
                st.markdown(f"- **Shannon Entropy:** `{target_info.get('normalized_entropy')}` (1.0 is perfectly balanced)")
                st.markdown(f"- **Recommended Metrics:** `{', '.join(target_info.get('recommended_metrics', []))}`")
                st.info(target_info.get("remedy", ""))
        elif target_info:
            st.markdown(f"**Regression Target Mean:** {target_info.get('mean')} • **Std:** {target_info.get('std')} • **Skewness:** {target_info.get('skewness')}")
        else:
            st.info("No target column was designated for this audit. Target diagnostics skipped.")

        leakage_info = profile_report.get("id_leakage", [])
        if leakage_info:
            st.markdown("#### 🛡️ High-Cardinality ID Leakage Flags")
            for item in leakage_info:
                st.markdown(f'<div class="risk-pill"><strong>{item["column"]}</strong>: {item["reason"]} ➔ <em>{item["action"]}</em></div>', unsafe_allow_html=True)

    with tab_clean_log:
        st.markdown("#### Cleaning Engine Detailed Execution Ledger")
        st.json(clean_report)

    # 5. Data Inspector & Export
    st.write("")
    st.subheader("💾 Export Sanitized Dataset")
    tab_view_clean, tab_view_raw = st.tabs(["Preview Cleaned Data (First 100 Rows)", "Preview Raw Data"])
    with tab_view_clean:
        st.dataframe(clean_df.head(100), use_container_width=True)
    with tab_view_raw:
        st.dataframe(raw_df.head(100), use_container_width=True)

    csv_buffer = io.StringIO()
    clean_df.to_csv(csv_buffer, index=False)
    csv_bytes = csv_buffer.getvalue().encode("utf-8")

    st.download_button(
        label="📥 Download Sanitized CSV Dataset",
        data=csv_bytes,
        file_name=f"sanitized_{uploaded_filename}",
        mime="text/csv",
        type="primary"
    )
