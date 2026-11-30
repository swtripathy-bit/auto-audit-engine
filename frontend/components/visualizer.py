"""
Plotly Visualization Components for Streamlit Dashboard.
Generates interactive charts for distribution overlays, correlation heatmaps, and target class distributions.
"""

from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def plot_distribution_diff(
    raw_df: pd.DataFrame,
    clean_df: pd.DataFrame,
    column: str,
    capped_info: Optional[Dict[str, Any]] = None
) -> go.Figure:
    """
    Renders side-by-side Before vs After histograms and boxplots for a numeric column,
    illustrating the impact of IQR winsorization and imputation.
    """
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=(f"Before: Raw '{column}'", f"After: Cleaned '{column}'"),
        shared_yaxes=False,
    )

    raw_series = raw_df[column].dropna()
    clean_series = clean_df[column].dropna()

    # Before (Raw)
    fig.add_trace(
        go.Histogram(
            x=raw_series,
            name="Raw",
            marker_color="#ef4444",
            opacity=0.75,
            nbinsx=35,
        ),
        row=1, col=1
    )

    # After (Cleaned)
    fig.add_trace(
        go.Histogram(
            x=clean_series,
            name="Cleaned",
            marker_color="#10b981",
            opacity=0.75,
            nbinsx=35,
        ),
        row=1, col=2
    )

    # Add vertical dashed lines for IQR capping bounds if available
    if capped_info:
        lower = capped_info.get("lower_bound")
        upper = capped_info.get("upper_bound")
        if lower is not None and upper is not None:
            fig.add_vline(x=lower, line_dash="dash", line_color="#f59e0b", row=1, col=2,
                          annotation_text=f"Lower {round(lower, 1)}", annotation_position="top left")
            fig.add_vline(x=upper, line_dash="dash", line_color="#f59e0b", row=1, col=2,
                          annotation_text=f"Upper {round(upper, 1)}", annotation_position="top right")

    fig.update_layout(
        title_text=f"Distribution Impact Analysis: '{column}' (Raw vs Winsorized)",
        template="plotly_white",
        showlegend=False,
        height=380,
        margin=dict(l=40, r=40, t=60, b=40),
    )
    return fig


def plot_correlation_heatmap(
    df: pd.DataFrame,
    flagged_pairs: Optional[List[Dict[str, Any]]] = None
) -> go.Figure:
    """
    Generates an interactive correlation heatmap for numeric features.
    """
    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.shape[1] < 2:
        fig = go.Figure()
        fig.add_annotation(text="Insufficient numeric columns for correlation matrix", showarrow=False)
        return fig

    corr_matrix = numeric_df.corr(method="pearson").round(2)

    fig = px.imshow(
        corr_matrix,
        text_auto=True,
        aspect="auto",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title="Pairwise Pearson Correlation Matrix",
    )
    fig.update_layout(
        template="plotly_white",
        height=450,
        margin=dict(l=40, r=40, t=60, b=40),
    )
    return fig


def plot_class_imbalance(target_profile: Dict[str, Any]) -> go.Figure:
    """
    Renders a donut chart illustrating target class distribution and minority percentage.
    """
    counts = target_profile.get("class_counts", {})
    labels = list(counts.keys())
    values = list(counts.values())

    fig = go.Figure(
        data=[
            go.Pie(
                labels=[f"Class {lbl}" for lbl in labels],
                values=values,
                hole=0.45,
                marker=dict(colors=["#3b82f6", "#f43f5e", "#10b981", "#f59e0b"]),
                textinfo="label+percent",
                hoverinfo="label+value+percent",
            )
        ]
    )
    severity = target_profile.get("imbalance_severity", "balanced").capitalize()
    ratio = target_profile.get("imbalance_ratio", "1:1")

    fig.update_layout(
        title_text=f"Target Distribution: {severity} Imbalance ({ratio})",
        template="plotly_white",
        height=380,
        margin=dict(l=20, r=20, t=60, b=20),
    )
    return fig
