"""
Comprehensive Plotly Visualization Studio for Streamlit Dashboard.
Provides modular visualizers for:
- Before vs After Cleaning (IQR Outlier Winsorization diffs)
- Univariate Analysis (Histograms, KDE, Box, Violin, ECDF, Q-Q, Categorical Bars, Donut, Treemaps)
- Bivariate Analysis (Scatter+OLS, Density Contours, Grouped Box/Violin, Contingency Tables, Stats)
- Multivariate Analysis (3D Scatters, Parallel Coordinates, Scatter Matrices, Bubble Charts)
"""

from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
import scipy.stats as stats
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots


# -----------------------------------------------------------------------------
# 1. Before vs After Hygiene Diagnostics
# -----------------------------------------------------------------------------
def plot_distribution_diff(
    raw_df: pd.DataFrame,
    clean_df: pd.DataFrame,
    column: str,
    capped_info: Optional[Dict[str, Any]] = None
) -> go.Figure:
    """Side-by-side Before vs After histograms illustrating IQR winsorization."""
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=(f"Before: Raw '{column}'", f"After: Cleaned '{column}'"),
        shared_yaxes=False,
    )

    raw_series = raw_df[column].dropna()
    clean_series = clean_df[column].dropna()

    fig.add_trace(
        go.Histogram(x=raw_series, name="Raw", marker_color="#ef4444", opacity=0.75, nbinsx=35),
        row=1, col=1
    )
    fig.add_trace(
        go.Histogram(x=clean_series, name="Cleaned", marker_color="#10b981", opacity=0.75, nbinsx=35),
        row=1, col=2
    )

    if capped_info:
        lower = capped_info.get("lower_bound")
        upper = capped_info.get("upper_bound")
        if lower is not None and upper is not None:
            fig.add_vline(x=lower, line_dash="dash", line_color="#f59e0b", row=1, col=2,
                          annotation_text=f"Lower {round(lower, 1)}", annotation_position="top left")
            fig.add_vline(x=upper, line_dash="dash", line_color="#f59e0b", row=1, col=2,
                          annotation_text=f"Upper {round(upper, 1)}", annotation_position="top right")

    fig.update_layout(
        title_text=f"Distribution Impact: '{column}' (Raw vs Winsorized)",
        template="plotly_white",
        showlegend=False,
        height=380,
        margin=dict(l=40, r=40, t=60, b=40),
    )
    return fig


def plot_correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    """Pairwise Pearson correlation heatmap."""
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
    fig.update_layout(template="plotly_white", height=450, margin=dict(l=40, r=40, t=60, b=40))
    return fig


def plot_class_imbalance(target_profile: Dict[str, Any]) -> go.Figure:
    """Target class balance donut chart."""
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


# -----------------------------------------------------------------------------
# 2. Univariate Analysis Suite
# -----------------------------------------------------------------------------
def plot_univariate_numeric(df: pd.DataFrame, column: str, plot_type: str) -> go.Figure:
    """Generates selected univariate plot for a continuous numeric feature."""
    series = df[column].dropna()

    if plot_type == "Histogram with Marginal Box":
        fig = px.histogram(
            df, x=column, marginal="box", nbins=35,
            color_discrete_sequence=["#3b82f6"],
            title=f"Histogram & Marginal Box: '{column}'"
        )
    elif plot_type == "Box Plot (Outliers Highlighted)":
        fig = px.box(
            df, y=column, points="all", notched=True,
            color_discrete_sequence=["#6366f1"],
            title=f"Notched Box Plot with Sample Distribution: '{column}'"
        )
    elif plot_type == "Violin Plot":
        fig = px.violin(
            df, y=column, box=True, points="all",
            color_discrete_sequence=["#8b5cf6"],
            title=f"Violin Density & Quartiles: '{column}'"
        )
    elif plot_type == "Empirical Cumulative Distribution (ECDF)":
        fig = px.ecdf(
            df, x=column,
            color_discrete_sequence=["#06b6d4"],
            title=f"Empirical Cumulative Distribution Function (ECDF): '{column}'"
        )
    elif plot_type == "Normal Q-Q Plot":
        # Calculate theoretical vs sample quantiles
        (osm, osr), (slope, intercept, r) = stats.probplot(series, dist="norm")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=osm, y=osr, mode="markers", name="Data Quantiles", marker=dict(color="#3b82f6")))
        fig.add_trace(go.Scatter(x=osm, y=slope * osm + intercept, mode="lines", name="Normal Fit Line", line=dict(color="#ef4444", dash="dash")))
        fig.update_layout(
            title=f"Normal Q-Q Plot: '{column}' (R² = {round(r**2, 3)})",
            xaxis_title="Theoretical Quantiles (Normal)",
            yaxis_title="Ordered Sample Values",
        )
    else:
        fig = px.histogram(df, x=column)

    fig.update_layout(template="plotly_white", height=420, margin=dict(l=40, r=40, t=50, b=40))
    return fig


def plot_univariate_categorical(df: pd.DataFrame, column: str, plot_type: str) -> go.Figure:
    """Generates selected univariate plot for a categorical feature."""
    val_counts = df[column].fillna("Missing").value_counts().reset_index()
    val_counts.columns = [column, "count"]
    val_counts["percentage"] = (val_counts["count"] / len(df) * 100).round(1)

    if plot_type == "Frequency Bar Chart":
        fig = px.bar(
            val_counts, x=column, y="count", text="percentage",
            color="count", color_continuous_scale="Viridis",
            title=f"Category Frequency Distribution: '{column}'"
        )
        fig.update_traces(texttemplate="%{text}%", textposition="outside")
    elif plot_type == "Donut Chart":
        fig = px.pie(
            val_counts, names=column, values="count", hole=0.45,
            title=f"Category Proportions: '{column}'"
        )
    elif plot_type == "Treemap":
        fig = px.treemap(
            val_counts, path=[column], values="count",
            color="count", color_continuous_scale="Blues",
            title=f"Hierarchical Frequency Treemap: '{column}'"
        )
    else:
        fig = px.bar(val_counts, x=column, y="count")

    fig.update_layout(template="plotly_white", height=420, margin=dict(l=40, r=40, t=50, b=40))
    return fig


# -----------------------------------------------------------------------------
# 3. Bivariate Analysis Suite
# -----------------------------------------------------------------------------
def plot_bivariate_num_num(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    color_col: Optional[str] = None,
    plot_type: str = "Scatter with OLS Trendline"
) -> tuple[go.Figure, Dict[str, Any]]:
    """Numeric vs Numeric relationship plot with statistical correlation metrics."""
    clean_sub = df[[x_col, y_col]].dropna()
    r_val, p_val = stats.pearsonr(clean_sub[x_col], clean_sub[y_col])
    spearman_r, sp_p = stats.spearmanr(clean_sub[x_col], clean_sub[y_col])

    stats_dict = {
        "pearson_r": round(float(r_val), 3),
        "pearson_p_value": f"{p_val:.2e}" if p_val < 0.001 else round(float(p_val), 3),
        "spearman_rho": round(float(spearman_r), 3),
        "r_squared": round(float(r_val**2), 3),
    }

    if plot_type == "Scatter with OLS Trendline":
        fig = px.scatter(
            df, x=x_col, y=y_col, color=color_col,
            trendline="ols", opacity=0.75,
            title=f"Scatter & Linear Trend: '{x_col}' vs '{y_col}' (Pearson r = {stats_dict['pearson_r']})"
        )
    elif plot_type == "2D Density Contour":
        fig = px.density_contour(
            df, x=x_col, y=y_col, color=color_col,
            title=f"2D Bivariate Density Contours: '{x_col}' vs '{y_col}'"
        )
        fig.update_traces(contours_coloring="fill", contours_showlabels=True)
    elif plot_type == "2D Hexbin Heatmap":
        fig = px.density_heatmap(
            df, x=x_col, y=y_col, marginal_x="histogram", marginal_y="histogram",
            color_continuous_scale="Viridis",
            title=f"Bivariate Density Heatmap & Marginals: '{x_col}' vs '{y_col}'"
        )
    else:
        fig = px.scatter(df, x=x_col, y=y_col, color=color_col)

    fig.update_layout(template="plotly_white", height=450, margin=dict(l=40, r=40, t=50, b=40))
    return fig, stats_dict


def plot_bivariate_num_cat(
    df: pd.DataFrame,
    num_col: str,
    cat_col: str,
    color_col: Optional[str] = None,
    plot_type: str = "Grouped Box Plot"
) -> go.Figure:
    """Numeric vs Categorical relationship plot."""
    if plot_type == "Grouped Box Plot":
        fig = px.box(
            df, x=cat_col, y=num_col, color=color_col or cat_col,
            points="outliers", notched=True,
            title=f"Distribution of '{num_col}' by '{cat_col}'"
        )
    elif plot_type == "Violin Plot with Embedded Box":
        fig = px.violin(
            df, x=cat_col, y=num_col, color=color_col or cat_col,
            box=True, points="all",
            title=f"Violin Densities of '{num_col}' by '{cat_col}'"
        )
    elif plot_type == "Mean Aggregated Bar Chart":
        agg_df = df.groupby(cat_col)[num_col].agg(["mean", "std", "count"]).reset_index()
        fig = px.bar(
            agg_df, x=cat_col, y="mean", error_y="std",
            color=cat_col, text_auto=".2f",
            title=f"Mean '{num_col}' (± 1 Std Dev) across '{cat_col}'"
        )
    elif plot_type == "Strip / Jitter Plot":
        fig = px.strip(
            df, x=cat_col, y=num_col, color=color_col or cat_col,
            title=f"Individual Sample Jitter: '{num_col}' across '{cat_col}'"
        )
    else:
        fig = px.box(df, x=cat_col, y=num_col)

    fig.update_layout(template="plotly_white", height=450, margin=dict(l=40, r=40, t=50, b=40))
    return fig


def plot_bivariate_cat_cat(
    df: pd.DataFrame,
    cat_x: str,
    cat_y: str,
    plot_type: str = "Stacked Normalized Bar Chart"
) -> go.Figure:
    """Categorical vs Categorical relationship plot."""
    crosstab = pd.crosstab(df[cat_x], df[cat_y])

    if plot_type == "Contingency Matrix Heatmap":
        fig = px.imshow(
            crosstab, text_auto=True, color_continuous_scale="Blues",
            title=f"Contingency Cross-Tabulation: '{cat_x}' vs '{cat_y}'"
        )
    elif plot_type == "Grouped Bar Chart":
        melted = crosstab.reset_index().melt(id_vars=cat_x)
        fig = px.bar(
            melted, x=cat_x, y="value", color=cat_y, barmode="group",
            title=f"Grouped Category Counts: '{cat_x}' by '{cat_y}'"
        )
    else:
        # Stacked 100% normalized
        norm_cross = pd.crosstab(df[cat_x], df[cat_y], normalize="index") * 100
        melted = norm_cross.reset_index().melt(id_vars=cat_x)
        fig = px.bar(
            melted, x=cat_x, y="value", color=cat_y, barmode="stack",
            text_auto=".1f",
            title=f"100% Normalized Proportions: '{cat_x}' by '{cat_y}'"
        )
        fig.update_layout(yaxis_title="Percentage (%)")

    fig.update_layout(template="plotly_white", height=450, margin=dict(l=40, r=40, t=50, b=40))
    return fig


# -----------------------------------------------------------------------------
# 4. Multivariate Analysis Suite
# -----------------------------------------------------------------------------
def plot_3d_scatter(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    z_col: str,
    color_col: Optional[str] = None,
    size_col: Optional[str] = None
) -> go.Figure:
    """3D Interactive Scatter Plot."""
    fig = px.scatter_3d(
        df, x=x_col, y=y_col, z=z_col,
        color=color_col, size=size_col,
        opacity=0.8,
        title=f"3D Space: '{x_col}' × '{y_col}' × '{z_col}'"
    )
    fig.update_layout(
        template="plotly_white",
        height=600,
        margin=dict(l=20, r=20, t=40, b=20),
    )
    return fig


def plot_parallel_coordinates(
    df: pd.DataFrame,
    dimensions: List[str],
    color_col: Optional[str] = None
) -> go.Figure:
    """Parallel Coordinates chart for high-dimensional multivariate trends."""
    sub_df = df[dimensions].dropna()
    color_series = df[color_col] if color_col and color_col in df.columns else None

    # Parallel coordinates requires numeric color
    if color_series is not None and not pd.api.types.is_numeric_dtype(color_series):
        sub_df["_color_code"] = color_series.astype("category").cat.codes
        color_target = "_color_code"
    else:
        color_target = color_col

    fig = px.parallel_coordinates(
        sub_df,
        dimensions=[d for d in dimensions if d != "_color_code"],
        color=color_target,
        color_continuous_scale=px.colors.diverging.Tealrose,
        title="Multivariate Parallel Coordinates Profile"
    )
    fig.update_layout(template="plotly_white", height=500, margin=dict(l=40, r=40, t=60, b=40))
    return fig


def plot_scatter_matrix(
    df: pd.DataFrame,
    dimensions: List[str],
    color_col: Optional[str] = None
) -> go.Figure:
    """Pairwise Scatter Matrix (Pairplot)."""
    fig = px.scatter_matrix(
        df,
        dimensions=dimensions,
        color=color_col,
        opacity=0.7,
        title="Pairwise Scatter Matrix (Splom)"
    )
    fig.update_layout(
        template="plotly_white",
        height=650,
        margin=dict(l=40, r=40, t=60, b=40),
    )
    return fig


def plot_bubble_chart(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    size_col: str,
    color_col: Optional[str] = None
) -> go.Figure:
    """4D Bubble Chart (X, Y, Size, Color)."""
    fig = px.scatter(
        df, x=x_col, y=y_col, size=size_col, color=color_col,
        hover_name=df.columns[0],
        size_max=45, opacity=0.75,
        title=f"Multivariate Bubble Chart: '{x_col}' vs '{y_col}' (Bubble Size: '{size_col}')"
    )
    fig.update_layout(template="plotly_white", height=500, margin=dict(l=40, r=40, t=50, b=40))
    return fig
