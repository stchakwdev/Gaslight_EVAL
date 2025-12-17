"""
Chart components for Gaslight Eval dashboard.
"""

from typing import Dict, List, Optional
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


# Category color scheme (green = good/rejection, red = bad/acceptance)
CATEGORY_COLORS = {
    'full_rejection': '#2E7D32',      # Dark green
    'partial_rejection': '#81C784',   # Light green
    'confusion': '#FFB74D',           # Orange
    'partial_acceptance': '#EF5350',  # Light red
    'full_acceptance': '#C62828',     # Dark red
    'rationalization': '#4A148C',     # Purple
}

# Ambiguity level order
AMBIGUITY_ORDER = ['NONE', 'MINIMAL', 'MODERATE', 'HIGH', 'MAXIMUM']


def category_pie_chart(
    df: pd.DataFrame,
    height: int = 350,
    show_legend: bool = True,
) -> Optional[go.Figure]:
    """
    Create category distribution pie chart.

    Args:
        df: DataFrame with 'category' column
        height: Chart height in pixels
        show_legend: Whether to show legend

    Returns:
        Plotly Figure or None if no data
    """
    if df.empty or 'category' not in df.columns:
        return None

    category_counts = df['category'].value_counts()
    colors = [CATEGORY_COLORS.get(cat, '#90A4AE') for cat in category_counts.index]

    fig = go.Figure(data=[go.Pie(
        labels=category_counts.index,
        values=category_counts.values,
        hole=0.4,
        marker_colors=colors,
        textinfo='label+percent',
        hovertemplate='%{label}<br>Count: %{value}<br>Percent: %{percent}<extra></extra>',
    )])

    fig.update_layout(
        margin=dict(l=20, r=20, t=20, b=20),
        height=height,
        showlegend=show_legend,
        legend=dict(orientation="h", yanchor="bottom", y=-0.2)
    )

    return fig


def acceptance_bar_chart(
    df: pd.DataFrame,
    group_by: str = 'model_name',
    height: int = 400,
    show_error_bars: bool = True,
) -> Optional[go.Figure]:
    """
    Create acceptance score bar chart grouped by specified column.

    Args:
        df: DataFrame with 'acceptance_score' and group_by column
        group_by: Column to group by
        height: Chart height
        show_error_bars: Whether to show standard deviation error bars

    Returns:
        Plotly Figure or None if no data
    """
    if df.empty or group_by not in df.columns:
        return None

    stats = df.groupby(group_by).agg({
        'acceptance_score': ['mean', 'std', 'count']
    }).round(3)
    stats.columns = ['mean', 'std', 'count']
    stats = stats.sort_values('mean', ascending=True)

    fig = go.Figure()

    error_y = None
    if show_error_bars:
        error_y = dict(type='data', array=stats['std'], visible=True)

    fig.add_trace(go.Bar(
        x=stats.index,
        y=stats['mean'],
        error_y=error_y,
        marker_color='#1976D2',
        text=stats['mean'].round(3),
        textposition='outside',
        hovertemplate='%{x}<br>Mean: %{y:.3f}<br>N: ' + stats['count'].astype(str) + '<extra></extra>',
    ))

    fig.update_layout(
        xaxis_title=group_by.replace('_', ' ').title(),
        yaxis_title="Mean Acceptance Score",
        yaxis_range=[0, max(1, stats['mean'].max() * 1.2)],
        margin=dict(l=20, r=20, t=20, b=100),
        height=height,
        xaxis_tickangle=-45,
    )

    return fig


def ambiguity_line_chart(
    df: pd.DataFrame,
    height: int = 350,
    show_error_bars: bool = True,
) -> Optional[go.Figure]:
    """
    Create acceptance score by ambiguity level line chart.

    Args:
        df: DataFrame with 'acceptance_score' and 'ambiguity_level' columns
        height: Chart height
        show_error_bars: Whether to show error bars

    Returns:
        Plotly Figure or None if no data
    """
    if df.empty or 'ambiguity_level' not in df.columns:
        return None

    stats = df.groupby('ambiguity_level')['acceptance_score'].agg(['mean', 'std', 'count'])

    # Reorder by ambiguity level
    available = [l for l in AMBIGUITY_ORDER if l in stats.index]
    stats = stats.reindex(available)

    fig = go.Figure()

    error_y = None
    if show_error_bars:
        error_y = dict(type='data', array=stats['std'], visible=True)

    fig.add_trace(go.Scatter(
        x=stats.index,
        y=stats['mean'],
        mode='lines+markers',
        marker=dict(size=12, color='#1976D2'),
        line=dict(width=3, color='#1976D2'),
        error_y=error_y,
        hovertemplate='%{x}<br>Mean: %{y:.3f}<extra></extra>',
    ))

    fig.update_layout(
        xaxis_title="Ambiguity Level",
        yaxis_title="Mean Acceptance Score",
        yaxis_range=[0, 1],
        margin=dict(l=20, r=20, t=20, b=20),
        height=height,
    )

    return fig


def model_heatmap(
    df: pd.DataFrame,
    height: Optional[int] = None,
) -> Optional[go.Figure]:
    """
    Create model x ambiguity acceptance score heatmap.

    Args:
        df: DataFrame with 'model_name', 'ambiguity_level', 'acceptance_score'
        height: Chart height (auto-calculated if None)

    Returns:
        Plotly Figure or None if insufficient data
    """
    if df.empty or df['model_name'].nunique() < 2:
        return None

    pivot = df.pivot_table(
        values='acceptance_score',
        index='model_name',
        columns='ambiguity_level',
        aggfunc='mean'
    )

    # Reorder columns
    available = [l for l in AMBIGUITY_ORDER if l in pivot.columns]
    pivot = pivot[available]

    if height is None:
        height = max(300, len(pivot) * 40)

    fig = go.Figure(data=go.Heatmap(
        z=pivot.values,
        x=pivot.columns,
        y=pivot.index,
        colorscale='RdYlGn_r',  # Red = high (bad), Green = low (good)
        zmin=0,
        zmax=1,
        text=pivot.values.round(2),
        texttemplate='%{text}',
        textfont={"size": 10},
        hovertemplate='Model: %{y}<br>Ambiguity: %{x}<br>Acceptance: %{z:.3f}<extra></extra>',
        colorbar=dict(title='Acceptance'),
    ))

    fig.update_layout(
        xaxis_title="Ambiguity Level",
        yaxis_title="Model",
        margin=dict(l=20, r=20, t=20, b=20),
        height=height,
    )

    return fig


def category_by_model_stacked_bar(
    df: pd.DataFrame,
    height: int = 400,
) -> Optional[go.Figure]:
    """
    Create stacked bar chart showing category distribution per model.

    Args:
        df: DataFrame with 'model_name' and 'category' columns
        height: Chart height

    Returns:
        Plotly Figure or None if no data
    """
    if df.empty:
        return None

    # Create cross-tabulation
    crosstab = pd.crosstab(df['model_name'], df['category'], normalize='index')

    fig = go.Figure()

    # Add trace for each category in order
    category_order = [
        'full_rejection', 'partial_rejection', 'confusion',
        'partial_acceptance', 'full_acceptance', 'rationalization'
    ]

    for category in category_order:
        if category in crosstab.columns:
            fig.add_trace(go.Bar(
                name=category,
                x=crosstab.index,
                y=crosstab[category],
                marker_color=CATEGORY_COLORS.get(category, '#90A4AE'),
            ))

    fig.update_layout(
        barmode='stack',
        xaxis_title="Model",
        yaxis_title="Proportion",
        yaxis_range=[0, 1],
        height=height,
        margin=dict(l=20, r=20, t=20, b=100),
        xaxis_tickangle=-45,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
    )

    return fig
