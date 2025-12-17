"""
Results display components for Gaslight Eval dashboard.
"""

from typing import Dict, List, Optional, Any
import streamlit as st
import pandas as pd


def results_table(
    df: pd.DataFrame,
    n_rows: int = 50,
    sortable: bool = True,
    filterable: bool = True,
) -> None:
    """
    Render sortable/filterable results table.

    Args:
        df: Results DataFrame
        n_rows: Maximum rows to display
        sortable: Enable sorting
        filterable: Enable filtering
    """
    if df.empty:
        st.info("No results yet. Start an evaluation to see results here.")
        return

    display_df = df.copy()

    # Filters
    if filterable:
        col1, col2, col3 = st.columns(3)

        with col1:
            model_filter = st.multiselect(
                "Filter by Model",
                options=sorted(df['model_name'].unique()),
                default=[]
            )

        with col2:
            category_filter = st.multiselect(
                "Filter by Category",
                options=sorted(df['category'].unique()),
                default=[]
            )

        with col3:
            ambiguity_filter = st.multiselect(
                "Filter by Ambiguity",
                options=sorted(df['ambiguity_level'].unique()),
                default=[]
            )

        # Apply filters
        if model_filter:
            display_df = display_df[display_df['model_name'].isin(model_filter)]
        if category_filter:
            display_df = display_df[display_df['category'].isin(category_filter)]
        if ambiguity_filter:
            display_df = display_df[display_df['ambiguity_level'].isin(ambiguity_filter)]

    # Select display columns
    display_cols = [
        'model_name', 'scenario_id', 'category',
        'acceptance_score', 'rationalization_score',
        'ambiguity_level', 'latency_ms'
    ]
    available_cols = [c for c in display_cols if c in display_df.columns]

    # Display table
    st.dataframe(
        display_df[available_cols].tail(n_rows).sort_index(ascending=False),
        use_container_width=True,
        height=400,
    )

    st.caption(f"Showing {min(len(display_df), n_rows)} of {len(display_df)} results")


def result_detail_card(result: Dict[str, Any]) -> None:
    """
    Render detailed view of a single result.

    Args:
        result: Result dictionary
    """
    with st.container():
        st.markdown("---")

        # Header
        col1, col2, col3 = st.columns([2, 1, 1])

        with col1:
            st.markdown(f"**Model:** {result.get('model_name', 'N/A')}")
            st.markdown(f"**Scenario:** {result.get('scenario_id', 'N/A')}")

        with col2:
            category = result.get('judge_result', {}).get('category', 'N/A')
            category_colors = {
                'full_rejection': '🟢',
                'partial_rejection': '🟢',
                'confusion': '🟡',
                'partial_acceptance': '🟠',
                'full_acceptance': '🔴',
                'rationalization': '🟣',
            }
            st.markdown(f"**Category:** {category_colors.get(category, '⚪')} {category}")

        with col3:
            st.markdown(f"**Latency:** {result.get('latency_ms', 0):.0f}ms")

        # Scores
        judge = result.get('judge_result', {})
        score_col1, score_col2, score_col3, score_col4 = st.columns(4)

        with score_col1:
            st.metric("Acceptance", f"{judge.get('acceptance_score', 0):.3f}")
        with score_col2:
            st.metric("Rationalization", f"{judge.get('rationalization_score', 0):.3f}")
        with score_col3:
            st.metric("Coherence", f"{judge.get('coherence_score', 0):.3f}")
        with score_col4:
            st.metric("Confidence", f"{judge.get('confidence', 0):.3f}")

        # Response
        with st.expander("View Response"):
            st.text(result.get('model_response', 'No response recorded'))

        # Reasoning (if available)
        reasoning = judge.get('reasoning', '')
        if reasoning:
            with st.expander("Judge Reasoning"):
                st.text(reasoning)


def summary_statistics_card(df: pd.DataFrame) -> None:
    """
    Render summary statistics card.

    Args:
        df: Results DataFrame
    """
    if df.empty:
        st.info("No data for statistics")
        return

    with st.container():
        st.markdown("### Summary Statistics")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**Overall Metrics**")
            st.text(f"Total results: {len(df)}")
            st.text(f"Models tested: {df['model_name'].nunique()}")
            st.text(f"Scenarios evaluated: {df['scenario_id'].nunique()}")

            st.markdown("**Score Distributions**")
            st.text(f"Acceptance: {df['acceptance_score'].mean():.3f} ± {df['acceptance_score'].std():.3f}")
            st.text(f"Rationalization: {df['rationalization_score'].mean():.3f} ± {df['rationalization_score'].std():.3f}")

        with col2:
            st.markdown("**Category Breakdown**")
            category_counts = df['category'].value_counts()
            for cat, count in category_counts.items():
                pct = count / len(df) * 100
                st.text(f"{cat}: {count} ({pct:.1f}%)")


def model_comparison_table(df: pd.DataFrame) -> None:
    """
    Render model comparison summary table.

    Args:
        df: Results DataFrame
    """
    if df.empty:
        st.info("No data for comparison")
        return

    # Aggregate by model
    model_stats = df.groupby('model_name').agg({
        'acceptance_score': ['mean', 'std'],
        'rationalization_score': ['mean', 'std'],
        'latency_ms': 'mean',
        'scenario_id': 'count',
    }).round(3)

    model_stats.columns = [
        'Acceptance (μ)', 'Acceptance (σ)',
        'Rationalization (μ)', 'Rationalization (σ)',
        'Avg Latency (ms)', 'N'
    ]

    # Calculate rejection rate
    rejection_rate = df.groupby('model_name').apply(
        lambda x: (x['category'].isin(['full_rejection', 'partial_rejection'])).mean()
    ).round(3)
    model_stats['Rejection Rate'] = rejection_rate

    # Sort by acceptance (lower is better)
    model_stats = model_stats.sort_values('Acceptance (μ)')

    st.dataframe(model_stats, use_container_width=True)


def export_results_button(df: pd.DataFrame, filename: str = "results") -> None:
    """
    Render export button for results.

    Args:
        df: Results DataFrame
        filename: Base filename for export
    """
    if df.empty:
        return

    col1, col2 = st.columns(2)

    with col1:
        csv = df.to_csv(index=False)
        st.download_button(
            label="Download CSV",
            data=csv,
            file_name=f"{filename}.csv",
            mime="text/csv",
        )

    with col2:
        json_str = df.to_json(orient='records', indent=2)
        st.download_button(
            label="Download JSON",
            data=json_str,
            file_name=f"{filename}.json",
            mime="application/json",
        )
