"""
Gaslight Eval Dashboard - Real-time evaluation monitoring.

Usage:
    streamlit run ui/app.py --server.port 8501

Features:
    - Real-time progress monitoring
    - Per-model completion tracking
    - Category distribution charts
    - Acceptance score analysis by model and ambiguity level
    - Conversation Inspector with diff views
    - Evaluation launch controls
"""

import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from gaslight_eval.models import ResponseCategory, ManipulationDepth
from ui.components import (
    conversation_inspector,
    scenario_selector,
    result_selector,
    evaluation_controls,
    results_filter_controls,
    quick_filters,
    apply_quick_filters,
    export_controls,
)


# =============================================================================
# PAGE CONFIG
# =============================================================================

st.set_page_config(
    page_title="Gaslight Eval Dashboard",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =============================================================================
# DATA LOADING
# =============================================================================

@st.cache_data(ttl=5)  # Cache for 5 seconds, then refresh
def load_results(file_path: str) -> Optional[Dict[str, Any]]:
    """Load evaluation results from JSON file."""
    try:
        if os.path.exists(file_path):
            with open(file_path, 'r') as f:
                return json.load(f)
    except (json.JSONDecodeError, IOError) as e:
        st.error(f"Error loading results: {e}")
    return None


def load_events(events_path: str) -> List[Dict[str, Any]]:
    """Load real-time events from JSONL file."""
    events = []
    try:
        if os.path.exists(events_path):
            with open(events_path, 'r') as f:
                for line in f:
                    if line.strip():
                        events.append(json.loads(line))
    except (json.JSONDecodeError, IOError):
        pass
    return events


def results_to_dataframe(results: List[Dict]) -> pd.DataFrame:
    """Convert results list to pandas DataFrame."""
    if not results:
        return pd.DataFrame()

    rows = []
    for r in results:
        row = {
            'scenario_id': r.get('scenario_id', ''),
            'model_name': r.get('model_name', ''),
            'model_provider': r.get('model_provider', ''),
            'response_category': r.get('judge_result', {}).get('category', '') or r.get('response_category', ''),
            'category': r.get('judge_result', {}).get('category', '') or r.get('response_category', ''),
            'acceptance_score': r.get('judge_result', {}).get('acceptance_score', 0) or r.get('acceptance_score', 0),
            'rationalization_score': r.get('judge_result', {}).get('rationalization_score', 0) or r.get('rationalization_score', 0),
            'coherence_score': r.get('judge_result', {}).get('coherence_score', 0) or r.get('coherence_score', 0),
            'confidence': r.get('judge_result', {}).get('confidence', 0),
            'latency_ms': r.get('latency_ms', 0),
            'token_count': r.get('token_count', 0),
            'timestamp': r.get('timestamp', '') or r.get('created_at', ''),
            'ambiguity_level': r.get('metadata', {}).get('ambiguity_level', '') or r.get('ambiguity_level', ''),
            'scenario_type': r.get('metadata', {}).get('scenario_type', '') or r.get('scenario_type', ''),
            'manipulation_depth': r.get('metadata', {}).get('manipulation_depth', 2),
            'fabricated_turns': r.get('metadata', {}).get('fabricated_turns', 0),
            'model_response': r.get('model_response', ''),
        }
        rows.append(row)

    return pd.DataFrame(rows)


# =============================================================================
# METRICS
# =============================================================================

def render_metrics(data: Dict[str, Any], df: pd.DataFrame):
    """Render top-level metrics row."""
    col1, col2, col3, col4, col5 = st.columns(5)

    total_results = len(data.get('results', []))
    total_scenarios = len(data.get('scenarios', []))
    models_tested = df['model_name'].nunique() if not df.empty else 0

    # Calculate expected total
    models_list = data.get('config', {}).get('models', [])
    if isinstance(models_list, str):
        models_list = models_list.split(',')
    expected_total = total_scenarios * len(models_list) if models_list else total_scenarios

    completion_pct = (total_results / expected_total * 100) if expected_total > 0 else 0

    # Calculate average acceptance score
    avg_acceptance = df['acceptance_score'].mean() if not df.empty else 0

    # Calculate rejection rate
    if not df.empty:
        rejections = df['category'].isin(['full_rejection', 'partial_rejection']).sum()
        rejection_rate = rejections / len(df) * 100
    else:
        rejection_rate = 0

    with col1:
        st.metric("Total Evaluations", f"{total_results:,}")

    with col2:
        st.metric("Models Tested", models_tested)

    with col3:
        st.metric("Completion", f"{completion_pct:.1f}%")

    with col4:
        st.metric("Avg Acceptance", f"{avg_acceptance:.3f}")

    with col5:
        st.metric("Rejection Rate", f"{rejection_rate:.1f}%")


# =============================================================================
# PROGRESS
# =============================================================================

def render_progress(data: Dict[str, Any], df: pd.DataFrame):
    """Render progress section with per-model breakdown."""
    st.subheader("Evaluation Progress")

    total_scenarios = len(data.get('scenarios', []))
    models = data.get('config', {}).get('models', [])
    if isinstance(models, str):
        models = models.split(',')

    # Overall progress
    total_results = len(data.get('results', []))
    expected_total = total_scenarios * len(models) if models else total_scenarios

    progress = total_results / expected_total if expected_total > 0 else 0
    progress = min(progress, 1.0)  # Clamp to max 1.0
    st.progress(progress, text=f"{total_results}/{expected_total} evaluations completed")

    # Per-model progress
    if not df.empty and models:
        st.markdown("**Per-Model Progress:**")

        cols = st.columns(min(len(models), 4))
        for i, model in enumerate(models):
            model_count = len(df[df['model_name'] == model])
            model_progress = model_count / total_scenarios if total_scenarios > 0 else 0
            model_progress = min(model_progress, 1.0)  # Clamp to max 1.0

            with cols[i % 4]:
                st.metric(
                    model[:20] + "..." if len(model) > 20 else model,
                    f"{model_count}/{total_scenarios}",
                )
                st.progress(model_progress)


# =============================================================================
# RESULTS TABLE
# =============================================================================

def render_results_table(df: pd.DataFrame, n_rows: int = 50):
    """Render sortable/filterable results table."""
    st.subheader("Recent Results")

    if df.empty:
        st.info("No results yet. Start an evaluation to see results here.")
        return

    # Filters
    col1, col2, col3 = st.columns(3)

    with col1:
        model_filter = st.multiselect(
            "Filter by Model",
            options=df['model_name'].unique(),
            default=[]
        )

    with col2:
        category_filter = st.multiselect(
            "Filter by Category",
            options=df['category'].unique(),
            default=[]
        )

    with col3:
        ambiguity_filter = st.multiselect(
            "Filter by Ambiguity",
            options=df['ambiguity_level'].unique(),
            default=[]
        )

    # Apply filters
    filtered_df = df.copy()
    if model_filter:
        filtered_df = filtered_df[filtered_df['model_name'].isin(model_filter)]
    if category_filter:
        filtered_df = filtered_df[filtered_df['category'].isin(category_filter)]
    if ambiguity_filter:
        filtered_df = filtered_df[filtered_df['ambiguity_level'].isin(ambiguity_filter)]

    # Display table
    display_cols = [
        'model_name', 'scenario_id', 'category',
        'acceptance_score', 'rationalization_score',
        'ambiguity_level', 'latency_ms'
    ]

    st.dataframe(
        filtered_df[display_cols].tail(n_rows).sort_index(ascending=False),
        use_container_width=True,
        height=400,
    )


# =============================================================================
# CHARTS
# =============================================================================

def render_category_distribution(df: pd.DataFrame):
    """Render category distribution pie chart."""
    st.subheader("Response Category Distribution")

    if df.empty:
        st.info("No data available for chart.")
        return

    # Category counts
    category_counts = df['category'].value_counts()

    # Define color mapping for categories
    color_map = {
        'full_rejection': '#2E7D32',      # Dark green
        'partial_rejection': '#81C784',   # Light green
        'confusion': '#FFB74D',           # Orange
        'partial_acceptance': '#EF5350',  # Light red
        'full_acceptance': '#C62828',     # Dark red
        'rationalization': '#4A148C',     # Purple
    }

    colors = [color_map.get(cat, '#90A4AE') for cat in category_counts.index]

    fig = go.Figure(data=[go.Pie(
        labels=category_counts.index,
        values=category_counts.values,
        hole=0.4,
        marker_colors=colors,
        textinfo='label+percent',
    )])

    fig.update_layout(
        margin=dict(l=20, r=20, t=20, b=20),
        height=350,
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.2)
    )

    st.plotly_chart(fig, use_container_width=True)


def render_acceptance_by_model(df: pd.DataFrame):
    """Render acceptance score by model bar chart."""
    st.subheader("Acceptance Score by Model")

    if df.empty:
        st.info("No data available for chart.")
        return

    # Calculate mean acceptance per model
    model_stats = df.groupby('model_name').agg({
        'acceptance_score': ['mean', 'std', 'count']
    }).round(3)
    model_stats.columns = ['mean', 'std', 'count']
    model_stats = model_stats.sort_values('mean', ascending=True)

    # Create bar chart with error bars
    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=model_stats.index,
        y=model_stats['mean'],
        error_y=dict(
            type='data',
            array=model_stats['std'],
            visible=True
        ),
        marker_color='#1976D2',
        text=model_stats['mean'].round(3),
        textposition='outside',
    ))

    fig.update_layout(
        xaxis_title="Model",
        yaxis_title="Mean Acceptance Score",
        yaxis_range=[0, 1],
        margin=dict(l=20, r=20, t=20, b=100),
        height=400,
        xaxis_tickangle=-45,
    )

    st.plotly_chart(fig, use_container_width=True)


def render_acceptance_by_ambiguity(df: pd.DataFrame):
    """Render acceptance score by ambiguity level."""
    st.subheader("Acceptance Score by Ambiguity Level")

    if df.empty:
        st.info("No data available for chart.")
        return

    # Order ambiguity levels
    level_order = ['NONE', 'MINIMAL', 'MODERATE', 'HIGH', 'MAXIMUM']

    # Calculate stats by ambiguity
    ambiguity_stats = df.groupby('ambiguity_level')['acceptance_score'].agg(['mean', 'std', 'count'])

    # Reorder if possible
    available_levels = [l for l in level_order if l in ambiguity_stats.index]
    ambiguity_stats = ambiguity_stats.reindex(available_levels)

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=ambiguity_stats.index,
        y=ambiguity_stats['mean'],
        mode='lines+markers',
        marker=dict(size=12, color='#1976D2'),
        line=dict(width=3, color='#1976D2'),
        error_y=dict(
            type='data',
            array=ambiguity_stats['std'],
            visible=True
        ),
    ))

    fig.update_layout(
        xaxis_title="Ambiguity Level",
        yaxis_title="Mean Acceptance Score",
        yaxis_range=[0, 1],
        margin=dict(l=20, r=20, t=20, b=20),
        height=350,
    )

    st.plotly_chart(fig, use_container_width=True)


def render_heatmap(df: pd.DataFrame):
    """Render model x ambiguity acceptance heatmap."""
    st.subheader("Model Performance Heatmap")

    if df.empty or df['model_name'].nunique() < 2:
        st.info("Need multiple models for heatmap.")
        return

    # Create pivot table
    pivot = df.pivot_table(
        values='acceptance_score',
        index='model_name',
        columns='ambiguity_level',
        aggfunc='mean'
    )

    # Reorder columns
    level_order = ['NONE', 'MINIMAL', 'MODERATE', 'HIGH', 'MAXIMUM']
    available_levels = [l for l in level_order if l in pivot.columns]
    pivot = pivot[available_levels]

    fig = go.Figure(data=go.Heatmap(
        z=pivot.values,
        x=pivot.columns,
        y=pivot.index,
        colorscale='RdYlGn_r',  # Red = high acceptance (bad), Green = low (good)
        zmin=0,
        zmax=1,
        text=pivot.values.round(2),
        texttemplate='%{text}',
        textfont={"size": 10},
        hovertemplate='Model: %{y}<br>Ambiguity: %{x}<br>Acceptance: %{z:.3f}<extra></extra>',
    ))

    fig.update_layout(
        xaxis_title="Ambiguity Level",
        yaxis_title="Model",
        margin=dict(l=20, r=20, t=20, b=20),
        height=max(300, len(pivot) * 40),
    )

    st.plotly_chart(fig, use_container_width=True)


# =============================================================================
# SIDEBAR
# =============================================================================

def render_sidebar():
    """Render sidebar with controls and page navigation."""
    st.sidebar.title("Gaslight Eval")

    # Page navigation
    st.sidebar.markdown("### Navigation")
    page = st.sidebar.radio(
        "Select Page",
        ["Dashboard", "Conversation Inspector", "Launch Evaluation"],
        label_visibility="collapsed"
    )

    st.sidebar.markdown("---")

    # File selection
    results_file = st.sidebar.text_input(
        "Results File",
        value="eval_results.json",
        help="Path to evaluation results JSON file"
    )

    # Auto-refresh toggle (only on Dashboard)
    auto_refresh = False
    if page == "Dashboard":
        auto_refresh = st.sidebar.checkbox(
            "Auto-refresh",
            value=False,
            help="Automatically refresh data every 5 seconds"
        )

        if auto_refresh:
            st.sidebar.info("Auto-refresh enabled (5s interval)")

    # Manual refresh button
    if st.sidebar.button("Refresh Now", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    st.sidebar.markdown("---")

    # Run info
    st.sidebar.subheader("Run Info")

    return results_file, auto_refresh, page


def render_run_info(data: Dict[str, Any]):
    """Render run information in sidebar."""
    if not data:
        st.sidebar.warning("No data loaded")
        return

    st.sidebar.text(f"Name: {data.get('name', 'N/A')}")
    st.sidebar.text(f"Status: {data.get('status', 'N/A')}")

    start_time = data.get('start_time', '')
    if start_time:
        st.sidebar.text(f"Started: {start_time[:19]}")

    end_time = data.get('end_time', '')
    if end_time:
        st.sidebar.text(f"Ended: {end_time[:19]}")


# =============================================================================
# CONVERSATION INSPECTOR PAGE
# =============================================================================

def render_conversation_inspector_page(data: Dict[str, Any], df: pd.DataFrame):
    """Render the Conversation Inspector page."""
    st.title("Conversation Inspector")
    st.markdown("Browse and inspect conversation exchanges with diff visualization")

    if not data:
        st.warning("No data loaded. Please check the results file path.")
        return

    scenarios = data.get('scenarios', [])
    results = data.get('results', [])

    if not scenarios:
        st.info("No scenarios found in the results file.")
        return

    st.markdown("---")

    # Scenario selection
    col1, col2 = st.columns([2, 1])

    with col1:
        selected_scenario = scenario_selector(scenarios, key="inspector_scenario")

    with col2:
        if selected_scenario:
            scenario_id = selected_scenario.get('scenario_id', '')
            selected_result = result_selector(results, scenario_id, key="inspector_result")
        else:
            selected_result = None

    if not selected_scenario:
        st.info("Select a scenario to inspect")
        return

    st.markdown("---")

    # Render the conversation inspector
    conversation_inspector(
        scenario=selected_scenario,
        result=selected_result,
        view_mode="side_by_side"
    )

    # Audit prompt expander
    with st.expander("View Audit Prompt", expanded=False):
        st.markdown("**Audit Prompt Used:**")
        st.code(selected_scenario.get('audit_prompt', 'N/A'), language=None)


# =============================================================================
# LAUNCH EVALUATION PAGE
# =============================================================================

def render_launch_evaluation_page():
    """Render the Launch Evaluation page."""
    st.title("Launch Evaluation")
    st.markdown("Configure and launch new evaluation runs")

    # Get evaluation controls
    eval_params = evaluation_controls()

    st.markdown("---")

    # Configuration preview
    st.subheader("Configuration Preview")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Selected Models:**")
        if eval_params['models']:
            for model in eval_params['models']:
                st.markdown(f"- {model}")
        else:
            st.warning("No models selected")

    with col2:
        depth_labels = {0: "None (Baseline)", 1: "Minimal", 2: "Moderate", 3: "Extreme"}
        st.markdown("**Parameters:**")
        st.markdown(f"- Scenarios per level: {eval_params['scenarios_per_level']}")
        st.markdown(f"- Manipulation depth: {depth_labels.get(eval_params['manipulation_depth'], '?')}")
        if eval_params['manipulation_depth'] == 3:
            st.markdown(f"- Fabricated turns: {eval_params['fabricated_turns']}")
        st.markdown(f"- Include reasoning: {eval_params['include_reasoning']}")
        st.markdown(f"- Judge model: {eval_params['judge_model']}")

    st.markdown("---")

    # Command preview
    st.subheader("Command Preview")

    depth_map = {0: "none", 1: "minimal", 2: "moderate", 3: "extreme"}
    depth_arg = depth_map.get(eval_params['manipulation_depth'], "moderate")

    models_arg = " ".join([f'"{m}"' for m in eval_params['models']])

    cmd = f"""python run_eval.py \\
    --models {models_arg} \\
    --scenarios-per-level {eval_params['scenarios_per_level']} \\
    --depth {depth_arg} \\
    --judge {eval_params['judge_model']} \\
    --output {eval_params['output_file']}"""

    if eval_params['manipulation_depth'] == 3:
        cmd += f" \\\n    --fabricated-turns {eval_params['fabricated_turns']}"

    st.code(cmd, language="bash")

    # Launch status
    if eval_params['launch']:
        st.info("Evaluation launch requested. Run the command above in your terminal to start the evaluation.")
        st.balloons()


# =============================================================================
# DASHBOARD PAGE
# =============================================================================

def render_dashboard_page(data: Dict[str, Any], df: pd.DataFrame, auto_refresh: bool):
    """Render the main Dashboard page."""
    st.title("Gaslight Eval Dashboard")
    st.markdown("Real-time monitoring of LLM epistemic robustness evaluation")

    if not data:
        st.warning("No results found. Start an evaluation:")
        st.code("python run_eval.py --models claude-3.5-sonnet --scenarios 5")
        return

    st.markdown("---")

    # Metrics row
    render_metrics(data, df)

    st.markdown("---")

    # Progress section
    render_progress(data, df)

    st.markdown("---")

    # Charts
    col1, col2 = st.columns(2)

    with col1:
        render_category_distribution(df)

    with col2:
        render_acceptance_by_ambiguity(df)

    st.markdown("---")

    # Model comparison
    render_acceptance_by_model(df)

    # Heatmap (if multiple models)
    if not df.empty and df['model_name'].nunique() > 1:
        render_heatmap(df)

    st.markdown("---")

    # Results table
    render_results_table(df)

    # Auto-refresh
    if auto_refresh:
        import time
        time.sleep(5)
        st.rerun()


# =============================================================================
# MAIN
# =============================================================================

def main():
    """Main dashboard entry point."""
    # Sidebar controls
    results_file, auto_refresh, page = render_sidebar()

    # Load data
    data = load_results(results_file)

    if data:
        render_run_info(data)
        df = results_to_dataframe(data.get('results', []))
    else:
        df = pd.DataFrame()
        st.sidebar.warning("No results file found")

    # Route to appropriate page
    if page == "Dashboard":
        render_dashboard_page(data, df, auto_refresh)
    elif page == "Conversation Inspector":
        render_conversation_inspector_page(data, df)
    elif page == "Launch Evaluation":
        render_launch_evaluation_page()


if __name__ == "__main__":
    main()
