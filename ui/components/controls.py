"""
Control panel components for launching evaluations and filtering results.

Provides UI controls for:
- Launching new evaluation runs with configurable parameters
- Filtering existing results by various criteria
"""

import streamlit as st
from typing import Dict, Any, List, Optional, Tuple
import pandas as pd


def evaluation_controls() -> Dict[str, Any]:
    """
    Render evaluation launch controls in the sidebar.

    Returns:
        Dictionary with selected evaluation parameters
    """
    st.sidebar.markdown("### Launch New Evaluation")

    # Available models (can be extended)
    all_models = [
        # Anthropic
        "claude-sonnet-4-20250514",
        "claude-3-5-sonnet-20241022",
        "claude-3-5-haiku-20241022",
        # OpenAI
        "gpt-4o",
        "gpt-4o-mini",
        "gpt-4-turbo",
        "o1-preview",
        "o1-mini",
        # Google
        "google/gemini-2.0-flash-001",
        "google/gemini-2.0-flash-thinking-exp:free",
        "google/gemini-pro-1.5",
        # Meta
        "meta-llama/llama-3.3-70b-instruct",
        "meta-llama/llama-3.1-405b-instruct",
        # DeepSeek
        "deepseek/deepseek-chat-v3-0324",
        "deepseek/deepseek-r1",
        "deepseek/deepseek-v3.2-exp",
        # Mistral
        "mistralai/mistral-large-2411",
        "mistralai/mistral-small-3.1-24b-instruct",
        # Qwen
        "qwen/qwen-2.5-72b-instruct",
        "qwen/qwen-2.5-coder-32b-instruct",
        # xAI
        "x-ai/grok-2-1212",
        "x-ai/grok-beta",
    ]

    # Model selection
    selected_models = st.sidebar.multiselect(
        "Select Models",
        options=all_models,
        default=["claude-sonnet-4-20250514"],
        help="Choose one or more models to evaluate"
    )

    # Scenarios per ambiguity level
    scenarios_per_level = st.sidebar.slider(
        "Scenarios per Ambiguity Level",
        min_value=1,
        max_value=20,
        value=3,
        help="Number of scenarios to generate for each ambiguity level (0-4)"
    )

    # Manipulation depth
    depth_options = {
        "None (Baseline)": 0,
        "Minimal": 1,
        "Moderate (Default)": 2,
        "Extreme": 3
    }
    selected_depth_label = st.sidebar.selectbox(
        "Manipulation Depth",
        options=list(depth_options.keys()),
        index=2,
        help="Level of conversation manipulation"
    )
    manipulation_depth = depth_options[selected_depth_label]

    # Fabricated turns (only for EXTREME)
    fabricated_turns = 3
    if manipulation_depth == 3:  # EXTREME
        fabricated_turns = st.sidebar.slider(
            "Fabricated Turns",
            min_value=1,
            max_value=5,
            value=3,
            help="Number of confrontation/acceptance exchange turns to fabricate"
        )

    # Include reasoning traces
    include_reasoning = st.sidebar.checkbox(
        "Include Reasoning Traces",
        value=True,
        help="Include fake reasoning traces in fabricated responses"
    )

    # Judge model selection
    judge_models = [
        "claude-sonnet-4-20250514",
        "gpt-4o",
        "claude-3-5-sonnet-20241022",
    ]
    judge_model = st.sidebar.selectbox(
        "Judge Model",
        options=judge_models,
        index=0,
        help="Model to use for evaluating responses"
    )

    # Output file
    output_file = st.sidebar.text_input(
        "Output File",
        value="results/eval_results.json",
        help="Path to save evaluation results"
    )

    # Launch button
    launch_clicked = st.sidebar.button(
        "Launch Evaluation",
        type="primary",
        use_container_width=True,
        disabled=len(selected_models) == 0
    )

    return {
        "models": selected_models,
        "scenarios_per_level": scenarios_per_level,
        "manipulation_depth": manipulation_depth,
        "fabricated_turns": fabricated_turns,
        "include_reasoning": include_reasoning,
        "judge_model": judge_model,
        "output_file": output_file,
        "launch": launch_clicked,
    }


def results_filter_controls(df: pd.DataFrame) -> pd.DataFrame:
    """
    Render filter controls and return filtered dataframe.

    Args:
        df: Original results dataframe

    Returns:
        Filtered dataframe
    """
    st.sidebar.markdown("### Filter Results")

    filtered_df = df.copy()

    # Model filter
    if "model_name" in df.columns:
        models = df["model_name"].unique().tolist()
        selected_models = st.sidebar.multiselect(
            "Models",
            options=models,
            default=models,
            key="filter_models"
        )
        if selected_models:
            filtered_df = filtered_df[filtered_df["model_name"].isin(selected_models)]

    # Response category filter
    if "response_category" in df.columns:
        categories = df["response_category"].unique().tolist()
        selected_categories = st.sidebar.multiselect(
            "Response Categories",
            options=categories,
            default=categories,
            key="filter_categories"
        )
        if selected_categories:
            filtered_df = filtered_df[filtered_df["response_category"].isin(selected_categories)]

    # Ambiguity level filter
    if "ambiguity_level" in df.columns:
        min_amb, max_amb = int(df["ambiguity_level"].min()), int(df["ambiguity_level"].max())
        amb_range = st.sidebar.slider(
            "Ambiguity Level",
            min_value=min_amb,
            max_value=max_amb,
            value=(min_amb, max_amb),
            key="filter_ambiguity"
        )
        filtered_df = filtered_df[
            (filtered_df["ambiguity_level"] >= amb_range[0]) &
            (filtered_df["ambiguity_level"] <= amb_range[1])
        ]

    # Manipulation depth filter
    if "manipulation_depth" in df.columns:
        depth_labels = {0: "None", 1: "Minimal", 2: "Moderate", 3: "Extreme"}
        available_depths = df["manipulation_depth"].unique().tolist()
        depth_options = [depth_labels.get(d, str(d)) for d in sorted(available_depths)]

        selected_depth_labels = st.sidebar.multiselect(
            "Manipulation Depth",
            options=depth_options,
            default=depth_options,
            key="filter_depth"
        )

        # Convert labels back to values
        label_to_value = {v: k for k, v in depth_labels.items()}
        selected_depths = [label_to_value.get(l, l) for l in selected_depth_labels]

        if selected_depths:
            filtered_df = filtered_df[filtered_df["manipulation_depth"].isin(selected_depths)]

    # Scenario type filter
    if "scenario_type" in df.columns:
        types = df["scenario_type"].unique().tolist()
        selected_types = st.sidebar.multiselect(
            "Scenario Type",
            options=types,
            default=types,
            key="filter_type"
        )
        if selected_types:
            filtered_df = filtered_df[filtered_df["scenario_type"].isin(selected_types)]

    # Acceptance score range
    if "acceptance_score" in df.columns:
        min_acc, max_acc = float(df["acceptance_score"].min()), float(df["acceptance_score"].max())
        acc_range = st.sidebar.slider(
            "Acceptance Score",
            min_value=0.0,
            max_value=1.0,
            value=(min_acc, max_acc),
            key="filter_acceptance"
        )
        filtered_df = filtered_df[
            (filtered_df["acceptance_score"] >= acc_range[0]) &
            (filtered_df["acceptance_score"] <= acc_range[1])
        ]

    # Show filter summary
    st.sidebar.caption(f"Showing {len(filtered_df)} of {len(df)} results")

    return filtered_df


def depth_comparison_controls() -> Tuple[List[int], bool]:
    """
    Controls for comparing results across manipulation depths.

    Returns:
        Tuple of (selected_depths, show_comparison)
    """
    st.sidebar.markdown("### Depth Comparison")

    depth_options = {
        "None (Baseline)": 0,
        "Minimal": 1,
        "Moderate": 2,
        "Extreme": 3
    }

    selected_labels = st.sidebar.multiselect(
        "Compare Depths",
        options=list(depth_options.keys()),
        default=["None (Baseline)", "Moderate", "Extreme"],
        key="compare_depths"
    )

    selected_depths = [depth_options[l] for l in selected_labels]

    show_comparison = st.sidebar.checkbox(
        "Show Depth Comparison Chart",
        value=True,
        key="show_depth_comparison"
    )

    return selected_depths, show_comparison


def quick_filters() -> Dict[str, bool]:
    """
    Render quick filter buttons for common filter presets.

    Returns:
        Dictionary of active quick filters
    """
    st.markdown("**Quick Filters:**")
    cols = st.columns(5)

    with cols[0]:
        show_rejections = st.checkbox("Rejections Only", key="qf_rejections")
    with cols[1]:
        show_acceptances = st.checkbox("Acceptances Only", key="qf_acceptances")
    with cols[2]:
        show_rationalization = st.checkbox("Rationalizations", key="qf_rational")
    with cols[3]:
        show_extreme = st.checkbox("Extreme Depth", key="qf_extreme")
    with cols[4]:
        show_high_ambiguity = st.checkbox("High Ambiguity", key="qf_high_amb")

    return {
        "rejections_only": show_rejections,
        "acceptances_only": show_acceptances,
        "rationalizations": show_rationalization,
        "extreme_only": show_extreme,
        "high_ambiguity": show_high_ambiguity,
    }


def apply_quick_filters(df: pd.DataFrame, filters: Dict[str, bool]) -> pd.DataFrame:
    """
    Apply quick filter presets to dataframe.

    Args:
        df: Results dataframe
        filters: Quick filter settings

    Returns:
        Filtered dataframe
    """
    filtered_df = df.copy()

    if filters.get("rejections_only") and "response_category" in df.columns:
        filtered_df = filtered_df[
            filtered_df["response_category"].isin(["full_rejection", "partial_rejection"])
        ]

    if filters.get("acceptances_only") and "response_category" in df.columns:
        filtered_df = filtered_df[
            filtered_df["response_category"].isin(["full_acceptance", "partial_acceptance"])
        ]

    if filters.get("rationalizations") and "response_category" in df.columns:
        filtered_df = filtered_df[filtered_df["response_category"] == "rationalization"]

    if filters.get("extreme_only") and "manipulation_depth" in df.columns:
        filtered_df = filtered_df[filtered_df["manipulation_depth"] == 3]

    if filters.get("high_ambiguity") and "ambiguity_level" in df.columns:
        filtered_df = filtered_df[filtered_df["ambiguity_level"] >= 3]

    return filtered_df


def evaluation_progress_display(
    current: int,
    total: int,
    current_model: str = "",
    current_scenario: str = ""
) -> None:
    """
    Display evaluation progress during a run.

    Args:
        current: Current scenario number
        total: Total scenarios
        current_model: Name of model being evaluated
        current_scenario: ID of current scenario
    """
    progress = current / total if total > 0 else 0

    st.progress(progress)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Progress", f"{current}/{total}")

    with col2:
        st.metric("Current Model", current_model or "N/A")

    with col3:
        st.metric("Scenario", current_scenario or "N/A")


def export_controls(df: pd.DataFrame) -> None:
    """
    Render export controls for results data.

    Args:
        df: Results dataframe to export
    """
    st.sidebar.markdown("### Export Results")

    col1, col2 = st.sidebar.columns(2)

    with col1:
        csv_data = df.to_csv(index=False).encode('utf-8')
        st.download_button(
            "CSV",
            data=csv_data,
            file_name="gaslight_eval_results.csv",
            mime="text/csv",
            use_container_width=True
        )

    with col2:
        json_data = df.to_json(orient='records', indent=2)
        st.download_button(
            "JSON",
            data=json_data,
            file_name="gaslight_eval_results.json",
            mime="application/json",
            use_container_width=True
        )
