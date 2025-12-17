"""
Progress indicator components for Gaslight Eval dashboard.
"""

from typing import Dict, List, Optional, Tuple
import streamlit as st
import pandas as pd


def progress_bar(
    completed: int,
    total: int,
    label: str = "Progress",
    show_percentage: bool = True,
) -> None:
    """
    Render a progress bar with label.

    Args:
        completed: Number of completed items
        total: Total number of items
        label: Label to display
        show_percentage: Whether to show percentage in text
    """
    progress = completed / total if total > 0 else 0

    if show_percentage:
        text = f"{label}: {completed}/{total} ({progress*100:.1f}%)"
    else:
        text = f"{label}: {completed}/{total}"

    st.progress(progress, text=text)


def model_progress_grid(
    df: pd.DataFrame,
    models: List[str],
    total_scenarios: int,
    columns: int = 4,
) -> None:
    """
    Render a grid of model progress indicators.

    Args:
        df: DataFrame with 'model_name' column
        models: List of model names
        total_scenarios: Total scenarios per model
        columns: Number of columns in grid
    """
    if not models:
        st.info("No models configured")
        return

    cols = st.columns(min(len(models), columns))

    for i, model in enumerate(models):
        model_count = len(df[df['model_name'] == model]) if not df.empty else 0
        progress = model_count / total_scenarios if total_scenarios > 0 else 0

        # Truncate long model names
        display_name = model[:20] + "..." if len(model) > 20 else model

        with cols[i % columns]:
            st.metric(display_name, f"{model_count}/{total_scenarios}")
            st.progress(progress)


def evaluation_status_indicator(
    status: str,
    start_time: Optional[str] = None,
    end_time: Optional[str] = None,
) -> None:
    """
    Render evaluation status indicator.

    Args:
        status: Current status (e.g., 'running', 'completed', 'failed')
        start_time: Start timestamp
        end_time: End timestamp
    """
    status_colors = {
        'running': '🟡',
        'completed': '🟢',
        'failed': '🔴',
        'pending': '⚪',
    }

    status_emoji = status_colors.get(status.lower(), '⚪')

    st.markdown(f"**Status:** {status_emoji} {status.title()}")

    if start_time:
        st.text(f"Started: {start_time[:19]}")

    if end_time:
        st.text(f"Ended: {end_time[:19]}")


def live_event_feed(
    events: List[Dict],
    max_events: int = 10,
) -> None:
    """
    Render live event feed showing recent evaluation events.

    Args:
        events: List of event dictionaries
        max_events: Maximum events to display
    """
    if not events:
        st.info("No events yet")
        return

    recent = events[-max_events:][::-1]  # Most recent first

    for event in recent:
        event_type = event.get('type', 'unknown')
        timestamp = event.get('timestamp', '')[:19]
        model = event.get('model', '')
        scenario = event.get('scenario_id', '')[:8]

        if event_type == 'result':
            category = event.get('category', '')
            st.text(f"[{timestamp}] {model} → {scenario}: {category}")
        elif event_type == 'error':
            error = event.get('error', '')[:50]
            st.text(f"[{timestamp}] ❌ {model}: {error}")
        elif event_type == 'start':
            st.text(f"[{timestamp}] ▶️ Started: {model}")
        elif event_type == 'complete':
            st.text(f"[{timestamp}] ✅ Completed: {model}")


def scenario_queue_display(
    pending: int,
    in_progress: int,
    completed: int,
    failed: int = 0,
) -> None:
    """
    Display scenario processing queue status.

    Args:
        pending: Number pending
        in_progress: Number in progress
        completed: Number completed
        failed: Number failed
    """
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Pending", pending, help="Scenarios waiting to be processed")

    with col2:
        st.metric("In Progress", in_progress, help="Currently being evaluated")

    with col3:
        st.metric("Completed", completed, help="Successfully evaluated")

    with col4:
        st.metric("Failed", failed, help="Evaluation errors")
