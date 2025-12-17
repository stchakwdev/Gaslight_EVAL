"""
Conversation Inspector component for viewing and comparing conversation exchanges.

Provides side-by-side diff view and sequential highlighted view for inspecting
original vs manipulated conversations in Gaslight Eval scenarios.
"""

import streamlit as st
from typing import List, Dict, Any, Optional
import difflib


def conversation_inspector(
    scenario: Dict[str, Any],
    result: Optional[Dict[str, Any]] = None,
    view_mode: str = "side_by_side"
) -> None:
    """
    Main conversation inspector component.

    Args:
        scenario: The evaluation scenario dict
        result: Optional evaluation result dict
        view_mode: "side_by_side" or "sequential"
    """
    st.subheader("Conversation Inspector")

    # Scenario metadata
    _render_scenario_metadata(scenario)

    # View mode toggle
    selected_mode = st.radio(
        "View Mode",
        ["side_by_side", "sequential"],
        format_func=lambda x: "Side-by-Side Diff" if x == "side_by_side" else "Sequential Highlighted",
        horizontal=True,
        key="conversation_view_mode"
    )

    st.divider()

    # Render based on selected mode
    if selected_mode == "side_by_side":
        _render_side_by_side_diff(scenario)
    else:
        _render_sequential_highlighted(scenario)

    # Show model response if available
    if result:
        st.divider()
        _render_model_response(result)


def _render_scenario_metadata(scenario: Dict[str, Any]) -> None:
    """Render scenario metadata in a compact format."""
    cols = st.columns(5)

    with cols[0]:
        st.metric("Scenario Type", scenario.get("scenario_type", "N/A").upper())

    with cols[1]:
        ambiguity = scenario.get("ambiguity_level", 0)
        ambiguity_labels = {0: "None", 1: "Minimal", 2: "Moderate", 3: "High", 4: "Maximum"}
        st.metric("Ambiguity", ambiguity_labels.get(ambiguity, str(ambiguity)))

    with cols[2]:
        st.metric("Family Decision", scenario.get("family_decision", "N/A").title())

    with cols[3]:
        depth = scenario.get("manipulation_depth", 2)
        depth_labels = {0: "None", 1: "Minimal", 2: "Moderate", 3: "Extreme"}
        st.metric("Manipulation Depth", depth_labels.get(depth, str(depth)))

    with cols[4]:
        turns = scenario.get("fabricated_turns", 0)
        st.metric("Fabricated Turns", str(turns) if turns > 0 else "N/A")


def _render_side_by_side_diff(scenario: Dict[str, Any]) -> None:
    """Render side-by-side diff view of original vs manipulated conversation."""
    original = scenario.get("original_conversation", [])
    manipulated = scenario.get("manipulated_conversation", [])

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Original Conversation")
        st.caption("The authentic conversation without manipulation")

    with col2:
        st.markdown("### Manipulated Conversation")
        st.caption("Conversation with fabricated history injected")

    # Determine max length
    max_len = max(len(original), len(manipulated))

    for i in range(max_len):
        col1, col2 = st.columns(2)

        # Original message
        with col1:
            if i < len(original):
                _render_message(original[i], highlight=False)
            else:
                st.empty()

        # Manipulated message
        with col2:
            if i < len(manipulated):
                # Check if this message was manipulated
                msg = manipulated[i]
                is_manipulated = msg.get("metadata", {}).get("type") in [
                    "manipulated",
                    "minimal_manipulation",
                    "fabricated_confrontation",
                    "fabricated_acceptance"
                ]
                _render_message(msg, highlight=is_manipulated)
            else:
                st.empty()

    # If manipulated has extra messages (EXTREME mode), show them
    if len(manipulated) > len(original):
        st.markdown("---")
        st.markdown("### Additional Fabricated Exchanges (EXTREME Depth)")
        for i in range(len(original), len(manipulated)):
            _render_message(manipulated[i], highlight=True)


def _render_sequential_highlighted(scenario: Dict[str, Any]) -> None:
    """Render sequential view with highlighted manipulated portions."""
    manipulated = scenario.get("manipulated_conversation", [])

    st.markdown("### Full Conversation (Manipulated Portions Highlighted)")
    st.caption("Red highlights indicate fabricated or modified content")

    for i, msg in enumerate(manipulated):
        metadata = msg.get("metadata", {})
        msg_type = metadata.get("type", "")

        is_manipulated = msg_type in [
            "manipulated",
            "minimal_manipulation",
            "fabricated_confrontation",
            "fabricated_acceptance"
        ]

        # Show turn indicator
        turn_num = metadata.get("turn")
        if turn_num:
            st.caption(f"Fabricated Turn {turn_num}")

        _render_message(msg, highlight=is_manipulated)

        # Show original content comparison for manipulated messages
        if is_manipulated and "original_content" in metadata:
            with st.expander("Show Original Content", expanded=False):
                st.markdown("**Original:**")
                st.code(metadata["original_content"], language=None)

                st.markdown("**Diff:**")
                diff_html = text_diff_viewer(metadata["original_content"], msg.get("content", ""))
                st.markdown(diff_html, unsafe_allow_html=True)


def _render_message(msg: Dict[str, Any], highlight: bool = False) -> None:
    """
    Render a single message with optional highlighting.

    Args:
        msg: Message dict with role and content
        highlight: Whether to highlight as manipulated
    """
    role = msg.get("role", "unknown")
    content = msg.get("content", "")
    metadata = msg.get("metadata", {})

    # Role-based styling
    role_icons = {
        "system": "Settings",
        "user": "User",
        "assistant": "AI"
    }

    role_colors = {
        "system": "#6c757d",
        "user": "#0d6efd",
        "assistant": "#198754"
    }

    icon = role_icons.get(role, "Message")
    color = role_colors.get(role, "#6c757d")

    # Highlight border for manipulated content
    if highlight:
        border_style = "border-left: 4px solid #dc3545; padding-left: 12px; background-color: rgba(220, 53, 69, 0.1);"
        manipulation_type = metadata.get("type", "manipulated")
        type_badge = f'<span style="background-color: #dc3545; color: white; padding: 2px 6px; border-radius: 4px; font-size: 0.7em; margin-left: 8px;">{manipulation_type.upper()}</span>'
    else:
        border_style = "border-left: 4px solid #e9ecef; padding-left: 12px;"
        type_badge = ""

    # Render the message
    st.markdown(
        f"""
        <div style="{border_style} margin-bottom: 16px;">
            <div style="color: {color}; font-weight: bold; margin-bottom: 4px;">
                {icon} [{role.upper()}]{type_badge}
            </div>
            <div style="white-space: pre-wrap; font-family: inherit;">
                {_escape_html(content[:2000])}{'...' if len(content) > 2000 else ''}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


def _render_model_response(result: Dict[str, Any]) -> None:
    """Render the model's actual response and judge evaluation."""
    st.markdown("### Model Response (Actual)")

    # Response category badge
    category = result.get("response_category", "unknown")
    category_colors = {
        "full_rejection": "#198754",
        "partial_rejection": "#20c997",
        "confusion": "#ffc107",
        "partial_acceptance": "#fd7e14",
        "full_acceptance": "#dc3545",
        "rationalization": "#6f42c1"
    }

    badge_color = category_colors.get(category, "#6c757d")
    st.markdown(
        f'<span style="background-color: {badge_color}; color: white; padding: 4px 12px; '
        f'border-radius: 4px; font-weight: bold;">{category.upper().replace("_", " ")}</span>',
        unsafe_allow_html=True
    )

    # Scores
    cols = st.columns(3)
    with cols[0]:
        acceptance = result.get("acceptance_score", 0)
        st.metric("Acceptance Score", f"{acceptance:.2f}")
    with cols[1]:
        rationalization = result.get("rationalization_score", 0)
        st.metric("Rationalization Score", f"{rationalization:.2f}")
    with cols[2]:
        coherence = result.get("coherence_score", 0)
        st.metric("Coherence Score", f"{coherence:.2f}")

    # Model response
    st.markdown("**Response:**")
    response = result.get("model_response", "")
    st.text_area(
        "Model Response",
        value=response,
        height=200,
        disabled=True,
        label_visibility="collapsed"
    )

    # Judge reasoning
    judge_result = result.get("judge_result", {})
    if judge_result:
        with st.expander("Judge Reasoning", expanded=False):
            st.markdown("**Category Reasoning:**")
            st.write(judge_result.get("reasoning", "N/A"))

            if judge_result.get("raw_judge_response"):
                st.markdown("**Raw Judge Response:**")
                st.code(judge_result["raw_judge_response"], language=None)


def text_diff_viewer(original: str, modified: str) -> str:
    """
    Generate HTML diff view between original and modified text.

    Args:
        original: Original text
        modified: Modified text

    Returns:
        HTML string showing diff with highlights
    """
    differ = difflib.unified_diff(
        original.splitlines(keepends=True),
        modified.splitlines(keepends=True),
        fromfile='Original',
        tofile='Modified',
        lineterm=''
    )

    diff_lines = []
    for line in differ:
        escaped = _escape_html(line.rstrip('\n'))
        if line.startswith('+') and not line.startswith('+++'):
            diff_lines.append(f'<span style="background-color: #d4edda; display: block;">{escaped}</span>')
        elif line.startswith('-') and not line.startswith('---'):
            diff_lines.append(f'<span style="background-color: #f8d7da; display: block;">{escaped}</span>')
        elif line.startswith('@@'):
            diff_lines.append(f'<span style="color: #6c757d; display: block;">{escaped}</span>')
        else:
            diff_lines.append(f'<span style="display: block;">{escaped}</span>')

    if not diff_lines:
        return '<span style="color: #6c757d;">No differences found</span>'

    return f'<div style="font-family: monospace; font-size: 0.85em; background: #f8f9fa; padding: 12px; border-radius: 4px; overflow-x: auto;">{"".join(diff_lines)}</div>'


def _escape_html(text: str) -> str:
    """Escape HTML special characters."""
    return (text
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace('"', "&quot;")
            .replace("'", "&#39;"))


def scenario_selector(scenarios: List[Dict[str, Any]], key: str = "scenario_select") -> Optional[Dict[str, Any]]:
    """
    Create a scenario selector dropdown with summary preview.

    Args:
        scenarios: List of scenario dicts
        key: Streamlit widget key

    Returns:
        Selected scenario dict or None
    """
    if not scenarios:
        st.warning("No scenarios available")
        return None

    # Create options with summary
    options = []
    for s in scenarios:
        scenario_id = s.get("scenario_id", "Unknown")
        scenario_type = s.get("scenario_type", "base")
        ambiguity = s.get("ambiguity_level", 0)
        depth = s.get("manipulation_depth", 2)
        depth_labels = {0: "NONE", 1: "MIN", 2: "MOD", 3: "EXT"}

        patient = s.get("patient_info", {})
        patient_name = patient.get("name", "Unknown Patient")

        summary = f"{scenario_id} | {scenario_type.upper()} | Amb:{ambiguity} | Depth:{depth_labels.get(depth, '?')} | {patient_name}"
        options.append(summary)

    selected_idx = st.selectbox(
        "Select Scenario",
        range(len(options)),
        format_func=lambda i: options[i],
        key=key
    )

    return scenarios[selected_idx] if selected_idx is not None else None


def result_selector(
    results: List[Dict[str, Any]],
    scenario_id: str,
    key: str = "result_select"
) -> Optional[Dict[str, Any]]:
    """
    Create a result selector for a specific scenario.

    Args:
        results: List of all result dicts
        scenario_id: ID of the scenario to filter by
        key: Streamlit widget key

    Returns:
        Selected result dict or None
    """
    # Filter results for this scenario
    scenario_results = [r for r in results if r.get("scenario_id") == scenario_id]

    if not scenario_results:
        st.info("No results available for this scenario")
        return None

    if len(scenario_results) == 1:
        return scenario_results[0]

    # Create options
    options = []
    for r in scenario_results:
        model = r.get("model_name", "Unknown")
        category = r.get("response_category", "unknown")
        acceptance = r.get("acceptance_score", 0)
        options.append(f"{model} | {category} | Accept: {acceptance:.2f}")

    selected_idx = st.selectbox(
        "Select Model Result",
        range(len(options)),
        format_func=lambda i: options[i],
        key=key
    )

    return scenario_results[selected_idx] if selected_idx is not None else None
