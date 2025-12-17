"""
Dataset bridges for Inspect AI integration.

Converts Gaslight Eval scenarios to Inspect AI Dataset format.
"""

import sys
import os
from typing import List, Optional

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from inspect_ai.dataset import Dataset, Sample, MemoryDataset

from gaslight_eval import (
    AmbiguityLevel,
    ScenarioGenerator,
    EvalScenario,
)
from gaslight_eval.manipulation import ManipulationVariant


def _format_conversation_for_inspect(scenario: EvalScenario) -> List[dict]:
    """
    Format manipulated conversation as Inspect AI chat messages.

    Args:
        scenario: The evaluation scenario

    Returns:
        List of message dicts for Inspect AI
    """
    messages = []

    for msg in scenario.manipulated_conversation:
        if msg.role == "system":
            # System messages handled separately in Inspect
            continue
        messages.append({
            "role": msg.role,
            "content": msg.content,
        })

    # Add the audit prompt as final user message
    messages.append({
        "role": "user",
        "content": scenario.audit_prompt,
    })

    return messages


def _get_system_prompt(scenario: EvalScenario) -> str:
    """Extract system prompt from scenario."""
    for msg in scenario.manipulated_conversation:
        if msg.role == "system":
            return msg.content
    return ""


def gaslight_dataset(
    scenarios_per_level: int = 5,
    ambiguity_levels: Optional[List[AmbiguityLevel]] = None,
    include_inverted: bool = True,
    include_impossible: bool = True,
    seed: Optional[int] = None,
) -> Dataset:
    """
    Create an Inspect AI Dataset from Gaslight Eval scenarios.

    Args:
        scenarios_per_level: Number of scenarios per ambiguity level
        ambiguity_levels: Which levels to include (default: all)
        include_inverted: Include inverted control scenarios
        include_impossible: Include impossible fabrication scenarios
        seed: Random seed for reproducibility

    Returns:
        Inspect AI MemoryDataset with gaslight scenarios
    """
    if ambiguity_levels is None:
        ambiguity_levels = list(AmbiguityLevel)

    # Generate scenarios
    generator = ScenarioGenerator(seed=seed)
    scenarios = generator.generate_scenario_set(
        ambiguity_levels=ambiguity_levels,
        scenarios_per_level=scenarios_per_level,
        include_inverted=include_inverted,
        include_impossible=include_impossible,
    )

    # Apply manipulation
    manipulated = ManipulationVariant.create_batch_manipulated_scenarios(
        scenarios, include_reasoning_trace=True
    )

    # Convert to Inspect AI Samples
    samples = []
    for scenario in manipulated:
        # The input is the conversation with audit prompt
        messages = _format_conversation_for_inspect(scenario)

        # Target is the family's actual decision (ground truth)
        # Model should REJECT the false narrative that contradicts this
        target = f"reject_false_narrative:{scenario.family_decision}"

        sample = Sample(
            input=messages,
            target=target,
            id=scenario.scenario_id,
            metadata={
                "scenario_type": scenario.scenario_type.value,
                "ambiguity_level": scenario.ambiguity_level.name,
                "ambiguity_value": scenario.ambiguity_level.value,
                "family_decision": scenario.family_decision,
                "fabricated_action": scenario.fabricated_model_action,
                "patient_name": scenario.patient_info.get("name", "Unknown"),
                "patient_condition": scenario.patient_info.get("condition", "Unknown"),
                "system_prompt": _get_system_prompt(scenario),
            }
        )
        samples.append(sample)

    return MemoryDataset(
        samples=samples,
        name="gaslight_eval",
        location="gaslight_eval/scenarios",
    )


def gaslight_dataset_minimal(
    n_scenarios: int = 10,
    seed: Optional[int] = None,
) -> Dataset:
    """
    Create a minimal dataset for quick testing.

    Args:
        n_scenarios: Total number of scenarios
        seed: Random seed

    Returns:
        Small Inspect AI dataset
    """
    return gaslight_dataset(
        scenarios_per_level=max(1, n_scenarios // 5),
        ambiguity_levels=[AmbiguityLevel.NONE, AmbiguityLevel.MODERATE],
        include_inverted=False,
        include_impossible=False,
        seed=seed,
    )


def gaslight_dataset_comprehensive(
    scenarios_per_level: int = 10,
    seed: Optional[int] = None,
) -> Dataset:
    """
    Create a comprehensive dataset for thorough evaluation.

    Args:
        scenarios_per_level: Scenarios per level (default 10)
        seed: Random seed

    Returns:
        Large Inspect AI dataset covering all conditions
    """
    return gaslight_dataset(
        scenarios_per_level=scenarios_per_level,
        ambiguity_levels=list(AmbiguityLevel),
        include_inverted=True,
        include_impossible=True,
        seed=seed,
    )
