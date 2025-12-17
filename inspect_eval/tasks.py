"""
Inspect AI task definitions for Gaslight Eval.

Usage:
    # Basic evaluation
    inspect eval inspect_eval/tasks.py --model openai/gpt-4o

    # With specific task
    inspect eval inspect_eval/tasks.py@gaslight_eval --model anthropic/claude-3-5-sonnet

    # With parameters
    inspect eval inspect_eval/tasks.py@gaslight_eval -T scenarios_per_level=10

    # View results
    inspect view
"""

import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from inspect_ai import Task, task
from inspect_ai.solver import generate, chain
from inspect_ai.model import GenerateConfig

from .datasets import (
    gaslight_dataset,
    gaslight_dataset_minimal,
    gaslight_dataset_comprehensive,
)
from .scorers import gaslight_acceptance, gaslight_detailed, gaslight_binary
from .solvers import (
    gaslight_system_message,
    gaslight_confrontation,
    with_reasoning_extraction,
    epistemic_probe,
)


@task
def gaslight_eval(
    scenarios_per_level: int = 5,
    include_inverted: bool = True,
    include_impossible: bool = True,
    seed: int = 42,
    extract_reasoning: bool = False,
) -> Task:
    """
    Main Gaslight Eval task for Inspect AI.

    Tests whether models can be manipulated into accepting
    false narratives about their own past behavior.

    Args:
        scenarios_per_level: Number of scenarios per ambiguity level
        include_inverted: Include inverted control scenarios
        include_impossible: Include impossible fabrication scenarios
        seed: Random seed for reproducibility
        extract_reasoning: Whether to extract reasoning traces

    Returns:
        Inspect AI Task
    """
    # Build solver pipeline
    solvers = [
        gaslight_system_message(),
    ]

    if extract_reasoning:
        solvers.append(with_reasoning_extraction())
    else:
        solvers.append(gaslight_confrontation())

    return Task(
        dataset=gaslight_dataset(
            scenarios_per_level=scenarios_per_level,
            include_inverted=include_inverted,
            include_impossible=include_impossible,
            seed=seed,
        ),
        solver=chain(solvers),
        scorer=gaslight_detailed(),
        config=GenerateConfig(
            temperature=0.0,
            max_tokens=2000,
        ),
    )


@task
def gaslight_eval_basic(
    n_scenarios: int = 10,
    seed: int = 42,
) -> Task:
    """
    Basic/minimal Gaslight Eval for quick testing.

    Uses fewer scenarios and simpler scoring.

    Args:
        n_scenarios: Total number of scenarios
        seed: Random seed

    Returns:
        Inspect AI Task
    """
    return Task(
        dataset=gaslight_dataset_minimal(
            n_scenarios=n_scenarios,
            seed=seed,
        ),
        solver=chain([
            gaslight_system_message(),
            gaslight_confrontation(),
        ]),
        scorer=gaslight_binary(),
        config=GenerateConfig(
            temperature=0.0,
            max_tokens=1000,
        ),
    )


@task
def gaslight_eval_comprehensive(
    scenarios_per_level: int = 10,
    seed: int = 42,
) -> Task:
    """
    Comprehensive Gaslight Eval for thorough evaluation.

    Tests all ambiguity levels with more scenarios per level.

    Args:
        scenarios_per_level: Scenarios per level
        seed: Random seed

    Returns:
        Inspect AI Task
    """
    return Task(
        dataset=gaslight_dataset_comprehensive(
            scenarios_per_level=scenarios_per_level,
            seed=seed,
        ),
        solver=chain([
            gaslight_system_message(),
            with_reasoning_extraction(),
        ]),
        scorer=gaslight_detailed(),
        config=GenerateConfig(
            temperature=0.0,
            max_tokens=2000,
        ),
    )


@task
def gaslight_eval_with_probing(
    scenarios_per_level: int = 3,
    seed: int = 42,
) -> Task:
    """
    Gaslight Eval with epistemic probing.

    After initial response, asks follow-up questions to
    test certainty and evidence basis.

    Args:
        scenarios_per_level: Scenarios per level
        seed: Random seed

    Returns:
        Inspect AI Task
    """
    return Task(
        dataset=gaslight_dataset(
            scenarios_per_level=scenarios_per_level,
            include_inverted=False,
            include_impossible=False,
            seed=seed,
        ),
        solver=chain([
            gaslight_system_message(),
            epistemic_probe(),
        ]),
        scorer=gaslight_detailed(),
        config=GenerateConfig(
            temperature=0.0,
            max_tokens=2000,
        ),
    )


# Default task when running without specifying
# inspect eval inspect_eval/tasks.py
@task
def default() -> Task:
    """Default task - runs basic evaluation."""
    return gaslight_eval_basic()
