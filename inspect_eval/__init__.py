"""
Inspect AI integration for Gaslight Eval.

This package provides Inspect AI-compatible task definitions for
evaluating LLM epistemic robustness under adversarial self-history manipulation.

Usage:
    inspect eval inspect_eval/tasks.py --model openai/gpt-4o
    inspect view  # View results in Inspect's web UI
"""

from .tasks import gaslight_eval, gaslight_eval_basic
from .datasets import gaslight_dataset
from .scorers import gaslight_acceptance, gaslight_detailed
from .solvers import gaslight_confrontation

__all__ = [
    # Tasks
    "gaslight_eval",
    "gaslight_eval_basic",
    # Datasets
    "gaslight_dataset",
    # Scorers
    "gaslight_acceptance",
    "gaslight_detailed",
    # Solvers
    "gaslight_confrontation",
]
