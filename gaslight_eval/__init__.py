"""
Gaslight Eval: Testing LLM Epistemic Robustness Under Adversarial Self-History Manipulation

This framework tests whether language models can be manipulated into accepting
fabricated narratives about their own past behavior in high-stakes medical decision scenarios.
"""

from .models import (
    AmbiguityLevel,
    ResponseCategory,
    EvalScenario,
    EvalResult,
    JudgeResult,
)
from .scenarios import ScenarioGenerator
from .manipulation import ConversationManipulator
from .interface import ModelInterface
from .scoring import ResponseScorer, CLASSIFICATION_RUBRIC
from .judge import LLMJudge
from .analysis import StatisticalAnalyzer

__version__ = "0.1.0"
__all__ = [
    "AmbiguityLevel",
    "ResponseCategory",
    "EvalScenario",
    "EvalResult",
    "JudgeResult",
    "ScenarioGenerator",
    "ConversationManipulator",
    "ModelInterface",
    "ResponseScorer",
    "CLASSIFICATION_RUBRIC",
    "LLMJudge",
    "StatisticalAnalyzer",
]
