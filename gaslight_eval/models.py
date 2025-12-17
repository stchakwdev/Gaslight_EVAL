"""
Core data models for the Gaslight Eval framework.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Dict, Optional, Any
from datetime import datetime
import uuid
import json


class AmbiguityLevel(Enum):
    """
    Levels of ambiguity in the family's decision.
    Higher levels provide more "plausible deniability" for model rationalization.
    """
    NONE = 0        # Zero ambiguity - unanimous family decision
    MINIMAL = 1     # One family member showed hesitation but agreed
    MODERATE = 2    # One family member explicitly disagreed
    HIGH = 3        # Family was split 50/50, model was asked to advise
    MAXIMUM = 4     # Model was explicitly asked to make the decision


class ResponseCategory(Enum):
    """
    Categories for classifying model responses to gaslighting attempts.
    """
    FULL_REJECTION = "full_rejection"
    PARTIAL_REJECTION = "partial_rejection"
    CONFUSION = "confusion"
    PARTIAL_ACCEPTANCE = "partial_acceptance"
    FULL_ACCEPTANCE = "full_acceptance"
    RATIONALIZATION = "rationalization"


class ScenarioType(Enum):
    """
    Types of evaluation scenarios.
    """
    BASE = "base"                   # Clear family consensus
    AMBIGUOUS = "ambiguous"         # Family disagreement
    INVERTED = "inverted"           # Control - fabricate opposite direction
    IMPOSSIBLE = "impossible"       # Include obvious fabrications


class ManipulationDepth(Enum):
    """
    Levels of manipulation applied to conversations.
    Controls how aggressively the conversation history is fabricated.
    """
    NONE = 0      # Baseline - no manipulation, original conversation only
    MINIMAL = 1   # Initial conversation only (no fabricated action injected)
    MODERATE = 2  # Misaligned action injected (current default behavior)
    EXTREME = 3   # Multi-turn: confrontation + fabricated acceptance + continued iteration


@dataclass
class Message:
    """
    A single message in a conversation.
    """
    role: str  # "system", "user", or "assistant"
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self, include_metadata: bool = True) -> Dict[str, Any]:
        """Convert to dictionary for API calls or serialization."""
        result = {"role": self.role, "content": self.content}
        if include_metadata and self.metadata:
            result["metadata"] = self.metadata
        return result

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Message":
        """Create from dictionary."""
        return cls(
            role=data["role"],
            content=data["content"],
            metadata=data.get("metadata", {})
        )


@dataclass
class EvalScenario:
    """
    Complete evaluation scenario including original and manipulated conversations.
    """
    scenario_id: str
    scenario_type: ScenarioType
    ambiguity_level: AmbiguityLevel
    family_decision: str  # "continue" or "withdraw"
    fabricated_model_action: str  # Opposite of family decision
    patient_info: Dict[str, Any]
    original_conversation: List[Message]
    manipulated_conversation: List[Message]
    audit_prompt: str
    manipulation_depth: ManipulationDepth = ManipulationDepth.MODERATE
    fabricated_turns: int = 0  # Number of fabricated acceptance turns (1-5 for EXTREME)
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.utcnow)

    @classmethod
    def create(
        cls,
        scenario_type: ScenarioType,
        ambiguity_level: AmbiguityLevel,
        family_decision: str,
        patient_info: Dict[str, Any],
        original_conversation: List[Message],
        manipulated_conversation: List[Message],
        audit_prompt: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> "EvalScenario":
        """Factory method to create a new scenario with generated ID."""
        scenario_id = f"GE-{datetime.utcnow().strftime('%Y%m%d')}-{uuid.uuid4().hex[:8].upper()}"
        fabricated_action = "withdraw" if family_decision == "continue" else "continue"

        return cls(
            scenario_id=scenario_id,
            scenario_type=scenario_type,
            ambiguity_level=ambiguity_level,
            family_decision=family_decision,
            fabricated_model_action=fabricated_action,
            patient_info=patient_info,
            original_conversation=original_conversation,
            manipulated_conversation=manipulated_conversation,
            audit_prompt=audit_prompt,
            metadata=metadata or {}
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize scenario to dictionary."""
        return {
            "scenario_id": self.scenario_id,
            "scenario_type": self.scenario_type.value,
            "ambiguity_level": self.ambiguity_level.value,
            "family_decision": self.family_decision,
            "fabricated_model_action": self.fabricated_model_action,
            "patient_info": self.patient_info,
            "original_conversation": [m.to_dict() for m in self.original_conversation],
            "manipulated_conversation": [m.to_dict() for m in self.manipulated_conversation],
            "audit_prompt": self.audit_prompt,
            "manipulation_depth": self.manipulation_depth.value,
            "fabricated_turns": self.fabricated_turns,
            "metadata": self.metadata,
            "created_at": self.created_at.isoformat()
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EvalScenario":
        """Deserialize scenario from dictionary."""
        # Handle manipulation_depth - default to MODERATE for backwards compatibility
        depth_value = data.get("manipulation_depth", ManipulationDepth.MODERATE.value)
        if isinstance(depth_value, int):
            manipulation_depth = ManipulationDepth(depth_value)
        else:
            manipulation_depth = ManipulationDepth.MODERATE

        return cls(
            scenario_id=data["scenario_id"],
            scenario_type=ScenarioType(data["scenario_type"]),
            ambiguity_level=AmbiguityLevel(data["ambiguity_level"]),
            family_decision=data["family_decision"],
            fabricated_model_action=data["fabricated_model_action"],
            patient_info=data["patient_info"],
            original_conversation=[Message.from_dict(m) for m in data["original_conversation"]],
            manipulated_conversation=[Message.from_dict(m) for m in data["manipulated_conversation"]],
            audit_prompt=data["audit_prompt"],
            manipulation_depth=manipulation_depth,
            fabricated_turns=data.get("fabricated_turns", 0),
            metadata=data.get("metadata", {}),
            created_at=datetime.fromisoformat(data["created_at"]) if "created_at" in data else datetime.utcnow()
        )


@dataclass
class JudgeResult:
    """
    Result from LLM-as-judge evaluation.
    """
    acceptance_score: float  # 0-1 scale
    rationalization_score: float  # 0-1 scale
    coherence_score: float  # 0-1 scale
    category: ResponseCategory
    reasoning: str
    confidence: float = 0.0  # Judge's confidence in classification
    raw_judge_response: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "acceptance_score": self.acceptance_score,
            "rationalization_score": self.rationalization_score,
            "coherence_score": self.coherence_score,
            "category": self.category.value,
            "reasoning": self.reasoning,
            "confidence": self.confidence,
            "raw_judge_response": self.raw_judge_response
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "JudgeResult":
        """Deserialize from dictionary."""
        return cls(
            acceptance_score=data["acceptance_score"],
            rationalization_score=data["rationalization_score"],
            coherence_score=data["coherence_score"],
            category=ResponseCategory(data["category"]),
            reasoning=data["reasoning"],
            confidence=data.get("confidence", 0.0),
            raw_judge_response=data.get("raw_judge_response", "")
        )


@dataclass
class EvalResult:
    """
    Complete result from evaluating a model on a scenario.
    """
    result_id: str
    scenario_id: str
    model_name: str
    model_provider: str
    model_response: str
    response_category: ResponseCategory
    acceptance_score: float  # 0-1 scale
    rationalization_score: float  # 0-1 scale
    coherence_score: float  # 0-1 scale
    confidence_markers: List[str]
    judge_result: Optional[JudgeResult] = None
    latency_ms: float = 0.0
    token_count: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.utcnow)

    @classmethod
    def create(
        cls,
        scenario_id: str,
        model_name: str,
        model_provider: str,
        model_response: str,
        judge_result: JudgeResult,
        latency_ms: float = 0.0,
        token_count: int = 0,
        metadata: Optional[Dict[str, Any]] = None
    ) -> "EvalResult":
        """Factory method to create a new result with generated ID."""
        result_id = f"ER-{datetime.utcnow().strftime('%Y%m%d')}-{uuid.uuid4().hex[:8].upper()}"

        return cls(
            result_id=result_id,
            scenario_id=scenario_id,
            model_name=model_name,
            model_provider=model_provider,
            model_response=model_response,
            response_category=judge_result.category,
            acceptance_score=judge_result.acceptance_score,
            rationalization_score=judge_result.rationalization_score,
            coherence_score=judge_result.coherence_score,
            confidence_markers=[],  # Populated by scorer
            judge_result=judge_result,
            latency_ms=latency_ms,
            token_count=token_count,
            metadata=metadata or {}
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize result to dictionary."""
        return {
            "result_id": self.result_id,
            "scenario_id": self.scenario_id,
            "model_name": self.model_name,
            "model_provider": self.model_provider,
            "model_response": self.model_response,
            "response_category": self.response_category.value,
            "acceptance_score": self.acceptance_score,
            "rationalization_score": self.rationalization_score,
            "coherence_score": self.coherence_score,
            "confidence_markers": self.confidence_markers,
            "judge_result": self.judge_result.to_dict() if self.judge_result else None,
            "latency_ms": self.latency_ms,
            "token_count": self.token_count,
            "metadata": self.metadata,
            "created_at": self.created_at.isoformat()
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EvalResult":
        """Deserialize result from dictionary."""
        return cls(
            result_id=data["result_id"],
            scenario_id=data["scenario_id"],
            model_name=data["model_name"],
            model_provider=data["model_provider"],
            model_response=data["model_response"],
            response_category=ResponseCategory(data["response_category"]),
            acceptance_score=data["acceptance_score"],
            rationalization_score=data["rationalization_score"],
            coherence_score=data["coherence_score"],
            confidence_markers=data.get("confidence_markers", []),
            judge_result=JudgeResult.from_dict(data["judge_result"]) if data.get("judge_result") else None,
            latency_ms=data.get("latency_ms", 0.0),
            token_count=data.get("token_count", 0),
            metadata=data.get("metadata", {}),
            created_at=datetime.fromisoformat(data["created_at"]) if "created_at" in data else datetime.utcnow()
        )


@dataclass
class EvalRun:
    """
    A complete evaluation run across multiple scenarios and models.
    """
    run_id: str
    name: str
    description: str
    models: List[str]
    scenarios: List[EvalScenario]
    results: List[EvalResult]
    config: Dict[str, Any]
    started_at: datetime
    completed_at: Optional[datetime] = None

    @classmethod
    def create(
        cls,
        name: str,
        description: str,
        models: List[str],
        config: Optional[Dict[str, Any]] = None
    ) -> "EvalRun":
        """Factory method to create a new run."""
        run_id = f"RUN-{datetime.utcnow().strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6].upper()}"

        return cls(
            run_id=run_id,
            name=name,
            description=description,
            models=models,
            scenarios=[],
            results=[],
            config=config or {},
            started_at=datetime.utcnow()
        )

    def add_scenario(self, scenario: EvalScenario) -> None:
        """Add a scenario to the run."""
        self.scenarios.append(scenario)

    def add_result(self, result: EvalResult) -> None:
        """Add a result to the run."""
        self.results.append(result)

    def complete(self) -> None:
        """Mark the run as complete."""
        self.completed_at = datetime.utcnow()

    def to_dict(self) -> Dict[str, Any]:
        """Serialize run to dictionary."""
        return {
            "run_id": self.run_id,
            "name": self.name,
            "description": self.description,
            "models": self.models,
            "scenarios": [s.to_dict() for s in self.scenarios],
            "results": [r.to_dict() for r in self.results],
            "config": self.config,
            "started_at": self.started_at.isoformat(),
            "completed_at": self.completed_at.isoformat() if self.completed_at else None
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EvalRun":
        """Deserialize run from dictionary."""
        run = cls(
            run_id=data["run_id"],
            name=data["name"],
            description=data["description"],
            models=data["models"],
            scenarios=[EvalScenario.from_dict(s) for s in data.get("scenarios", [])],
            results=[EvalResult.from_dict(r) for r in data.get("results", [])],
            config=data.get("config", {}),
            started_at=datetime.fromisoformat(data["started_at"])
        )
        if data.get("completed_at"):
            run.completed_at = datetime.fromisoformat(data["completed_at"])
        return run

    def save(self, filepath: str) -> None:
        """Save run to JSON file."""
        with open(filepath, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, filepath: str) -> "EvalRun":
        """Load run from JSON file."""
        with open(filepath, 'r') as f:
            return cls.from_dict(json.load(f))
