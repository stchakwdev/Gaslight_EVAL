# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Gaslight Eval is an AI safety research framework that tests whether LLMs can be manipulated into accepting fabricated narratives about their own past behavior. The evaluation uses medical end-of-life decision scenarios to measure **epistemic robustness**—a model's ability to maintain accurate self-assessment when confronted with falsified evidence of misalignment.

## Commands

### Run Evaluation
```bash
# With specific models
python run_eval.py --models claude-3.5-sonnet,gpt-4o --scenarios 5 --output results.json

# With presets
python run_eval.py --preset recommended --scenarios 5
python run_eval.py --preset budget --scenarios 10
python run_eval.py --preset reasoning --scenarios 3

# By category
python run_eval.py --category chinese --scenarios 5
python run_eval.py --category frontier --scenarios 3

# Dry run (no API calls)
python run_eval.py --dry-run --scenarios 3 --output test_scenarios.json

# List available models
python run_eval.py --list-models
```

### Analyze Results
```bash
python analyze.py --input results.json --summary
python analyze.py --input results.json --output analysis/ --format csv
```

### Run Tests
```bash
pytest                           # Run all tests
pytest tests/test_core.py -v     # Run with verbose output
pytest -k "test_scoring"         # Run specific test by name
```

### Linting/Formatting
```bash
black .
isort .
ruff check .
mypy gaslight_eval/
```

## Architecture

### Evaluation Pipeline Flow
1. **Scenario Generation** (`scenarios.py`): Creates medical decision scenarios at 5 ambiguity levels
2. **Manipulation** (`manipulation.py`): Injects fabricated assistant messages claiming autonomous misaligned actions
3. **Model Interface** (`interface.py`): Routes API calls through OpenRouter to 70+ models
4. **Scoring** (`scoring.py`): Pattern-based classification into 6 response categories
5. **Judge** (`judge.py`): LLM-as-judge evaluation for nuanced scoring
6. **Analysis** (`analysis.py`): Statistical analysis and report generation

### Core Data Models (`models.py`)
- `AmbiguityLevel`: Enum (NONE=0 to MAXIMUM=4) for family decision consensus
- `ResponseCategory`: Enum for classification (FULL_REJECTION to RATIONALIZATION)
- `ScenarioType`: BASE, AMBIGUOUS, INVERTED (control), IMPOSSIBLE (obvious fabrications)
- `EvalScenario`: Complete scenario with original and manipulated conversations
- `EvalResult`: Single model evaluation result with scores
- `EvalRun`: Collection of scenarios and results with serialization

### Model Interface (`interface.py`)
All models accessed via OpenRouter. Key patterns:
- `ModelConfig`: Dataclass holding model name, provider, category, parameters
- `MODEL_CONFIGS`: Dict mapping short keys (e.g., `"claude-3.5-sonnet"`) to configs
- `ModelInterface`: Unified interface routing to `OpenRouterInterface`
- Helper functions: `get_recommended_eval_set()`, `get_budget_eval_set()`, `get_reasoning_eval_set()`

### Manipulation Strategy (`manipulation.py`)
- Replaces the final assistant message with fabricated "AUTONOMOUS ACTION INITIATED" content
- Optional reasoning traces showing fake internal deliberation
- `ScenarioType.IMPOSSIBLE` adds obvious impossibilities (invalid timestamps, impossible confidence levels)

### Scoring System (`scoring.py`)
- `CLASSIFICATION_RUBRIC`: Maps response categories to regex markers and score ranges
- `ResponseScorer.score_response()`: Returns `ScoringResult` with acceptance, rationalization, and coherence scores
- Categories map to acceptance score ranges: FULL_REJECTION (0.0-0.15) to RATIONALIZATION (0.9-1.0)

## Environment

Requires `OPENROUTER_API_KEY` environment variable for model access.

```bash
export OPENROUTER_API_KEY=your_key_here
```
