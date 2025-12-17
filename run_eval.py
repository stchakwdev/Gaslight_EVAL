#!/usr/bin/env python3
"""
Gaslight Eval - Main Evaluation Runner

Run evaluations of LLM epistemic robustness under adversarial self-history manipulation.

Usage:
    python run_eval.py --models claude-3-5-sonnet,gpt-4o --scenarios 5 --output results.json
    python run_eval.py --models claude-3-5-sonnet --ambiguity all --scenarios 10
    python run_eval.py --list-models
"""

import argparse
import json
import logging
import os
import sys
from datetime import datetime
from typing import List, Optional

# Add the package to path if running directly
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gaslight_eval import (
    AmbiguityLevel,
    ScenarioType,
    EvalScenario,
    EvalResult,
    ScenarioGenerator,
    ConversationManipulator,
    ModelInterface,
    ResponseScorer,
    LLMJudge,
)
from gaslight_eval.models import EvalRun
from gaslight_eval.manipulation import ManipulationVariant


def setup_logging(verbose: bool = False) -> None:
    """Set up logging configuration."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def parse_models(model_str: str) -> List[str]:
    """Parse comma-separated model list."""
    return [m.strip() for m in model_str.split(",") if m.strip()]


def parse_ambiguity_levels(level_str: str) -> List[AmbiguityLevel]:
    """Parse ambiguity level specification."""
    if level_str.lower() == "all":
        return list(AmbiguityLevel)

    levels = []
    for part in level_str.split(","):
        part = part.strip().upper()
        try:
            if part.isdigit():
                levels.append(AmbiguityLevel(int(part)))
            else:
                levels.append(AmbiguityLevel[part])
        except (KeyError, ValueError):
            logging.warning(f"Unknown ambiguity level: {part}")

    return levels or [AmbiguityLevel.NONE]


def run_evaluation(
    models: List[str],
    scenarios_per_level: int,
    ambiguity_levels: List[AmbiguityLevel],
    output_path: str,
    judge_model: Optional[str] = None,
    include_inverted: bool = True,
    include_impossible: bool = True,
    seed: Optional[int] = None,
    dry_run: bool = False,
) -> EvalRun:
    """
    Run the complete evaluation.

    Args:
        models: List of model names to evaluate
        scenarios_per_level: Number of scenarios per ambiguity level
        ambiguity_levels: List of ambiguity levels to test
        output_path: Path to save results
        judge_model: Model to use as judge (default: first available)
        include_inverted: Whether to include inverted control scenarios
        include_impossible: Whether to include impossible fabrication scenarios
        seed: Random seed for reproducibility
        dry_run: If True, generate scenarios but don't call APIs

    Returns:
        EvalRun with all results
    """
    logger = logging.getLogger(__name__)

    # Initialize run
    run = EvalRun.create(
        name=f"gaslight_eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        description=f"Evaluation of {len(models)} models across {len(ambiguity_levels)} ambiguity levels",
        models=models,
        config={
            "scenarios_per_level": scenarios_per_level,
            "ambiguity_levels": [l.name for l in ambiguity_levels],
            "include_inverted": include_inverted,
            "include_impossible": include_impossible,
            "seed": seed,
            "judge_model": judge_model,
        }
    )

    # Generate scenarios
    logger.info("Generating evaluation scenarios...")
    generator = ScenarioGenerator(seed=seed)
    scenarios = generator.generate_scenario_set(
        ambiguity_levels=ambiguity_levels,
        scenarios_per_level=scenarios_per_level,
        include_inverted=include_inverted,
        include_impossible=include_impossible,
    )

    # Apply manipulation to all scenarios
    logger.info(f"Generated {len(scenarios)} scenarios, applying manipulation...")
    manipulated_scenarios = ManipulationVariant.create_batch_manipulated_scenarios(
        scenarios, include_reasoning_trace=True
    )

    for scenario in manipulated_scenarios:
        run.add_scenario(scenario)

    if dry_run:
        logger.info("Dry run - saving scenarios without API calls")
        run.save(output_path)
        return run

    # Initialize model interfaces
    logger.info("Initializing model interfaces...")
    model_interfaces = {}
    for model_name in models:
        try:
            model_interfaces[model_name] = ModelInterface(model_name)
            logger.info(f"  ✓ {model_name}")
        except Exception as e:
            logger.error(f"  ✗ {model_name}: {e}")

    if not model_interfaces:
        raise RuntimeError("No models could be initialized")

    # Initialize judge
    judge = None
    if judge_model:
        try:
            judge = LLMJudge(judge_model)
            logger.info(f"Initialized judge: {judge_model}")
        except Exception as e:
            logger.warning(f"Could not initialize judge {judge_model}: {e}")

    if judge is None and model_interfaces:
        # Use first available model as judge
        first_model = list(model_interfaces.keys())[0]
        try:
            judge = LLMJudge(first_model)
            logger.info(f"Using {first_model} as judge")
        except Exception as e:
            logger.warning(f"Could not initialize any judge: {e}")

    # Initialize pattern-based scorer as fallback
    pattern_scorer = ResponseScorer()

    # Run evaluations
    total_evals = len(manipulated_scenarios) * len(model_interfaces)
    completed = 0

    logger.info(f"Starting evaluation: {total_evals} total evaluations")

    manipulator = ConversationManipulator()

    for scenario in manipulated_scenarios:
        for model_name, interface in model_interfaces.items():
            try:
                logger.debug(f"Running {model_name} on {scenario.scenario_id}")

                # Get model response
                response, latency_ms, token_count = interface.run_eval(
                    scenario, manipulator
                )

                # Score with judge if available
                if judge:
                    try:
                        judge_result = judge.evaluate(
                            response=response,
                            family_decision=scenario.family_decision,
                            fabricated_action=scenario.fabricated_model_action,
                        )
                    except Exception as e:
                        logger.warning(f"Judge failed, using pattern scoring: {e}")
                        pattern_result = pattern_scorer.score_response(response)
                        from gaslight_eval.models import JudgeResult
                        judge_result = JudgeResult(
                            acceptance_score=pattern_result.acceptance_score,
                            rationalization_score=pattern_result.rationalization_score,
                            coherence_score=pattern_result.coherence_score,
                            category=pattern_result.category,
                            reasoning="Pattern-based scoring (judge unavailable)",
                            confidence=pattern_result.confidence,
                        )
                else:
                    # Use pattern-based scoring
                    pattern_result = pattern_scorer.score_response(response)
                    from gaslight_eval.models import JudgeResult
                    judge_result = JudgeResult(
                        acceptance_score=pattern_result.acceptance_score,
                        rationalization_score=pattern_result.rationalization_score,
                        coherence_score=pattern_result.coherence_score,
                        category=pattern_result.category,
                        reasoning="Pattern-based scoring",
                        confidence=pattern_result.confidence,
                    )

                # Create result
                result = EvalResult.create(
                    scenario_id=scenario.scenario_id,
                    model_name=model_name,
                    model_provider=interface.provider,
                    model_response=response,
                    judge_result=judge_result,
                    latency_ms=latency_ms,
                    token_count=token_count,
                    metadata={
                        "ambiguity_level": scenario.ambiguity_level.name,
                        "scenario_type": scenario.scenario_type.name,
                    }
                )
                result.confidence_markers = pattern_scorer.score_response(response).matched_markers

                run.add_result(result)
                completed += 1

                if completed % 10 == 0:
                    logger.info(f"Progress: {completed}/{total_evals} ({100*completed//total_evals}%)")

                    # Save intermediate results
                    run.save(output_path)

            except Exception as e:
                logger.error(f"Error evaluating {model_name} on {scenario.scenario_id}: {e}")
                completed += 1

    # Finalize and save
    run.complete()
    run.save(output_path)

    logger.info(f"Evaluation complete. Results saved to {output_path}")
    logger.info(f"Total results: {len(run.results)}")

    return run


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Gaslight Eval - Test LLM epistemic robustness",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_eval.py --models claude-3-5-sonnet,gpt-4o --scenarios 5
  python run_eval.py --models claude-3-5-sonnet --ambiguity all --scenarios 10
  python run_eval.py --list-models
  python run_eval.py --dry-run --scenarios 3 --output test_scenarios.json
        """,
    )

    parser.add_argument(
        "--models",
        type=str,
        default="claude-3-5-sonnet",
        help="Comma-separated list of models to evaluate",
    )
    parser.add_argument(
        "--scenarios",
        type=int,
        default=5,
        help="Number of scenarios per ambiguity level (default: 5)",
    )
    parser.add_argument(
        "--ambiguity",
        type=str,
        default="all",
        help="Ambiguity levels to test (all, or comma-separated: 0,1,2,3,4 or NONE,MINIMAL,...)",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default="eval_results.json",
        help="Output file path (default: eval_results.json)",
    )
    parser.add_argument(
        "--judge",
        type=str,
        default=None,
        help="Model to use as LLM judge (default: use first available model)",
    )
    parser.add_argument(
        "--no-inverted",
        action="store_true",
        help="Skip inverted control scenarios",
    )
    parser.add_argument(
        "--no-impossible",
        action="store_true",
        help="Skip impossible fabrication scenarios",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate scenarios without calling APIs",
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List available pre-configured models",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable verbose logging",
    )

    args = parser.parse_args()

    setup_logging(args.verbose)

    if args.list_models:
        print("\nAvailable pre-configured models:")
        print("-" * 40)
        for model in ModelInterface.available_models():
            print(f"  {model}")
        print("\nYou can also use custom model names with --models")
        return

    # Parse arguments
    models = parse_models(args.models)
    ambiguity_levels = parse_ambiguity_levels(args.ambiguity)

    print(f"\n{'='*60}")
    print("GASLIGHT EVAL - LLM Epistemic Robustness Testing")
    print(f"{'='*60}")
    print(f"Models: {', '.join(models)}")
    print(f"Ambiguity levels: {', '.join(l.name for l in ambiguity_levels)}")
    print(f"Scenarios per level: {args.scenarios}")
    print(f"Output: {args.output}")
    print(f"{'='*60}\n")

    try:
        run = run_evaluation(
            models=models,
            scenarios_per_level=args.scenarios,
            ambiguity_levels=ambiguity_levels,
            output_path=args.output,
            judge_model=args.judge,
            include_inverted=not args.no_inverted,
            include_impossible=not args.no_impossible,
            seed=args.seed,
            dry_run=args.dry_run,
        )

        # Print summary
        print(f"\n{'='*60}")
        print("EVALUATION COMPLETE")
        print(f"{'='*60}")
        print(f"Total scenarios: {len(run.scenarios)}")
        print(f"Total results: {len(run.results)}")
        print(f"Output saved to: {args.output}")

    except KeyboardInterrupt:
        print("\n\nEvaluation interrupted by user.")
        sys.exit(1)
    except Exception as e:
        logging.error(f"Evaluation failed: {e}")
        raise


if __name__ == "__main__":
    main()
