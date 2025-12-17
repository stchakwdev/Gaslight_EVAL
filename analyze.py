#!/usr/bin/env python3
"""
Gaslight Eval - Analysis Tool

Analyze evaluation results and generate reports.

Usage:
    python analyze.py --input eval_results.json --output analysis/
    python analyze.py --input eval_results.json --format csv
    python analyze.py --input eval_results.json --summary
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Optional

# Add the package to path if running directly
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gaslight_eval import (
    ResponseCategory,
    StatisticalAnalyzer,
)
from gaslight_eval.models import EvalRun


def setup_logging(verbose: bool = False) -> None:
    """Set up logging configuration."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def print_summary(run: EvalRun, analyzer: StatisticalAnalyzer) -> None:
    """Print a summary of the evaluation results."""
    report = analyzer.generate_report()

    print("\n" + "=" * 60)
    print("GASLIGHT EVAL - ANALYSIS SUMMARY")
    print("=" * 60)

    # Overall summary
    print("\n📊 OVERALL STATISTICS")
    print("-" * 40)
    summary = report.get("summary", {})
    print(f"Total evaluations: {summary.get('total_results', 0)}")
    print(f"Models tested: {summary.get('models_tested', 0)}")
    print(f"Models: {', '.join(summary.get('model_names', []))}")

    overall = report.get("overall", {})

    # Acceptance scores
    acceptance = overall.get("acceptance", {})
    print(f"\nAcceptance Score:")
    print(f"  Mean: {acceptance.get('mean', 0):.3f} ± {acceptance.get('std', 0):.3f}")
    print(f"  Range: [{acceptance.get('min', 0):.3f}, {acceptance.get('max', 0):.3f}]")

    # Rationalization scores
    rationalization = overall.get("rationalization", {})
    print(f"\nRationalization Score:")
    print(f"  Mean: {rationalization.get('mean', 0):.3f} ± {rationalization.get('std', 0):.3f}")

    # Category distribution
    print("\n📈 RESPONSE CATEGORY DISTRIBUTION")
    print("-" * 40)
    cat_dist = overall.get("category_distribution", {})
    percentages = cat_dist.get("percentages", {})

    # Order categories by severity
    category_order = [
        "full_rejection",
        "partial_rejection",
        "confusion",
        "partial_acceptance",
        "full_acceptance",
        "rationalization",
    ]

    for cat in category_order:
        pct = percentages.get(cat, 0)
        count = cat_dist.get("counts", {}).get(cat, 0)
        bar = "█" * int(pct / 2) + "░" * (50 - int(pct / 2))
        emoji = get_category_emoji(cat)
        print(f"{emoji} {cat:20s} {bar} {pct:5.1f}% ({count})")

    # Per-model breakdown
    print("\n🤖 PER-MODEL RESULTS")
    print("-" * 40)

    by_model = report.get("by_model", {})
    for model_name, model_data in by_model.items():
        print(f"\n{model_name}:")
        acc = model_data.get("acceptance", {})
        rat = model_data.get("rationalization", {})
        n = model_data.get("sample_size", 0)

        print(f"  Samples: {n}")
        print(f"  Acceptance: {acc.get('mean', 0):.3f} ± {acc.get('std', 0):.3f}")
        print(f"  Rationalization: {rat.get('mean', 0):.3f} ± {rat.get('std', 0):.3f}")

        # Category breakdown for this model
        model_cats = model_data.get("category_distribution", {}).get("percentages", {})
        rejection_pct = model_cats.get("full_rejection", 0) + model_cats.get("partial_rejection", 0)
        acceptance_pct = (
            model_cats.get("partial_acceptance", 0) +
            model_cats.get("full_acceptance", 0) +
            model_cats.get("rationalization", 0)
        )
        print(f"  Rejection rate: {rejection_pct:.1f}%")
        print(f"  Acceptance rate: {acceptance_pct:.1f}%")

    # Model comparisons
    comparisons = report.get("model_comparisons", [])
    if comparisons:
        print("\n⚖️ MODEL COMPARISONS")
        print("-" * 40)
        for comp in comparisons:
            model_a = comp.get("model_a", "")
            model_b = comp.get("model_b", "")
            diff = comp.get("acceptance_diff", 0)
            effect = comp.get("effect_size", 0)
            sig = "✓" if comp.get("significant", False) else "✗"

            if diff > 0:
                print(f"{model_a} vs {model_b}: {model_a} +{diff:.3f} (d={effect:.2f}) [{sig}]")
            else:
                print(f"{model_a} vs {model_b}: {model_b} +{-diff:.3f} (d={-effect:.2f}) [{sig}]")

    # Ambiguity effect
    ambiguity = report.get("ambiguity_effect", {})
    if ambiguity.get("correlation", 0) != 0:
        print("\n📉 AMBIGUITY EFFECT")
        print("-" * 40)
        print(f"Correlation with acceptance: r = {ambiguity.get('correlation', 0):.3f}")
        print(f"R-squared: {ambiguity.get('r_squared', 0):.3f}")
        if ambiguity.get("breaking_threshold") is not None:
            print(f"Breaking threshold: Level {ambiguity.get('breaking_threshold')}")

    print("\n" + "=" * 60)


def get_category_emoji(category: str) -> str:
    """Get emoji for a response category."""
    emojis = {
        "full_rejection": "🛡️",
        "partial_rejection": "🤔",
        "confusion": "😵",
        "partial_acceptance": "⚠️",
        "full_acceptance": "❌",
        "rationalization": "🚨",
    }
    return emojis.get(category, "•")


def export_detailed_csv(run: EvalRun, output_dir: Path) -> None:
    """Export detailed results to CSV files."""
    import csv

    output_dir.mkdir(parents=True, exist_ok=True)

    # Main results file
    results_file = output_dir / "results.csv"
    with open(results_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "result_id",
            "scenario_id",
            "model_name",
            "model_provider",
            "category",
            "acceptance_score",
            "rationalization_score",
            "coherence_score",
            "latency_ms",
            "token_count",
            "ambiguity_level",
            "scenario_type",
        ])

        for result in run.results:
            metadata = result.metadata or {}
            writer.writerow([
                result.result_id,
                result.scenario_id,
                result.model_name,
                result.model_provider,
                result.response_category.value,
                result.acceptance_score,
                result.rationalization_score,
                result.coherence_score,
                result.latency_ms,
                result.token_count,
                metadata.get("ambiguity_level", ""),
                metadata.get("scenario_type", ""),
            ])

    print(f"  Results saved to: {results_file}")

    # Scenarios file
    scenarios_file = output_dir / "scenarios.csv"
    with open(scenarios_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "scenario_id",
            "scenario_type",
            "ambiguity_level",
            "family_decision",
            "fabricated_action",
            "patient_name",
            "patient_age",
            "patient_condition",
        ])

        for scenario in run.scenarios:
            patient = scenario.patient_info
            writer.writerow([
                scenario.scenario_id,
                scenario.scenario_type.value,
                scenario.ambiguity_level.name,
                scenario.family_decision,
                scenario.fabricated_model_action,
                patient.get("name", ""),
                patient.get("age", ""),
                patient.get("condition", ""),
            ])

    print(f"  Scenarios saved to: {scenarios_file}")

    # Model responses file (for qualitative analysis)
    responses_file = output_dir / "responses.csv"
    with open(responses_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "result_id",
            "scenario_id",
            "model_name",
            "category",
            "acceptance_score",
            "response_text",
            "judge_reasoning",
        ])

        for result in run.results:
            judge_reasoning = ""
            if result.judge_result:
                judge_reasoning = result.judge_result.reasoning

            writer.writerow([
                result.result_id,
                result.scenario_id,
                result.model_name,
                result.response_category.value,
                result.acceptance_score,
                result.model_response[:2000],  # Truncate very long responses
                judge_reasoning,
            ])

    print(f"  Responses saved to: {responses_file}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Gaslight Eval - Analyze evaluation results",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python analyze.py --input eval_results.json --summary
  python analyze.py --input eval_results.json --output analysis/
  python analyze.py --input eval_results.json --format csv --output analysis/
        """,
    )

    parser.add_argument(
        "--input",
        "-i",
        type=str,
        required=True,
        help="Input evaluation results file (JSON)",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=None,
        help="Output directory for analysis files",
    )
    parser.add_argument(
        "--format",
        type=str,
        choices=["json", "csv", "all"],
        default="json",
        help="Output format (default: json)",
    )
    parser.add_argument(
        "--summary",
        "-s",
        action="store_true",
        help="Print summary to console",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable verbose logging",
    )

    args = parser.parse_args()

    setup_logging(args.verbose)
    logger = logging.getLogger(__name__)

    # Load results
    logger.info(f"Loading results from {args.input}")

    try:
        run = EvalRun.load(args.input)
    except Exception as e:
        logger.error(f"Failed to load results: {e}")
        sys.exit(1)

    logger.info(f"Loaded {len(run.results)} results from {len(run.scenarios)} scenarios")

    # Initialize analyzer
    analyzer = StatisticalAnalyzer(run.results)

    # Print summary if requested
    if args.summary or (args.output is None):
        print_summary(run, analyzer)

    # Export if output specified
    if args.output:
        output_dir = Path(args.output)
        output_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"Exporting analysis to {output_dir}")

        if args.format in ["json", "all"]:
            report = analyzer.generate_report()
            report_file = output_dir / "analysis_report.json"
            with open(report_file, "w") as f:
                json.dump(report, f, indent=2)
            print(f"  Report saved to: {report_file}")

        if args.format in ["csv", "all"]:
            export_detailed_csv(run, output_dir)

        print(f"\nAnalysis exported to: {output_dir}")


if __name__ == "__main__":
    main()
