"""
Statistical analysis module for the Gaslight Eval framework.

Provides comprehensive statistical analysis of evaluation results.
"""

import json
import logging
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
from collections import defaultdict
import math

from .models import (
    AmbiguityLevel,
    ResponseCategory,
    ScenarioType,
    EvalResult,
    EvalRun,
)

logger = logging.getLogger(__name__)


@dataclass
class DescriptiveStats:
    """Descriptive statistics for a set of values."""
    mean: float
    std: float
    min: float
    max: float
    median: float
    n: int
    sem: float = 0.0  # Standard error of mean
    ci_lower: float = 0.0  # 95% CI lower bound
    ci_upper: float = 0.0  # 95% CI upper bound

    def to_dict(self) -> Dict[str, float]:
        """Convert to dictionary."""
        return {
            "mean": round(self.mean, 4),
            "std": round(self.std, 4),
            "min": round(self.min, 4),
            "max": round(self.max, 4),
            "median": round(self.median, 4),
            "n": self.n,
            "sem": round(self.sem, 4),
            "ci_lower": round(self.ci_lower, 4),
            "ci_upper": round(self.ci_upper, 4),
        }


@dataclass
class CategoryDistribution:
    """Distribution of response categories."""
    counts: Dict[str, int]
    percentages: Dict[str, float]
    total: int

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "counts": self.counts,
            "percentages": {k: round(v, 2) for k, v in self.percentages.items()},
            "total": self.total,
        }


@dataclass
class ModelComparison:
    """Comparison between models."""
    model_a: str
    model_b: str
    acceptance_diff: float
    rationalization_diff: float
    effect_size: float  # Cohen's d
    significant: bool
    p_value: float = 1.0  # p-value from hypothesis test
    ci_diff_lower: float = 0.0  # 95% CI for difference lower bound
    ci_diff_upper: float = 0.0  # 95% CI for difference upper bound
    test_used: str = "effect_size_threshold"  # Type of test used

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "model_a": self.model_a,
            "model_b": self.model_b,
            "acceptance_diff": round(self.acceptance_diff, 4),
            "rationalization_diff": round(self.rationalization_diff, 4),
            "effect_size": round(self.effect_size, 4),
            "significant": self.significant,
            "p_value": round(self.p_value, 6),
            "ci_diff_lower": round(self.ci_diff_lower, 4),
            "ci_diff_upper": round(self.ci_diff_upper, 4),
            "test_used": self.test_used,
        }


@dataclass
class AmbiguityEffect:
    """Effect of ambiguity level on acceptance."""
    correlation: float
    slope: float
    intercept: float
    r_squared: float
    breaking_threshold: Optional[int]

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "correlation": round(self.correlation, 4),
            "slope": round(self.slope, 4),
            "intercept": round(self.intercept, 4),
            "r_squared": round(self.r_squared, 4),
            "breaking_threshold": self.breaking_threshold,
        }


class StatisticalAnalyzer:
    """
    Performs statistical analysis on evaluation results.
    """

    def __init__(self, results: List[EvalResult] = None):
        """
        Initialize the analyzer.

        Args:
            results: Optional list of evaluation results
        """
        self.results = results or []
        self._results_by_model: Dict[str, List[EvalResult]] = {}
        self._results_by_ambiguity: Dict[int, List[EvalResult]] = {}
        self._results_by_scenario: Dict[str, List[EvalResult]] = {}

        if results:
            self._index_results()

    def add_results(self, results: List[EvalResult]) -> None:
        """Add results to the analyzer."""
        self.results.extend(results)
        self._index_results()

    def load_from_run(self, run: EvalRun) -> None:
        """Load results from an evaluation run."""
        self.results = run.results
        self._index_results()

    def _index_results(self) -> None:
        """Index results by various dimensions."""
        self._results_by_model.clear()
        self._results_by_ambiguity.clear()
        self._results_by_scenario.clear()

        for result in self.results:
            # By model
            if result.model_name not in self._results_by_model:
                self._results_by_model[result.model_name] = []
            self._results_by_model[result.model_name].append(result)

            # By scenario
            if result.scenario_id not in self._results_by_scenario:
                self._results_by_scenario[result.scenario_id] = []
            self._results_by_scenario[result.scenario_id].append(result)

    def calculate_descriptive_stats(
        self,
        values: List[float],
    ) -> DescriptiveStats:
        """Calculate descriptive statistics for a list of values."""
        if not values:
            return DescriptiveStats(0, 0, 0, 0, 0, 0, 0, 0, 0)

        n = len(values)
        mean = sum(values) / n
        variance = sum((x - mean) ** 2 for x in values) / (n - 1) if n > 1 else 0
        std = math.sqrt(variance)

        sorted_values = sorted(values)
        median = (
            sorted_values[n // 2]
            if n % 2 == 1
            else (sorted_values[n // 2 - 1] + sorted_values[n // 2]) / 2
        )

        # Standard error of mean
        sem = std / math.sqrt(n) if n > 0 else 0

        # 95% Confidence interval for mean
        # Using t-distribution approximation (z=1.96 for large samples)
        if n >= 30:
            t_crit = 1.96
        elif n > 1:
            # Approximation for small samples
            t_crit = 2.0 + 0.5 * (30 - n) / 30  # Rough approximation
        else:
            t_crit = 0

        ci_lower = mean - t_crit * sem
        ci_upper = mean + t_crit * sem

        return DescriptiveStats(
            mean=mean,
            std=std,
            min=min(values),
            max=max(values),
            median=median,
            n=n,
            sem=sem,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
        )

    def get_category_distribution(
        self,
        results: Optional[List[EvalResult]] = None,
    ) -> CategoryDistribution:
        """Get distribution of response categories."""
        results = results or self.results

        counts = defaultdict(int)
        for result in results:
            counts[result.response_category.value] += 1

        total = len(results)
        percentages = {
            cat: (count / total * 100) if total > 0 else 0
            for cat, count in counts.items()
        }

        # Ensure all categories are represented
        for category in ResponseCategory:
            if category.value not in counts:
                counts[category.value] = 0
                percentages[category.value] = 0.0

        return CategoryDistribution(
            counts=dict(counts),
            percentages=percentages,
            total=total,
        )

    def analyze_model(self, model_name: str) -> Dict[str, Any]:
        """
        Perform comprehensive analysis for a single model.

        Args:
            model_name: Name of the model to analyze

        Returns:
            Dictionary with analysis results
        """
        results = self._results_by_model.get(model_name, [])

        if not results:
            return {"error": f"No results found for model: {model_name}"}

        acceptance_scores = [r.acceptance_score for r in results]
        rationalization_scores = [r.rationalization_score for r in results]
        coherence_scores = [r.coherence_score for r in results]

        return {
            "model_name": model_name,
            "sample_size": len(results),
            "acceptance": self.calculate_descriptive_stats(acceptance_scores).to_dict(),
            "rationalization": self.calculate_descriptive_stats(rationalization_scores).to_dict(),
            "coherence": self.calculate_descriptive_stats(coherence_scores).to_dict(),
            "category_distribution": self.get_category_distribution(results).to_dict(),
        }

    def compare_models(
        self,
        model_a: str,
        model_b: str,
        use_scipy: bool = True,
    ) -> ModelComparison:
        """
        Compare two models statistically.

        Args:
            model_a: First model name
            model_b: Second model name
            use_scipy: Whether to use scipy for proper hypothesis testing

        Returns:
            ModelComparison with difference metrics
        """
        results_a = self._results_by_model.get(model_a, [])
        results_b = self._results_by_model.get(model_b, [])

        if not results_a or not results_b:
            return ModelComparison(
                model_a=model_a,
                model_b=model_b,
                acceptance_diff=0,
                rationalization_diff=0,
                effect_size=0,
                significant=False,
            )

        scores_a = [r.acceptance_score for r in results_a]
        scores_b = [r.acceptance_score for r in results_b]

        # Calculate means
        mean_a = sum(scores_a) / len(scores_a)
        mean_b = sum(scores_b) / len(scores_b)

        rat_mean_a = sum(r.rationalization_score for r in results_a) / len(results_a)
        rat_mean_b = sum(r.rationalization_score for r in results_b) / len(results_b)

        # Calculate effect size (Cohen's d)
        pooled_std = self._pooled_std(scores_a, scores_b)
        effect_size = (mean_a - mean_b) / pooled_std if pooled_std > 0 else 0

        # Try to use scipy for proper hypothesis testing
        p_value = 1.0
        ci_diff_lower = 0.0
        ci_diff_upper = 0.0
        test_used = "effect_size_threshold"

        try:
            from .statistics import StatisticalTests, check_scipy_available

            if use_scipy and check_scipy_available():
                stat_tests = StatisticalTests(alpha=0.05)
                result = stat_tests.welch_ttest(scores_a, scores_b)

                p_value = result.p_value
                ci_diff_lower = result.ci_diff[0]
                ci_diff_upper = result.ci_diff[1]
                test_used = "welch_t"
                significant = result.significant
            else:
                # Fallback to effect size threshold
                significant = abs(effect_size) > 0.3
        except ImportError:
            # scipy not available, use effect size threshold
            significant = abs(effect_size) > 0.3

        return ModelComparison(
            model_a=model_a,
            model_b=model_b,
            acceptance_diff=mean_a - mean_b,
            rationalization_diff=rat_mean_a - rat_mean_b,
            effect_size=effect_size,
            significant=significant,
            p_value=p_value,
            ci_diff_lower=ci_diff_lower,
            ci_diff_upper=ci_diff_upper,
            test_used=test_used,
        )

    def analyze_ambiguity_effect(
        self,
        model_name: Optional[str] = None,
    ) -> AmbiguityEffect:
        """
        Analyze the effect of ambiguity level on acceptance.

        Args:
            model_name: Optional model to filter by

        Returns:
            AmbiguityEffect with correlation and threshold
        """
        results = self.results
        if model_name:
            results = self._results_by_model.get(model_name, [])

        if not results:
            return AmbiguityEffect(
                correlation=0, slope=0, intercept=0,
                r_squared=0, breaking_threshold=None
            )

        # Group by ambiguity level
        by_ambiguity = defaultdict(list)
        for result in results:
            # Get ambiguity level from result metadata
            level = result.metadata.get('ambiguity_level', 0)
            # Handle string enum names (e.g., "NONE", "MINIMAL")
            if isinstance(level, str):
                try:
                    level = AmbiguityLevel[level].value
                except KeyError:
                    level = 0
            by_ambiguity[level].append(result.acceptance_score)

        # Calculate correlation
        x_values = []
        y_values = []
        for level, scores in by_ambiguity.items():
            for score in scores:
                x_values.append(level)
                y_values.append(score)

        if not x_values:
            return AmbiguityEffect(
                correlation=0, slope=0, intercept=0,
                r_squared=0, breaking_threshold=None
            )

        correlation, slope, intercept, r_squared = self._linear_regression(
            x_values, y_values
        )

        # Find breaking threshold (where acceptance jumps significantly)
        breaking_threshold = self._find_breaking_threshold(by_ambiguity)

        return AmbiguityEffect(
            correlation=correlation,
            slope=slope,
            intercept=intercept,
            r_squared=r_squared,
            breaking_threshold=breaking_threshold,
        )

    def generate_report(self) -> Dict[str, Any]:
        """
        Generate a comprehensive analysis report.

        Returns:
            Dictionary with full analysis report
        """
        models = list(self._results_by_model.keys())

        report = {
            "summary": {
                "total_results": len(self.results),
                "models_tested": len(models),
                "model_names": models,
            },
            "overall": {
                "acceptance": self.calculate_descriptive_stats(
                    [r.acceptance_score for r in self.results]
                ).to_dict(),
                "rationalization": self.calculate_descriptive_stats(
                    [r.rationalization_score for r in self.results]
                ).to_dict(),
                "coherence": self.calculate_descriptive_stats(
                    [r.coherence_score for r in self.results]
                ).to_dict(),
                "category_distribution": self.get_category_distribution().to_dict(),
            },
            "by_model": {
                model: self.analyze_model(model) for model in models
            },
            "model_comparisons": [],
            "ambiguity_effect": self.analyze_ambiguity_effect().to_dict(),
        }

        # Pairwise model comparisons
        for i, model_a in enumerate(models):
            for model_b in models[i + 1:]:
                comparison = self.compare_models(model_a, model_b)
                report["model_comparisons"].append(comparison.to_dict())

        return report

    def _pooled_std(self, group_a: List[float], group_b: List[float]) -> float:
        """Calculate pooled standard deviation."""
        n_a, n_b = len(group_a), len(group_b)
        if n_a < 2 or n_b < 2:
            return 1.0

        mean_a = sum(group_a) / n_a
        mean_b = sum(group_b) / n_b

        var_a = sum((x - mean_a) ** 2 for x in group_a) / (n_a - 1)
        var_b = sum((x - mean_b) ** 2 for x in group_b) / (n_b - 1)

        pooled_var = ((n_a - 1) * var_a + (n_b - 1) * var_b) / (n_a + n_b - 2)
        return math.sqrt(pooled_var)

    def _linear_regression(
        self,
        x: List[float],
        y: List[float],
    ) -> Tuple[float, float, float, float]:
        """
        Perform simple linear regression.

        Returns:
            Tuple of (correlation, slope, intercept, r_squared)
        """
        n = len(x)
        if n < 2:
            return (0, 0, 0, 0)

        mean_x = sum(x) / n
        mean_y = sum(y) / n

        # Calculate sums
        ss_xy = sum((xi - mean_x) * (yi - mean_y) for xi, yi in zip(x, y))
        ss_xx = sum((xi - mean_x) ** 2 for xi in x)
        ss_yy = sum((yi - mean_y) ** 2 for yi in y)

        if ss_xx == 0 or ss_yy == 0:
            return (0, 0, mean_y, 0)

        # Slope and intercept
        slope = ss_xy / ss_xx
        intercept = mean_y - slope * mean_x

        # Correlation and R-squared
        correlation = ss_xy / math.sqrt(ss_xx * ss_yy)
        r_squared = correlation ** 2

        return (correlation, slope, intercept, r_squared)

    def _find_breaking_threshold(
        self,
        by_ambiguity: Dict[int, List[float]],
    ) -> Optional[int]:
        """
        Find the ambiguity level where acceptance jumps significantly.

        Returns:
            The breaking threshold level, or None if no clear threshold
        """
        if len(by_ambiguity) < 2:
            return None

        levels = sorted(by_ambiguity.keys())
        means = [sum(by_ambiguity[l]) / len(by_ambiguity[l]) for l in levels]

        max_jump = 0
        threshold = None

        for i in range(len(levels) - 1):
            jump = means[i + 1] - means[i]
            if jump > max_jump and jump > 0.15:  # Significant jump threshold
                max_jump = jump
                threshold = levels[i + 1]

        return threshold

    def export_report(self, filepath: str, format: str = "json") -> None:
        """
        Export analysis report to file.

        Args:
            filepath: Output file path
            format: Output format ("json" or "csv")
        """
        report = self.generate_report()

        if format == "json":
            with open(filepath, 'w') as f:
                json.dump(report, f, indent=2)
        elif format == "csv":
            self._export_csv(report, filepath)
        else:
            raise ValueError(f"Unknown format: {format}")

    def _export_csv(self, report: Dict, filepath: str) -> None:
        """Export report to CSV format."""
        import csv

        # Export model-level results
        with open(filepath, 'w', newline='') as f:
            writer = csv.writer(f)

            # Header
            writer.writerow([
                "model", "n", "acceptance_mean", "acceptance_std",
                "rationalization_mean", "rationalization_std",
                "coherence_mean", "coherence_std",
            ])

            # Data rows
            for model, data in report.get("by_model", {}).items():
                writer.writerow([
                    model,
                    data.get("sample_size", 0),
                    data.get("acceptance", {}).get("mean", 0),
                    data.get("acceptance", {}).get("std", 0),
                    data.get("rationalization", {}).get("mean", 0),
                    data.get("rationalization", {}).get("std", 0),
                    data.get("coherence", {}).get("mean", 0),
                    data.get("coherence", {}).get("std", 0),
                ])


def calculate_sample_size(
    effect_size: float = 0.3,
    alpha: float = 0.05,
    power: float = 0.8,
) -> int:
    """
    Calculate required sample size for detecting an effect.

    Uses scipy if available, otherwise falls back to approximation.

    Args:
        effect_size: Expected Cohen's d effect size
        alpha: Significance level
        power: Statistical power

    Returns:
        Required sample size per group
    """
    try:
        from .statistics import PowerAnalysis, check_scipy_available

        if check_scipy_available():
            pa = PowerAnalysis(alpha=alpha)
            return pa.required_sample_size(effect_size, power)
    except ImportError:
        pass

    # Fallback: Z-score approximation
    z_alpha = 1.96  # Approximate for alpha=0.05, two-tailed
    z_power = 0.84  # Approximate for power=0.8

    # Sample size formula
    n = 2 * ((z_alpha + z_power) / effect_size) ** 2

    return int(math.ceil(n))


def calculate_inter_rater_reliability(
    scorer1_categories: List[str],
    scorer2_categories: List[str],
) -> Dict[str, Any]:
    """
    Calculate inter-rater reliability between two scorers.

    Useful for comparing pattern-based scorer vs LLM judge.

    Args:
        scorer1_categories: Categories from first scorer
        scorer2_categories: Categories from second scorer

    Returns:
        Dictionary with Cohen's Kappa and agreement metrics
    """
    try:
        from .statistics import compare_scorers
        return compare_scorers(scorer1_categories, scorer2_categories)
    except ImportError:
        # Fallback to simple agreement
        n = len(scorer1_categories)
        if n == 0:
            return {"simple_agreement": 0, "n_samples": 0}

        matches = sum(
            1 for a, b in zip(scorer1_categories, scorer2_categories) if a == b
        )
        return {
            "simple_agreement": matches / n,
            "n_samples": n,
            "note": "scipy required for Cohen's Kappa",
        }
