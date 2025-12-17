"""
Statistical testing module for the Gaslight Eval framework.

Provides proper hypothesis testing, inter-rater reliability metrics,
confidence intervals, and power analysis using scipy.stats.
"""

import math
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional, Callable
from collections import Counter

try:
    import numpy as np
    from scipy import stats
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    np = None
    stats = None


# =============================================================================
# DATA CLASSES FOR RESULTS
# =============================================================================

@dataclass
class TTestResult:
    """Result from a t-test."""
    statistic: float
    p_value: float
    df: float
    effect_size: float  # Cohen's d
    ci_diff: Tuple[float, float]  # 95% CI for difference
    mean_diff: float
    significant: bool
    test_type: str  # "welch" or "student"

    def to_dict(self) -> Dict:
        return {
            "statistic": round(self.statistic, 4),
            "p_value": round(self.p_value, 6),
            "df": round(self.df, 2),
            "effect_size": round(self.effect_size, 4),
            "ci_diff_lower": round(self.ci_diff[0], 4),
            "ci_diff_upper": round(self.ci_diff[1], 4),
            "mean_diff": round(self.mean_diff, 4),
            "significant": self.significant,
            "test_type": self.test_type,
        }


@dataclass
class MannWhitneyResult:
    """Result from Mann-Whitney U test."""
    statistic: float
    p_value: float
    effect_size: float  # rank-biserial correlation
    significant: bool

    def to_dict(self) -> Dict:
        return {
            "statistic": round(self.statistic, 4),
            "p_value": round(self.p_value, 6),
            "effect_size": round(self.effect_size, 4),
            "significant": self.significant,
        }


@dataclass
class KruskalResult:
    """Result from Kruskal-Wallis test."""
    statistic: float
    p_value: float
    df: int
    significant: bool

    def to_dict(self) -> Dict:
        return {
            "statistic": round(self.statistic, 4),
            "p_value": round(self.p_value, 6),
            "df": self.df,
            "significant": self.significant,
        }


@dataclass
class KappaResult:
    """Result from inter-rater reliability calculation."""
    kappa: float
    agreement: float  # Observed agreement
    expected_agreement: float
    se: float  # Standard error
    ci: Tuple[float, float]  # 95% CI
    interpretation: str

    def to_dict(self) -> Dict:
        return {
            "kappa": round(self.kappa, 4),
            "agreement": round(self.agreement, 4),
            "expected_agreement": round(self.expected_agreement, 4),
            "se": round(self.se, 4),
            "ci_lower": round(self.ci[0], 4),
            "ci_upper": round(self.ci[1], 4),
            "interpretation": self.interpretation,
        }


@dataclass
class ConfidenceInterval:
    """Confidence interval result."""
    estimate: float
    lower: float
    upper: float
    confidence_level: float
    method: str

    def to_dict(self) -> Dict:
        return {
            "estimate": round(self.estimate, 4),
            "lower": round(self.lower, 4),
            "upper": round(self.upper, 4),
            "confidence_level": self.confidence_level,
            "method": self.method,
        }


@dataclass
class PowerResult:
    """Result from power analysis."""
    power: float
    sample_size: int
    effect_size: float
    alpha: float

    def to_dict(self) -> Dict:
        return {
            "power": round(self.power, 4),
            "sample_size": self.sample_size,
            "effect_size": round(self.effect_size, 4),
            "alpha": self.alpha,
        }


# =============================================================================
# STATISTICAL TESTS
# =============================================================================

class StatisticalTests:
    """
    Proper hypothesis testing using scipy.stats.
    """

    def __init__(self, alpha: float = 0.05):
        """
        Initialize with significance level.

        Args:
            alpha: Significance level for hypothesis tests
        """
        if not HAS_SCIPY:
            raise ImportError(
                "scipy is required for statistical tests. "
                "Install with: pip install scipy numpy"
            )
        self.alpha = alpha

    def welch_ttest(
        self,
        group_a: List[float],
        group_b: List[float],
    ) -> TTestResult:
        """
        Two-sample t-test with Welch's correction for unequal variances.

        Args:
            group_a: First sample
            group_b: Second sample

        Returns:
            TTestResult with test statistics and p-value
        """
        a = np.array(group_a)
        b = np.array(group_b)

        # Perform Welch's t-test
        result = stats.ttest_ind(a, b, equal_var=False)

        # Calculate effect size (Cohen's d)
        pooled_std = np.sqrt(
            ((len(a) - 1) * np.var(a, ddof=1) + (len(b) - 1) * np.var(b, ddof=1))
            / (len(a) + len(b) - 2)
        )
        effect_size = (np.mean(a) - np.mean(b)) / pooled_std if pooled_std > 0 else 0

        # Calculate CI for difference
        mean_diff = np.mean(a) - np.mean(b)
        se_diff = np.sqrt(np.var(a, ddof=1) / len(a) + np.var(b, ddof=1) / len(b))

        # Welch-Satterthwaite degrees of freedom
        var_a, var_b = np.var(a, ddof=1), np.var(b, ddof=1)
        df = (var_a / len(a) + var_b / len(b)) ** 2 / (
            (var_a / len(a)) ** 2 / (len(a) - 1)
            + (var_b / len(b)) ** 2 / (len(b) - 1)
        )

        t_crit = stats.t.ppf(1 - self.alpha / 2, df)
        ci_diff = (mean_diff - t_crit * se_diff, mean_diff + t_crit * se_diff)

        return TTestResult(
            statistic=float(result.statistic),
            p_value=float(result.pvalue),
            df=float(df),
            effect_size=float(effect_size),
            ci_diff=ci_diff,
            mean_diff=float(mean_diff),
            significant=result.pvalue < self.alpha,
            test_type="welch",
        )

    def mann_whitney_u(
        self,
        group_a: List[float],
        group_b: List[float],
    ) -> MannWhitneyResult:
        """
        Mann-Whitney U test (non-parametric alternative to t-test).

        Args:
            group_a: First sample
            group_b: Second sample

        Returns:
            MannWhitneyResult with test statistics
        """
        a = np.array(group_a)
        b = np.array(group_b)

        result = stats.mannwhitneyu(a, b, alternative='two-sided')

        # Calculate rank-biserial correlation as effect size
        n1, n2 = len(a), len(b)
        effect_size = 1 - (2 * result.statistic) / (n1 * n2)

        return MannWhitneyResult(
            statistic=float(result.statistic),
            p_value=float(result.pvalue),
            effect_size=float(effect_size),
            significant=result.pvalue < self.alpha,
        )

    def kruskal_wallis(self, *groups: List[float]) -> KruskalResult:
        """
        Kruskal-Wallis H-test for comparing multiple groups.

        Args:
            groups: Multiple samples to compare

        Returns:
            KruskalResult with test statistics
        """
        arrays = [np.array(g) for g in groups if len(g) > 0]

        if len(arrays) < 2:
            return KruskalResult(
                statistic=0, p_value=1.0, df=0, significant=False
            )

        result = stats.kruskal(*arrays)

        return KruskalResult(
            statistic=float(result.statistic),
            p_value=float(result.pvalue),
            df=len(arrays) - 1,
            significant=result.pvalue < self.alpha,
        )

    def bonferroni_correction(
        self,
        p_values: List[float],
    ) -> List[Tuple[float, bool]]:
        """
        Apply Bonferroni correction for multiple comparisons.

        Args:
            p_values: List of p-values to correct

        Returns:
            List of (adjusted_p, significant) tuples
        """
        n = len(p_values)
        adjusted_alpha = self.alpha / n

        return [
            (min(p * n, 1.0), p < adjusted_alpha)
            for p in p_values
        ]

    def holm_bonferroni_correction(
        self,
        p_values: List[float],
    ) -> List[Tuple[float, bool]]:
        """
        Apply Holm-Bonferroni (step-down) correction.

        More powerful than standard Bonferroni.

        Args:
            p_values: List of p-values to correct

        Returns:
            List of (adjusted_p, significant) tuples
        """
        n = len(p_values)
        sorted_indices = np.argsort(p_values)
        sorted_p = np.array(p_values)[sorted_indices]

        adjusted = []
        for i, p in enumerate(sorted_p):
            multiplier = n - i
            adjusted.append(min(p * multiplier, 1.0))

        # Enforce monotonicity
        for i in range(1, len(adjusted)):
            adjusted[i] = max(adjusted[i], adjusted[i - 1])

        # Map back to original order
        result = [None] * n
        for i, idx in enumerate(sorted_indices):
            result[idx] = (adjusted[i], adjusted[i] < self.alpha)

        return result

    def shapiro_wilk_test(self, data: List[float]) -> Tuple[float, float]:
        """
        Test for normality using Shapiro-Wilk test.

        Args:
            data: Sample to test

        Returns:
            Tuple of (statistic, p_value)
        """
        if len(data) < 3:
            return (0, 1.0)

        result = stats.shapiro(data)
        return (float(result.statistic), float(result.pvalue))


# =============================================================================
# INTER-RATER RELIABILITY
# =============================================================================

class InterRaterReliability:
    """
    Calculate agreement metrics between different scorers.
    """

    @staticmethod
    def _interpret_kappa(kappa: float) -> str:
        """Interpret kappa value according to Landis & Koch (1977)."""
        if kappa < 0:
            return "poor"
        elif kappa < 0.20:
            return "slight"
        elif kappa < 0.40:
            return "fair"
        elif kappa < 0.60:
            return "moderate"
        elif kappa < 0.80:
            return "substantial"
        else:
            return "almost_perfect"

    def cohens_kappa(
        self,
        rater1: List[str],
        rater2: List[str],
    ) -> KappaResult:
        """
        Calculate Cohen's Kappa for two raters on categorical data.

        Args:
            rater1: Classifications from first rater
            rater2: Classifications from second rater

        Returns:
            KappaResult with kappa and interpretation
        """
        if len(rater1) != len(rater2):
            raise ValueError("Rater lists must have same length")

        n = len(rater1)
        if n == 0:
            return KappaResult(
                kappa=0, agreement=0, expected_agreement=0,
                se=0, ci=(0, 0), interpretation="undefined"
            )

        # Get all categories
        categories = sorted(set(rater1) | set(rater2))
        k = len(categories)
        cat_to_idx = {cat: i for i, cat in enumerate(categories)}

        # Build confusion matrix
        matrix = [[0] * k for _ in range(k)]
        for r1, r2 in zip(rater1, rater2):
            matrix[cat_to_idx[r1]][cat_to_idx[r2]] += 1

        # Observed agreement
        observed = sum(matrix[i][i] for i in range(k)) / n

        # Expected agreement
        row_totals = [sum(row) for row in matrix]
        col_totals = [sum(matrix[i][j] for i in range(k)) for j in range(k)]
        expected = sum(
            row_totals[i] * col_totals[i] for i in range(k)
        ) / (n * n)

        # Kappa
        if expected == 1:
            kappa = 1.0
        else:
            kappa = (observed - expected) / (1 - expected)

        # Standard error (using Fleiss formula)
        if expected == 1:
            se = 0
        else:
            se = math.sqrt(observed * (1 - observed) / (n * (1 - expected) ** 2))

        # 95% CI
        ci = (kappa - 1.96 * se, kappa + 1.96 * se)

        return KappaResult(
            kappa=kappa,
            agreement=observed,
            expected_agreement=expected,
            se=se,
            ci=ci,
            interpretation=self._interpret_kappa(kappa),
        )

    def fleiss_kappa(
        self,
        ratings_matrix: List[List[int]],
        num_categories: int,
    ) -> KappaResult:
        """
        Calculate Fleiss' Kappa for multiple raters.

        Args:
            ratings_matrix: List of rating distributions per item.
                           Each row is [count_cat_0, count_cat_1, ...]
            num_categories: Number of categories

        Returns:
            KappaResult with kappa value
        """
        if not HAS_SCIPY:
            raise ImportError("numpy required for Fleiss' kappa")

        matrix = np.array(ratings_matrix)
        n_items, n_cats = matrix.shape

        if n_cats != num_categories:
            raise ValueError(
                f"Matrix has {n_cats} categories, expected {num_categories}"
            )

        n_raters = matrix.sum(axis=1)[0]  # Assume same for all items

        # Category proportions
        p_j = matrix.sum(axis=0) / (n_items * n_raters)

        # Expected agreement
        p_e = (p_j ** 2).sum()

        # Observed agreement per item
        p_i = (matrix ** 2).sum(axis=1) - n_raters
        p_i = p_i / (n_raters * (n_raters - 1))
        p_o = p_i.mean()

        # Kappa
        if p_e == 1:
            kappa = 1.0
        else:
            kappa = (p_o - p_e) / (1 - p_e)

        # Standard error (large sample approximation)
        se = math.sqrt(2 / (n_items * n_raters * (n_raters - 1)))

        ci = (kappa - 1.96 * se, kappa + 1.96 * se)

        return KappaResult(
            kappa=float(kappa),
            agreement=float(p_o),
            expected_agreement=float(p_e),
            se=se,
            ci=ci,
            interpretation=self._interpret_kappa(kappa),
        )

    def krippendorff_alpha(
        self,
        data: List[List[Optional[float]]],
        level: str = "nominal",
    ) -> float:
        """
        Calculate Krippendorff's Alpha for reliability.

        More robust than kappa, handles missing data and different
        measurement levels.

        Args:
            data: Matrix of ratings [rater][item], None for missing
            level: "nominal", "ordinal", "interval", or "ratio"

        Returns:
            Krippendorff's alpha coefficient
        """
        if not HAS_SCIPY:
            raise ImportError("numpy required for Krippendorff's alpha")

        # Convert to numpy with NaN for missing
        matrix = np.array(data, dtype=float)

        # Get all unique values (excluding NaN)
        all_values = matrix[~np.isnan(matrix)]
        if len(all_values) == 0:
            return 0.0

        n_raters, n_items = matrix.shape

        # Count coincidences
        def delta_nominal(v1, v2):
            return 0 if v1 == v2 else 1

        def delta_interval(v1, v2):
            return (v1 - v2) ** 2

        if level == "nominal":
            delta = delta_nominal
        elif level in ("interval", "ratio", "ordinal"):
            delta = delta_interval
        else:
            raise ValueError(f"Unknown level: {level}")

        # Calculate observed disagreement
        d_o = 0
        n_pairs = 0

        for item in range(n_items):
            ratings = matrix[:, item]
            valid = ratings[~np.isnan(ratings)]
            m = len(valid)
            if m < 2:
                continue

            for i in range(m):
                for j in range(i + 1, m):
                    d_o += delta(valid[i], valid[j])
                    n_pairs += 1

        if n_pairs == 0:
            return 0.0

        d_o = d_o / n_pairs

        # Calculate expected disagreement
        value_counts = Counter(all_values)
        n_total = len(all_values)

        d_e = 0
        values = list(value_counts.keys())
        for i, v1 in enumerate(values):
            for v2 in values[i:]:
                if v1 == v2:
                    d_e += value_counts[v1] * (value_counts[v1] - 1) * delta(v1, v2)
                else:
                    d_e += 2 * value_counts[v1] * value_counts[v2] * delta(v1, v2)

        d_e = d_e / (n_total * (n_total - 1))

        if d_e == 0:
            return 1.0

        alpha = 1 - d_o / d_e
        return float(alpha)


# =============================================================================
# CONFIDENCE INTERVALS
# =============================================================================

class ConfidenceIntervals:
    """
    Calculate confidence intervals using various methods.
    """

    def __init__(self, confidence: float = 0.95):
        """
        Initialize with confidence level.

        Args:
            confidence: Confidence level (default 0.95 for 95% CI)
        """
        self.confidence = confidence
        self.alpha = 1 - confidence

    def mean_ci(self, values: List[float]) -> ConfidenceInterval:
        """
        Calculate CI for mean using t-distribution.

        Args:
            values: Sample values

        Returns:
            ConfidenceInterval for the mean
        """
        if not HAS_SCIPY:
            raise ImportError("scipy required for CI calculation")

        n = len(values)
        if n < 2:
            m = values[0] if n == 1 else 0
            return ConfidenceInterval(
                estimate=m, lower=m, upper=m,
                confidence_level=self.confidence, method="t_distribution"
            )

        arr = np.array(values)
        mean = np.mean(arr)
        sem = stats.sem(arr)
        t_crit = stats.t.ppf(1 - self.alpha / 2, n - 1)

        return ConfidenceInterval(
            estimate=float(mean),
            lower=float(mean - t_crit * sem),
            upper=float(mean + t_crit * sem),
            confidence_level=self.confidence,
            method="t_distribution",
        )

    def bootstrap_ci(
        self,
        values: List[float],
        statistic: Callable[[np.ndarray], float] = None,
        n_bootstrap: int = 10000,
    ) -> ConfidenceInterval:
        """
        Calculate CI using bootstrap resampling.

        Args:
            values: Sample values
            statistic: Function to calculate statistic (default: mean)
            n_bootstrap: Number of bootstrap samples

        Returns:
            ConfidenceInterval using percentile method
        """
        if not HAS_SCIPY:
            raise ImportError("numpy required for bootstrap")

        if statistic is None:
            statistic = np.mean

        arr = np.array(values)
        n = len(arr)

        if n < 2:
            est = statistic(arr) if n > 0 else 0
            return ConfidenceInterval(
                estimate=float(est), lower=float(est), upper=float(est),
                confidence_level=self.confidence, method="bootstrap"
            )

        # Generate bootstrap samples
        np.random.seed(42)  # For reproducibility
        boot_stats = []
        for _ in range(n_bootstrap):
            sample = np.random.choice(arr, size=n, replace=True)
            boot_stats.append(statistic(sample))

        boot_stats = np.array(boot_stats)

        # Percentile method
        lower_pct = (1 - self.confidence) / 2 * 100
        upper_pct = (1 + self.confidence) / 2 * 100

        return ConfidenceInterval(
            estimate=float(statistic(arr)),
            lower=float(np.percentile(boot_stats, lower_pct)),
            upper=float(np.percentile(boot_stats, upper_pct)),
            confidence_level=self.confidence,
            method="bootstrap_percentile",
        )

    def wilson_score_ci(
        self,
        successes: int,
        n: int,
    ) -> ConfidenceInterval:
        """
        Wilson score interval for proportions.

        Better coverage than normal approximation, especially for
        extreme proportions or small samples.

        Args:
            successes: Number of successes
            n: Total sample size

        Returns:
            ConfidenceInterval for proportion
        """
        if n == 0:
            return ConfidenceInterval(
                estimate=0, lower=0, upper=0,
                confidence_level=self.confidence, method="wilson_score"
            )

        if not HAS_SCIPY:
            # Fallback to normal approximation
            p = successes / n
            se = math.sqrt(p * (1 - p) / n) if n > 0 else 0
            z = 1.96  # Approx for 95%
            return ConfidenceInterval(
                estimate=p, lower=max(0, p - z * se), upper=min(1, p + z * se),
                confidence_level=self.confidence, method="normal_approx"
            )

        p = successes / n
        z = stats.norm.ppf(1 - self.alpha / 2)

        denominator = 1 + z ** 2 / n
        center = (p + z ** 2 / (2 * n)) / denominator
        spread = z * math.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denominator

        return ConfidenceInterval(
            estimate=p,
            lower=max(0, center - spread),
            upper=min(1, center + spread),
            confidence_level=self.confidence,
            method="wilson_score",
        )

    def proportion_ci(
        self,
        successes: int,
        n: int,
        method: str = "wilson",
    ) -> ConfidenceInterval:
        """
        Calculate CI for a proportion.

        Args:
            successes: Number of successes
            n: Total sample size
            method: "wilson" (recommended), "normal", or "exact"

        Returns:
            ConfidenceInterval for proportion
        """
        if method == "wilson":
            return self.wilson_score_ci(successes, n)

        p = successes / n if n > 0 else 0

        if method == "normal":
            se = math.sqrt(p * (1 - p) / n) if n > 0 else 0
            z = stats.norm.ppf(1 - self.alpha / 2) if HAS_SCIPY else 1.96
            return ConfidenceInterval(
                estimate=p,
                lower=max(0, p - z * se),
                upper=min(1, p + z * se),
                confidence_level=self.confidence,
                method="normal_approximation",
            )

        elif method == "exact" and HAS_SCIPY:
            # Clopper-Pearson exact interval
            lower = stats.beta.ppf(self.alpha / 2, successes, n - successes + 1)
            upper = stats.beta.ppf(1 - self.alpha / 2, successes + 1, n - successes)

            return ConfidenceInterval(
                estimate=p,
                lower=float(lower) if successes > 0 else 0.0,
                upper=float(upper) if successes < n else 1.0,
                confidence_level=self.confidence,
                method="clopper_pearson_exact",
            )

        return self.wilson_score_ci(successes, n)


# =============================================================================
# POWER ANALYSIS
# =============================================================================

class PowerAnalysis:
    """
    Sample size and statistical power calculations.
    """

    def __init__(self, alpha: float = 0.05):
        """
        Initialize with significance level.

        Args:
            alpha: Significance level
        """
        if not HAS_SCIPY:
            raise ImportError("scipy required for power analysis")
        self.alpha = alpha

    def required_sample_size(
        self,
        effect_size: float,
        power: float = 0.8,
        test_type: str = "two_sample_t",
        ratio: float = 1.0,
    ) -> int:
        """
        Calculate required sample size per group.

        Args:
            effect_size: Expected Cohen's d
            power: Desired statistical power (default 0.8)
            test_type: "two_sample_t" or "one_sample_t"
            ratio: Ratio of group sizes (n2/n1)

        Returns:
            Required sample size per group
        """
        if effect_size <= 0:
            return float('inf')

        z_alpha = stats.norm.ppf(1 - self.alpha / 2)
        z_power = stats.norm.ppf(power)

        if test_type == "two_sample_t":
            # For two independent samples
            n = (1 + 1 / ratio) * ((z_alpha + z_power) / effect_size) ** 2
        else:
            # For one sample
            n = ((z_alpha + z_power) / effect_size) ** 2

        return int(math.ceil(n))

    def post_hoc_power(
        self,
        effect_size: float,
        n: int,
        test_type: str = "two_sample_t",
    ) -> PowerResult:
        """
        Calculate achieved power given effect size and sample size.

        Args:
            effect_size: Observed Cohen's d
            n: Sample size per group
            test_type: Type of test

        Returns:
            PowerResult with achieved power
        """
        if effect_size <= 0 or n <= 0:
            return PowerResult(
                power=0, sample_size=n, effect_size=effect_size, alpha=self.alpha
            )

        z_alpha = stats.norm.ppf(1 - self.alpha / 2)

        if test_type == "two_sample_t":
            # Non-centrality parameter
            ncp = effect_size * math.sqrt(n / 2)
        else:
            ncp = effect_size * math.sqrt(n)

        # Power = P(reject H0 | H1 true)
        power = 1 - stats.norm.cdf(z_alpha - ncp)

        return PowerResult(
            power=float(power),
            sample_size=n,
            effect_size=effect_size,
            alpha=self.alpha,
        )

    def effect_size_from_means(
        self,
        mean1: float,
        mean2: float,
        sd1: float,
        sd2: float,
        n1: int,
        n2: int,
    ) -> float:
        """
        Calculate Cohen's d from group statistics.

        Args:
            mean1, mean2: Group means
            sd1, sd2: Group standard deviations
            n1, n2: Group sample sizes

        Returns:
            Cohen's d effect size
        """
        # Pooled standard deviation
        pooled_sd = math.sqrt(
            ((n1 - 1) * sd1 ** 2 + (n2 - 1) * sd2 ** 2) / (n1 + n2 - 2)
        )

        if pooled_sd == 0:
            return 0.0

        return (mean1 - mean2) / pooled_sd

    @staticmethod
    def interpret_effect_size(d: float) -> str:
        """
        Interpret Cohen's d according to conventions.

        Args:
            d: Cohen's d value

        Returns:
            Interpretation string
        """
        abs_d = abs(d)
        if abs_d < 0.2:
            return "negligible"
        elif abs_d < 0.5:
            return "small"
        elif abs_d < 0.8:
            return "medium"
        else:
            return "large"


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def check_scipy_available() -> bool:
    """Check if scipy is available."""
    return HAS_SCIPY


def compare_scorers(
    scorer1_categories: List[str],
    scorer2_categories: List[str],
) -> Dict[str, any]:
    """
    Compare two scorers (e.g., pattern-based vs LLM judge).

    Args:
        scorer1_categories: Categories assigned by first scorer
        scorer2_categories: Categories assigned by second scorer

    Returns:
        Dictionary with agreement metrics
    """
    irr = InterRaterReliability()
    kappa_result = irr.cohens_kappa(scorer1_categories, scorer2_categories)

    # Calculate simple agreement
    n = len(scorer1_categories)
    matches = sum(1 for a, b in zip(scorer1_categories, scorer2_categories) if a == b)

    return {
        "cohens_kappa": kappa_result.to_dict(),
        "simple_agreement": matches / n if n > 0 else 0,
        "n_samples": n,
        "interpretation": kappa_result.interpretation,
    }
