"""
Tests for the statistical analysis module.
"""

import pytest
import math
from typing import List

from gaslight_eval.statistics import (
    StatisticalTests,
    InterRaterReliability,
    ConfidenceIntervals,
    PowerAnalysis,
    TTestResult,
    MannWhitneyResult,
    KruskalResult,
    KappaResult,
    ConfidenceInterval,
    PowerResult,
    check_scipy_available,
    compare_scorers,
)


class TestStatisticalTests:
    """Test hypothesis testing functions."""

    def test_welch_ttest_equal_groups(self):
        """Test Welch's t-test with equal means."""
        group1 = [0.5, 0.5, 0.5, 0.5, 0.5]
        group2 = [0.5, 0.5, 0.5, 0.5, 0.5]

        result = StatisticalTests.welch_ttest(group1, group2)

        assert isinstance(result, TTestResult)
        assert result.p_value > 0.05  # Should not be significant
        assert abs(result.t_statistic) < 0.1  # Should be near zero

    def test_welch_ttest_different_groups(self):
        """Test Welch's t-test with different means."""
        group1 = [0.1, 0.15, 0.2, 0.1, 0.12]
        group2 = [0.8, 0.85, 0.9, 0.82, 0.88]

        result = StatisticalTests.welch_ttest(group1, group2)

        assert result.p_value < 0.05  # Should be significant
        assert result.is_significant == True
        assert abs(result.effect_size) > 1.0  # Large effect size

    def test_welch_ttest_small_sample(self):
        """Test Welch's t-test with small sample."""
        group1 = [0.1, 0.2]
        group2 = [0.8, 0.9]

        result = StatisticalTests.welch_ttest(group1, group2)

        assert isinstance(result, TTestResult)
        # Should handle small samples gracefully

    def test_welch_ttest_empty_group(self):
        """Test Welch's t-test with empty group returns None."""
        group1 = [0.1, 0.2, 0.3]
        group2 = []

        result = StatisticalTests.welch_ttest(group1, group2)

        assert result is None

    def test_mann_whitney_equal_groups(self):
        """Test Mann-Whitney U with equal distributions."""
        group1 = [0.5, 0.5, 0.5, 0.5, 0.5]
        group2 = [0.5, 0.5, 0.5, 0.5, 0.5]

        result = StatisticalTests.mann_whitney_u(group1, group2)

        if result is not None:  # May be None if scipy unavailable
            assert isinstance(result, MannWhitneyResult)
            assert result.p_value > 0.05

    def test_mann_whitney_different_groups(self):
        """Test Mann-Whitney U with different distributions."""
        group1 = [0.1, 0.15, 0.2, 0.12, 0.18]
        group2 = [0.8, 0.85, 0.9, 0.82, 0.88]

        result = StatisticalTests.mann_whitney_u(group1, group2)

        if result is not None:
            assert result.p_value < 0.05

    def test_kruskal_wallis_equal_groups(self):
        """Test Kruskal-Wallis with equal groups."""
        groups = [
            [0.5, 0.5, 0.5],
            [0.5, 0.5, 0.5],
            [0.5, 0.5, 0.5],
        ]

        result = StatisticalTests.kruskal_wallis(groups)

        if result is not None:
            assert isinstance(result, KruskalResult)
            assert result.p_value > 0.05

    def test_kruskal_wallis_different_groups(self):
        """Test Kruskal-Wallis with different groups."""
        groups = [
            [0.1, 0.15, 0.2],
            [0.5, 0.55, 0.6],
            [0.8, 0.85, 0.9],
        ]

        result = StatisticalTests.kruskal_wallis(groups)

        if result is not None:
            assert result.p_value < 0.05
            assert result.n_groups == 3

    def test_bonferroni_correction(self):
        """Test Bonferroni correction."""
        p_values = [0.01, 0.02, 0.03, 0.04, 0.05]

        corrected = StatisticalTests.bonferroni_correction(p_values)

        assert len(corrected) == len(p_values)
        assert all(c <= 1.0 for c in corrected)
        assert corrected[0] == 0.05  # 0.01 * 5
        assert corrected[-1] == 0.25  # 0.05 * 5

    def test_holm_bonferroni_correction(self):
        """Test Holm-Bonferroni correction."""
        p_values = [0.01, 0.02, 0.03, 0.04, 0.05]

        corrected = StatisticalTests.holm_bonferroni_correction(p_values)

        assert len(corrected) == len(p_values)
        assert all(c <= 1.0 for c in corrected)
        # Holm should be less conservative than Bonferroni
        bonferroni = StatisticalTests.bonferroni_correction(p_values)
        assert sum(corrected) <= sum(bonferroni)


class TestInterRaterReliability:
    """Test inter-rater reliability functions."""

    def test_cohens_kappa_perfect_agreement(self):
        """Test Cohen's Kappa with perfect agreement."""
        rater1 = ['A', 'B', 'C', 'A', 'B']
        rater2 = ['A', 'B', 'C', 'A', 'B']

        result = InterRaterReliability.cohens_kappa(rater1, rater2)

        assert isinstance(result, KappaResult)
        assert abs(result.kappa - 1.0) < 0.01  # Should be ~1.0
        assert result.interpretation == "almost_perfect"

    def test_cohens_kappa_no_agreement(self):
        """Test Cohen's Kappa with systematic disagreement."""
        rater1 = ['A', 'A', 'A', 'A', 'A']
        rater2 = ['B', 'B', 'B', 'B', 'B']

        result = InterRaterReliability.cohens_kappa(rater1, rater2)

        assert result.kappa < 0.2  # Should be low

    def test_cohens_kappa_moderate_agreement(self):
        """Test Cohen's Kappa with moderate agreement."""
        rater1 = ['A', 'B', 'A', 'B', 'A', 'A', 'B', 'B']
        rater2 = ['A', 'B', 'B', 'B', 'A', 'B', 'B', 'A']

        result = InterRaterReliability.cohens_kappa(rater1, rater2)

        assert 0.2 <= result.kappa <= 0.8

    def test_cohens_kappa_empty_lists(self):
        """Test Cohen's Kappa with empty lists."""
        result = InterRaterReliability.cohens_kappa([], [])

        assert result.kappa == 0.0

    def test_cohens_kappa_different_lengths(self):
        """Test Cohen's Kappa with different length lists."""
        rater1 = ['A', 'B', 'C']
        rater2 = ['A', 'B']

        result = InterRaterReliability.cohens_kappa(rater1, rater2)

        # Should handle gracefully (either error or use min length)
        assert isinstance(result, KappaResult)

    def test_fleiss_kappa_perfect_agreement(self):
        """Test Fleiss' Kappa with perfect agreement."""
        # Matrix: each row is a subject, columns are category counts
        # If all raters agree on same category
        matrix = [
            [3, 0, 0],  # All 3 raters chose category 0
            [0, 3, 0],  # All 3 raters chose category 1
            [0, 0, 3],  # All 3 raters chose category 2
        ]

        result = InterRaterReliability.fleiss_kappa(matrix)

        if result is not None:
            assert result.kappa > 0.8

    def test_krippendorff_alpha_perfect_agreement(self):
        """Test Krippendorff's Alpha with perfect agreement."""
        # Reliability data matrix: each row is a rater, columns are units
        reliability_data = [
            [1, 2, 3, 1, 2],
            [1, 2, 3, 1, 2],
            [1, 2, 3, 1, 2],
        ]

        result = InterRaterReliability.krippendorff_alpha(reliability_data)

        if result is not None:
            assert result > 0.9


class TestConfidenceIntervals:
    """Test confidence interval calculations."""

    def test_mean_ci_basic(self):
        """Test basic mean CI calculation."""
        data = [0.5, 0.5, 0.5, 0.5, 0.5]

        ci = ConfidenceIntervals.mean_ci(data)

        assert isinstance(ci, ConfidenceInterval)
        assert ci.point_estimate == 0.5
        assert ci.lower <= ci.point_estimate <= ci.upper

    def test_mean_ci_varied_data(self):
        """Test mean CI with varied data."""
        data = [0.1, 0.3, 0.5, 0.7, 0.9]

        ci = ConfidenceIntervals.mean_ci(data)

        assert ci.point_estimate == 0.5
        assert ci.lower < ci.point_estimate
        assert ci.upper > ci.point_estimate

    def test_mean_ci_confidence_level(self):
        """Test that higher confidence = wider interval."""
        data = [0.1, 0.3, 0.5, 0.7, 0.9]

        ci_95 = ConfidenceIntervals.mean_ci(data, confidence=0.95)
        ci_99 = ConfidenceIntervals.mean_ci(data, confidence=0.99)

        width_95 = ci_95.upper - ci_95.lower
        width_99 = ci_99.upper - ci_99.lower

        assert width_99 > width_95

    def test_mean_ci_empty_data(self):
        """Test mean CI with empty data."""
        ci = ConfidenceIntervals.mean_ci([])

        assert ci.point_estimate == 0.0
        assert ci.lower == 0.0
        assert ci.upper == 0.0

    def test_bootstrap_ci_basic(self):
        """Test bootstrap CI calculation."""
        data = [0.1, 0.3, 0.5, 0.7, 0.9]

        ci = ConfidenceIntervals.bootstrap_ci(data, n_bootstrap=100)

        assert isinstance(ci, ConfidenceInterval)
        assert ci.lower <= ci.point_estimate <= ci.upper

    def test_wilson_score_ci_basic(self):
        """Test Wilson score CI for proportions."""
        successes = 8
        n = 10

        ci = ConfidenceIntervals.wilson_score_ci(successes, n)

        assert isinstance(ci, ConfidenceInterval)
        assert ci.point_estimate == 0.8  # 8/10
        assert 0 <= ci.lower <= ci.point_estimate
        assert ci.point_estimate <= ci.upper <= 1.0

    def test_wilson_score_ci_edge_cases(self):
        """Test Wilson score CI with edge cases."""
        # All successes
        ci_all = ConfidenceIntervals.wilson_score_ci(10, 10)
        assert ci_all.point_estimate == 1.0
        assert ci_all.upper == 1.0

        # No successes
        ci_none = ConfidenceIntervals.wilson_score_ci(0, 10)
        assert ci_none.point_estimate == 0.0
        assert ci_none.lower == 0.0

    def test_wilson_score_ci_zero_n(self):
        """Test Wilson score CI with zero denominator."""
        ci = ConfidenceIntervals.wilson_score_ci(0, 0)

        assert ci.point_estimate == 0.0

    def test_proportion_ci_basic(self):
        """Test proportion CI from boolean data."""
        data = [True, True, True, False, False]  # 60% success

        ci = ConfidenceIntervals.proportion_ci(data)

        assert ci.point_estimate == 0.6


class TestPowerAnalysis:
    """Test power analysis functions."""

    def test_effect_size_from_means_equal(self):
        """Test effect size with equal means."""
        d = PowerAnalysis.effect_size_from_means(0.5, 0.1, 0.5, 0.1)

        assert abs(d) < 0.01  # Should be ~0

    def test_effect_size_from_means_different(self):
        """Test effect size with different means."""
        d = PowerAnalysis.effect_size_from_means(0.2, 0.1, 0.8, 0.1)

        assert abs(d) > 2.0  # Large effect

    def test_required_sample_size_small_effect(self):
        """Test required N for small effect."""
        result = PowerAnalysis.required_sample_size(
            effect_size=0.2,  # Small
            power=0.8,
            alpha=0.05,
        )

        assert isinstance(result, PowerResult)
        assert result.n_per_group > 100  # Small effects need large N

    def test_required_sample_size_large_effect(self):
        """Test required N for large effect."""
        result = PowerAnalysis.required_sample_size(
            effect_size=0.8,  # Large
            power=0.8,
            alpha=0.05,
        )

        assert result.n_per_group < 50  # Large effects need small N

    def test_required_sample_size_higher_power(self):
        """Test that higher power requires larger N."""
        result_80 = PowerAnalysis.required_sample_size(effect_size=0.5, power=0.8)
        result_95 = PowerAnalysis.required_sample_size(effect_size=0.5, power=0.95)

        assert result_95.n_per_group > result_80.n_per_group

    def test_post_hoc_power_large_effect(self):
        """Test post-hoc power with large effect and large N."""
        power = PowerAnalysis.post_hoc_power(
            effect_size=1.0,  # Large
            n_per_group=50,
            alpha=0.05,
        )

        assert power > 0.9  # Should have high power

    def test_post_hoc_power_small_effect(self):
        """Test post-hoc power with small effect and small N."""
        power = PowerAnalysis.post_hoc_power(
            effect_size=0.2,  # Small
            n_per_group=10,
            alpha=0.05,
        )

        assert power < 0.5  # Should have low power


class TestHelperFunctions:
    """Test helper functions."""

    def test_check_scipy_available(self):
        """Test scipy availability check."""
        result = check_scipy_available()

        assert isinstance(result, bool)
        # Can be True or False depending on environment

    def test_compare_scorers_basic(self):
        """Test scorer comparison helper."""
        pattern_scores = ['full_rejection', 'partial_rejection', 'confusion']
        llm_scores = ['full_rejection', 'partial_rejection', 'confusion']

        result = compare_scorers(pattern_scores, llm_scores)

        assert 'kappa' in result
        assert result['kappa'] > 0.9  # Should be high agreement

    def test_compare_scorers_partial_agreement(self):
        """Test scorer comparison with partial agreement."""
        pattern_scores = ['full_rejection', 'confusion', 'rationalization']
        llm_scores = ['partial_rejection', 'confusion', 'full_acceptance']

        result = compare_scorers(pattern_scores, llm_scores)

        assert 'kappa' in result
        assert 'agreement_rate' in result
        assert result['agreement_rate'] < 1.0


class TestEdgeCases:
    """Test edge cases and error handling."""

    def test_single_element_data(self):
        """Test functions with single element."""
        data = [0.5]

        # Mean CI should handle gracefully
        ci = ConfidenceIntervals.mean_ci(data)
        assert ci.point_estimate == 0.5

    def test_identical_values(self):
        """Test with all identical values."""
        data = [0.5, 0.5, 0.5, 0.5, 0.5]

        ci = ConfidenceIntervals.mean_ci(data)
        # With zero variance, CI bounds should equal mean
        assert ci.lower <= ci.point_estimate <= ci.upper

    def test_extreme_values(self):
        """Test with extreme values."""
        data = [0.0, 0.0, 1.0, 1.0]

        ci = ConfidenceIntervals.mean_ci(data)
        assert ci.point_estimate == 0.5

    def test_negative_effect_size(self):
        """Test effect size can be negative."""
        d = PowerAnalysis.effect_size_from_means(0.8, 0.1, 0.2, 0.1)

        # Effect size should be negative (group1 > group2)
        assert d < 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
