
import numpy as np
import scipy.stats as stats
from typing import List, Dict, Tuple
import matplotlib.pyplot as plt

class StatisticalValidator:
    """Comprehensive statistical validation for spacecraft AI."""

    def __init__(self, confidence_level: float = 0.95):
        self.confidence_level = confidence_level

    def validate_performance(self, results: List[float]) -> Dict:
        """Comprehensive statistical analysis of performance."""
        results = np.array(results)

        # Basic statistics
        mean = np.mean(results)
        std = np.std(results)
        median = np.median(results)

        # Confidence interval
        confidence_interval = stats.t.interval(
            self.confidence_level,
            len(results)-1,
            loc=mean,
            scale=stats.sem(results)
        )

        # Normality test
        shapiro_stat, shapiro_p = stats.shapiro(results)
        is_normal = shapiro_p > 0.05

        # Performance classification
        performance_class = self._classify_performance(mean)

        return {
            'mean': mean,
            'std': std,
            'median': median,
            'confidence_interval': confidence_interval,
            'is_normal': is_normal,
            'performance_class': performance_class,
            'sample_size': len(results)
        }

    def compare_models(self, results_a: List[float], results_b: List[float]) -> Dict:
        """Statistical comparison between two models."""

        # Paired t-test
        t_stat, t_p = stats.ttest_rel(results_a, results_b)

        # Mann-Whitney U test (non-parametric)
        u_stat, u_p = stats.mannwhitneyu(results_a, results_b)

        # Effect size (Cohen's d)
        pooled_std = np.sqrt(((len(results_a) - 1) * np.var(results_a) +
                             (len(results_b) - 1) * np.var(results_b)) /
                            (len(results_a) + len(results_b) - 2))
        cohens_d = (np.mean(results_a) - np.mean(results_b)) / pooled_std

        return {
            't_test_p_value': t_p,
            'mann_whitney_p_value': u_p,
            'cohens_d': cohens_d,
            'significant_difference': min(t_p, u_p) < 0.05,
            'better_model': 'A' if np.mean(results_a) > np.mean(results_b) else 'B'
        }

    def _classify_performance(self, mean_score: float) -> str:
        """Classify performance based on score."""
        if mean_score >= 95:
            return "Excellent"
        elif mean_score >= 85:
            return "Good"
        elif mean_score >= 70:
            return "Acceptable"
        else:
            return "Needs Improvement"
