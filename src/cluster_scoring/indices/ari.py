"""Adjusted Rand Index (ARI) metric for clustering evaluation."""

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import comb

from ..base import ClusteringMetric, validate_labels, contingency_matrix


class AdjustedRandIndex(ClusteringMetric):
    """Adjusted Rand Index (ARI) metric.

    The Adjusted Rand Index is a measure of similarity between two clusterings,
    adjusted for chance. It ranges from -1 to 1, where:
    - 1.0 indicates perfect agreement
    - 0.0 indicates random labeling
    - Negative values indicate worse than random labeling

    The ARI is computed as:
        ARI = (RI - Expected_RI) / (max(RI) - Expected_RI)

    where RI is the Rand Index.

    References:
        Hubert, L., & Arabie, P. (1985). Comparing partitions.
        Journal of classification, 2(1), 193-218.
    """

    def __init__(self, name: str = "ARI"):
        """Initialize the ARI metric.

        Args:
            name: Name for the metric (default: "ARI").
        """
        super().__init__(name=name)

    def compute(
        self, labels_true: ArrayLike, labels_pred: ArrayLike, **kwargs
    ) -> float:
        """Compute the Adjusted Rand Index.

        Args:
            labels_true: Ground truth cluster labels.
            labels_pred: Predicted cluster labels.
            **kwargs: Additional parameters (unused).

        Returns:
            The ARI score as a float between -1 and 1.

        Raises:
            ValueError: If labels have different lengths or are empty.
        """
        labels_true, labels_pred = validate_labels(labels_true, labels_pred)

        # Handle special case of single cluster
        n_samples = len(labels_true)
        if n_samples == 1:
            return 1.0

        # Get contingency matrix
        contingency = contingency_matrix(labels_true, labels_pred)

        # Sum of combinations of each cell
        sum_comb_c = sum(
            comb(n_ij, 2, exact=True) for n_ij in contingency.flatten() if n_ij >= 2
        )

        # Sum of combinations for true clusters (rows)
        sum_comb_true = sum(
            comb(a_i, 2, exact=True) for a_i in contingency.sum(axis=1) if a_i >= 2
        )

        # Sum of combinations for predicted clusters (columns)
        sum_comb_pred = sum(
            comb(b_j, 2, exact=True) for b_j in contingency.sum(axis=0) if b_j >= 2
        )

        # Total number of pairs
        n_pairs = comb(n_samples, 2, exact=True)

        # Expected index (for random labeling)
        expected_index = sum_comb_true * sum_comb_pred / n_pairs

        # Maximum index
        max_index = (sum_comb_true + sum_comb_pred) / 2

        # Compute ARI
        if max_index == expected_index:
            return 1.0 if sum_comb_c == max_index else 0.0

        ari = (sum_comb_c - expected_index) / (max_index - expected_index)

        return float(ari)
