"""Normalized Mutual Information (NMI) metric for clustering evaluation."""

import numpy as np
from numpy.typing import ArrayLike
from typing import Literal

from ..base import ClusteringMetric, validate_labels, contingency_matrix


class NormalizedMutualInformation(ClusteringMetric):
    """Normalized Mutual Information (NMI) metric.

    The Normalized Mutual Information measures the mutual information between
    two clusterings, normalized to be between 0 and 1. It quantifies the amount
    of information shared between the two clusterings.

    Score interpretation:
    - 1.0 indicates perfect agreement
    - 0.0 indicates no mutual information

    The NMI is computed as:
        NMI = 2 * MI(U, V) / (H(U) + H(V))  [arithmetic mean normalization]

    where MI is mutual information and H is entropy.

    References:
        Strehl, A., & Ghosh, J. (2002). Cluster ensembles—a knowledge reuse
        framework for combining multiple partitions. Journal of machine learning
        research, 3(Dec), 583-617.
    """

    def __init__(
        self,
        name: str = "NMI",
        average_method: Literal["arithmetic", "geometric", "min", "max"] = "arithmetic",
    ):
        """Initialize the NMI metric.

        Args:
            name: Name for the metric (default: "NMI").
            average_method: Method to compute the normalization factor.
                Options:
                - "arithmetic": (H(U) + H(V)) / 2
                - "geometric": sqrt(H(U) * H(V))
                - "min": min(H(U), H(V))
                - "max": max(H(U), H(V))
        """
        super().__init__(name=name)
        self.average_method = average_method

    def compute(
        self, labels_true: ArrayLike, labels_pred: ArrayLike, **kwargs
    ) -> float:
        """Compute the Normalized Mutual Information.

        Args:
            labels_true: Ground truth cluster labels.
            labels_pred: Predicted cluster labels.
            **kwargs: Additional parameters (unused).

        Returns:
            The NMI score as a float between 0 and 1.

        Raises:
            ValueError: If labels have different lengths or are empty.
        """
        labels_true, labels_pred = validate_labels(labels_true, labels_pred)

        # Handle special case
        n_samples = len(labels_true)
        if n_samples == 1:
            return 1.0

        # Get contingency matrix
        contingency = contingency_matrix(labels_true, labels_pred)

        # Convert to float for calculations
        contingency = contingency.astype(np.float64)

        # Compute marginals
        a = contingency.sum(axis=1)  # sum over columns (true cluster sizes)
        b = contingency.sum(axis=0)  # sum over rows (pred cluster sizes)

        # Compute entropies
        # H(U) - entropy of true labels
        # H(V) - entropy of predicted labels
        # Use log base 2 for bits

        # Remove zero entries to avoid log(0)
        a_nonzero = a[a > 0]
        b_nonzero = b[b > 0]

        # Compute probabilities
        p_a = a_nonzero / n_samples
        p_b = b_nonzero / n_samples

        # Entropies
        h_true = -np.sum(p_a * np.log(p_a))
        h_pred = -np.sum(p_b * np.log(p_b))

        # Compute mutual information
        # MI(U, V) = sum_ij (n_ij / n) * log((n * n_ij) / (a_i * b_j))
        mi = 0.0
        for i in range(len(a)):
            for j in range(len(b)):
                if contingency[i, j] > 0:
                    mi += (contingency[i, j] / n_samples) * np.log(
                        (n_samples * contingency[i, j]) / (a[i] * b[j])
                    )

        # Handle edge cases
        if h_true == 0 and h_pred == 0:
            return 1.0
        if h_true == 0 or h_pred == 0:
            return 0.0

        # Compute normalization factor based on method
        if self.average_method == "arithmetic":
            normalizer = (h_true + h_pred) / 2.0
        elif self.average_method == "geometric":
            normalizer = np.sqrt(h_true * h_pred)
        elif self.average_method == "min":
            normalizer = min(h_true, h_pred)
        elif self.average_method == "max":
            normalizer = max(h_true, h_pred)
        else:
            raise ValueError(f"Unknown average_method: {self.average_method}")

        # Avoid division by zero
        if normalizer == 0:
            return 0.0

        nmi = mi / normalizer

        # Clip to [0, 1] to handle numerical errors
        return float(np.clip(nmi, 0.0, 1.0))
