"""Hungarian Accuracy metric for clustering evaluation."""

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import linear_sum_assignment

from ..base import ClusteringMetric, validate_labels, contingency_matrix


class HungarianAccuracy(ClusteringMetric):
    """Hungarian Accuracy (Clustering Accuracy) metric.

    The Hungarian Accuracy finds the optimal one-to-one assignment between
    predicted clusters and ground truth clusters using the Hungarian algorithm
    (also known as the Munkres algorithm), then computes the accuracy based
    on this optimal assignment.

    This metric is useful when cluster labels are arbitrary and we want to
    find the best possible mapping between predicted and true clusters.

    Score interpretation:
    - 1.0 indicates perfect clustering (after optimal assignment)
    - 0.0 indicates no correct assignments

    Algorithm:
    1. Build a cost matrix from the contingency table
    2. Use Hungarian algorithm to find optimal assignment
    3. Compute accuracy as the fraction of correctly assigned samples

    References:
        Kuhn, H. W. (1955). The Hungarian method for the assignment problem.
        Naval research logistics quarterly, 2(1‐2), 83-97.
    """

    def __init__(self, name: str = "Hungarian"):
        """Initialize the Hungarian Accuracy metric.

        Args:
            name: Name for the metric (default: "Hungarian").
        """
        super().__init__(name=name)

    def compute(
        self, labels_true: ArrayLike, labels_pred: ArrayLike, **kwargs
    ) -> float:
        """Compute the Hungarian Accuracy.

        Args:
            labels_true: Ground truth cluster labels.
            labels_pred: Predicted cluster labels.
            **kwargs: Additional parameters (unused).

        Returns:
            The Hungarian accuracy as a float between 0 and 1.

        Raises:
            ValueError: If labels have different lengths or are empty.
        """
        labels_true, labels_pred = validate_labels(labels_true, labels_pred)

        # Handle special case
        n_samples = len(labels_true)
        if n_samples == 1:
            return 1.0

        # Get contingency matrix
        # contingency[i, j] = number of samples in true cluster i and pred cluster j
        contingency = contingency_matrix(labels_true, labels_pred)

        # The Hungarian algorithm minimizes cost, but we want to maximize overlap
        # So we use the negative of the contingency matrix, or equivalently,
        # we can use (max - contingency) as the cost matrix
        # We'll use linear_sum_assignment which minimizes, so we negate
        cost_matrix = -contingency

        # Find optimal assignment using Hungarian algorithm
        # row_ind[i] is matched with col_ind[i]
        row_ind, col_ind = linear_sum_assignment(cost_matrix)

        # Compute accuracy: sum of matched samples / total samples
        # The matched samples are those in contingency[row_ind[i], col_ind[i]]
        total_matched = sum(contingency[row, col] for row, col in zip(row_ind, col_ind))

        accuracy = total_matched / n_samples

        return float(accuracy)

    def compute_with_assignment(
        self, labels_true: ArrayLike, labels_pred: ArrayLike
    ) -> dict:
        """Compute Hungarian Accuracy and return the optimal assignment.

        Args:
            labels_true: Ground truth cluster labels.
            labels_pred: Predicted cluster labels.

        Returns:
            Dictionary containing:
            - 'accuracy': The Hungarian accuracy score
            - 'assignment': Dictionary mapping predicted cluster labels to
                           true cluster labels
            - 'contingency': The contingency matrix used

        Raises:
            ValueError: If labels have different lengths or are empty.
        """
        labels_true, labels_pred = validate_labels(labels_true, labels_pred)

        # Get unique labels
        unique_true = np.unique(labels_true)
        unique_pred = np.unique(labels_pred)

        # Get contingency matrix
        contingency = contingency_matrix(labels_true, labels_pred)

        # Find optimal assignment
        cost_matrix = -contingency
        row_ind, col_ind = linear_sum_assignment(cost_matrix)

        # Build assignment mapping: pred_label -> true_label
        assignment = {}
        for row, col in zip(row_ind, col_ind):
            true_label = unique_true[row]
            pred_label = unique_pred[col]
            assignment[pred_label] = true_label

        # Compute accuracy
        total_matched = sum(contingency[row, col] for row, col in zip(row_ind, col_ind))
        accuracy = total_matched / len(labels_true)

        return {
            "accuracy": float(accuracy),
            "assignment": assignment,
            "contingency": contingency,
        }
