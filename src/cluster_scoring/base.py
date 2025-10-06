"""Base classes and utilities for clustering evaluation metrics."""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Union
import numpy as np
from numpy.typing import ArrayLike


class ClusteringMetric(ABC):
    """Abstract base class for clustering evaluation metrics.

    All clustering metrics should inherit from this class and implement
    the `compute` method.
    """

    def __init__(self, name: Optional[str] = None):
        """Initialize the metric.

        Args:
            name: Optional name for the metric. If not provided, uses class name.
        """
        self.name = name or self.__class__.__name__

    @abstractmethod
    def compute(
        self, labels_true: ArrayLike, labels_pred: ArrayLike, **kwargs
    ) -> Union[float, Dict[str, Any]]:
        """Compute the clustering metric.

        Args:
            labels_true: Ground truth cluster labels.
            labels_pred: Predicted cluster labels.
            **kwargs: Additional metric-specific parameters.

        Returns:
            The computed metric value(s).
        """
        pass

    def __call__(
        self, labels_true: ArrayLike, labels_pred: ArrayLike, **kwargs
    ) -> Union[float, Dict[str, Any]]:
        """Allow the metric to be called as a function.

        Args:
            labels_true: Ground truth cluster labels.
            labels_pred: Predicted cluster labels.
            **kwargs: Additional metric-specific parameters.

        Returns:
            The computed metric value(s).
        """
        return self.compute(labels_true, labels_pred, **kwargs)

    def __repr__(self) -> str:
        """Return string representation of the metric."""
        return f"{self.__class__.__name__}(name='{self.name}')"


def validate_labels(labels_true: ArrayLike, labels_pred: ArrayLike) -> tuple:
    """Validate and convert labels to numpy arrays.

    Args:
        labels_true: Ground truth cluster labels.
        labels_pred: Predicted cluster labels.

    Returns:
        Tuple of (labels_true, labels_pred) as numpy arrays.

    Raises:
        ValueError: If labels have different lengths or are empty.
    """
    labels_true = np.asarray(labels_true)
    labels_pred = np.asarray(labels_pred)

    if labels_true.shape[0] != labels_pred.shape[0]:
        raise ValueError(
            f"labels_true and labels_pred must have the same length. "
            f"Got {labels_true.shape[0]} and {labels_pred.shape[0]}"
        )

    if labels_true.shape[0] == 0:
        raise ValueError("labels cannot be empty")

    return labels_true, labels_pred


def contingency_matrix(labels_true: ArrayLike, labels_pred: ArrayLike) -> np.ndarray:
    """Build a contingency matrix (confusion matrix) for clustering.

    Args:
        labels_true: Ground truth cluster labels.
        labels_pred: Predicted cluster labels.

    Returns:
        Contingency matrix where entry [i, j] is the number of samples
        in true cluster i and predicted cluster j.
    """
    labels_true, labels_pred = validate_labels(labels_true, labels_pred)

    # Get unique classes
    classes_true = np.unique(labels_true)
    classes_pred = np.unique(labels_pred)

    # Create mapping from labels to indices
    class_to_idx_true = {c: i for i, c in enumerate(classes_true)}
    class_to_idx_pred = {c: i for i, c in enumerate(classes_pred)}

    # Build contingency matrix
    n_classes_true = len(classes_true)
    n_classes_pred = len(classes_pred)
    contingency = np.zeros((n_classes_true, n_classes_pred), dtype=np.int64)

    for i in range(len(labels_true)):
        true_idx = class_to_idx_true[labels_true[i]]
        pred_idx = class_to_idx_pred[labels_pred[i]]
        contingency[true_idx, pred_idx] += 1

    return contingency
