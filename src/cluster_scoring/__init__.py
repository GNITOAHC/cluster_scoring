"""Cluster Scoring: A package for evaluating clustering results.

This package provides various metrics for evaluating clustering quality,
including Adjusted Rand Index (ARI), Normalized Mutual Information (NMI),
and Hungarian Accuracy.

Example:
    Quick evaluation with default metrics:

    >>> from cluster_scoring import ClusteringEvaluator
    >>> evaluator = ClusteringEvaluator()
    >>> results = evaluator.evaluate(y_true, y_pred)
    >>> print(results)
    {'ARI': 0.85, 'NMI': 0.82, 'Hungarian': 0.90}

    Using individual metrics:

    >>> from cluster_scoring import AdjustedRandIndex, NormalizedMutualInformation
    >>> ari = AdjustedRandIndex()
    >>> nmi = NormalizedMutualInformation()
    >>> ari_score = ari.compute(y_true, y_pred)
    >>> nmi_score = nmi.compute(y_true, y_pred)
"""

__version__ = "0.1.0"

from .base import ClusteringMetric, validate_labels, contingency_matrix
from .evaluator import ClusteringEvaluator
from .indices import (
    AdjustedRandIndex,
    NormalizedMutualInformation,
    HungarianAccuracy,
)

__all__ = [
    # Version
    "__version__",
    # Main evaluator
    "ClusteringEvaluator",
    # Metrics
    "AdjustedRandIndex",
    "NormalizedMutualInformation",
    "HungarianAccuracy",
    # Base classes and utilities
    "ClusteringMetric",
    "validate_labels",
    "contingency_matrix",
]
