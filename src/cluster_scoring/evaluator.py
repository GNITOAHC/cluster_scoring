"""Evaluator class for running multiple clustering metrics."""

from typing import Dict, List, Optional, Union
import numpy as np
from numpy.typing import ArrayLike

from .base import ClusteringMetric
from .indices import AdjustedRandIndex, NormalizedMutualInformation, HungarianAccuracy


class ClusteringEvaluator:
    """Evaluator for computing multiple clustering metrics.

    This class provides a convenient interface for evaluating clustering
    results using multiple metrics at once.

    Example:
        >>> evaluator = ClusteringEvaluator()
        >>> results = evaluator.evaluate(y_true, y_pred)
        >>> print(results)
        {'ARI': 0.85, 'NMI': 0.82, 'Hungarian': 0.90}

        >>> # Use custom metrics
        >>> from cluster_scoring.indices import AdjustedRandIndex, NormalizedMutualInformation
        >>> evaluator = ClusteringEvaluator(metrics=[
        ...     AdjustedRandIndex(),
        ...     NormalizedMutualInformation(average_method='geometric')
        ... ])
    """

    def __init__(
        self,
        metrics: Optional[List[ClusteringMetric]] = None,
        include_default: bool = True,
    ):
        """Initialize the evaluator.

        Args:
            metrics: List of ClusteringMetric instances to use.
                If None and include_default=True, uses default metrics.
            include_default: If True and metrics is None, includes default
                metrics (ARI, NMI, Hungarian).
        """
        if metrics is None and include_default:
            self.metrics = [
                AdjustedRandIndex(),
                NormalizedMutualInformation(),
                HungarianAccuracy(),
            ]
        elif metrics is None:
            self.metrics = []
        else:
            self.metrics = metrics

    def add_metric(self, metric: ClusteringMetric) -> None:
        """Add a metric to the evaluator.

        Args:
            metric: A ClusteringMetric instance to add.
        """
        self.metrics.append(metric)

    def remove_metric(self, name: str) -> None:
        """Remove a metric by name.

        Args:
            name: Name of the metric to remove.
        """
        self.metrics = [m for m in self.metrics if m.name != name]

    def evaluate(
        self,
        labels_true: ArrayLike,
        labels_pred: ArrayLike,
        metrics: Optional[List[str]] = None,
        **kwargs,
    ) -> Dict[str, float]:
        """Evaluate clustering using all or specified metrics.

        Args:
            labels_true: Ground truth cluster labels.
            labels_pred: Predicted cluster labels.
            metrics: Optional list of metric names to compute. If None,
                computes all metrics in the evaluator.
            **kwargs: Additional keyword arguments to pass to metrics.

        Returns:
            Dictionary mapping metric names to their computed values.

        Raises:
            ValueError: If a specified metric name is not found.
        """
        results = {}

        # Determine which metrics to run
        if metrics is None:
            metrics_to_run = self.metrics
        else:
            # Find metrics by name
            metrics_to_run = []
            for name in metrics:
                metric = self.get_metric(name)
                if metric is None:
                    raise ValueError(f"Metric '{name}' not found in evaluator")
                metrics_to_run.append(metric)

        # Compute each metric
        for metric in metrics_to_run:
            score = metric.compute(labels_true, labels_pred, **kwargs)
            # Handle case where metric returns a dict
            if isinstance(score, dict):
                # Flatten dict results with metric name prefix
                for key, value in score.items():
                    results[f"{metric.name}_{key}"] = value
            else:
                results[metric.name] = score

        return results

    def evaluate_multiple(
        self,
        labels_true: ArrayLike,
        predictions: Dict[str, ArrayLike],
        **kwargs,
    ) -> Dict[str, Dict[str, float]]:
        """Evaluate multiple prediction sets against the same ground truth.

        Args:
            labels_true: Ground truth cluster labels.
            predictions: Dictionary mapping prediction names to predicted labels.
            **kwargs: Additional keyword arguments to pass to metrics.

        Returns:
            Dictionary mapping prediction names to their evaluation results.

        Example:
            >>> results = evaluator.evaluate_multiple(
            ...     y_true,
            ...     {'kmeans': y_pred_kmeans, 'dbscan': y_pred_dbscan}
            ... )
            >>> print(results)
            {
                'kmeans': {'ARI': 0.85, 'NMI': 0.82, 'Hungarian': 0.90},
                'dbscan': {'ARI': 0.75, 'NMI': 0.73, 'Hungarian': 0.80}
            }
        """
        results = {}
        for name, labels_pred in predictions.items():
            results[name] = self.evaluate(labels_true, labels_pred, **kwargs)
        return results

    def get_metric(self, name: str) -> Optional[ClusteringMetric]:
        """Get a metric by name.

        Args:
            name: Name of the metric to retrieve.

        Returns:
            The metric instance, or None if not found.
        """
        for metric in self.metrics:
            if metric.name == name:
                return metric
        return None

    def list_metrics(self) -> List[str]:
        """List the names of all metrics in the evaluator.

        Returns:
            List of metric names.
        """
        return [metric.name for metric in self.metrics]

    def summary(
        self,
        labels_true: ArrayLike,
        labels_pred: ArrayLike,
        **kwargs,
    ) -> str:
        """Generate a formatted summary of all metrics.

        Args:
            labels_true: Ground truth cluster labels.
            labels_pred: Predicted cluster labels.
            **kwargs: Additional keyword arguments to pass to metrics.

        Returns:
            Formatted string with all metric results.
        """
        results = self.evaluate(labels_true, labels_pred, **kwargs)

        # Build summary string
        lines = ["Clustering Evaluation Summary", "=" * 40]
        for name, score in results.items():
            if isinstance(score, float):
                lines.append(f"{name:20s}: {score:.4f}")
            else:
                lines.append(f"{name:20s}: {score}")

        return "\n".join(lines)

    def __repr__(self) -> str:
        """Return string representation of the evaluator."""
        metric_names = ", ".join(self.list_metrics())
        return f"ClusteringEvaluator(metrics=[{metric_names}])"

    def __len__(self) -> int:
        """Return the number of metrics in the evaluator."""
        return len(self.metrics)
