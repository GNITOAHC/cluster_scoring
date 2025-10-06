# Cluster Scoring

A comprehensive Python package for evaluating clustering results with various metrics including Adjusted Rand Index (ARI), Normalized Mutual Information (NMI), and Hungarian Accuracy.

## Features

- **Multiple Evaluation Metrics**: Supports ARI, NMI, Hungarian Accuracy, and more
- **Easy-to-Use API**: Simple interface for evaluating single or multiple clustering results
- **Flexible Configuration**: Customize metrics and their parameters
- **Batch Evaluation**: Compare multiple clustering algorithms at once
- **Well-Documented**: Comprehensive documentation and examples

## Installation

```bash
# Using pip (when published)
pip install cluster-scoring

# For development
git clone <repository-url>
cd cluster_scoring
pip install -e .
```

## Quick Start

```python
import numpy as np
from cluster_scoring import ClusteringEvaluator

# Ground truth labels
y_true = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])

# Predicted labels
y_pred = np.array([0, 0, 1, 1, 1, 1, 2, 2, 0])

# Create evaluator with default metrics
evaluator = ClusteringEvaluator()

# Evaluate clustering
results = evaluator.evaluate(y_true, y_pred)
print(results)
# Output: {'ARI': 0.4419, 'NMI': 0.5158, 'Hungarian': 0.6667}

# Print formatted summary
print(evaluator.summary(y_true, y_pred))
```

## Available Metrics

### 1. Adjusted Rand Index (ARI)

The Adjusted Rand Index measures the similarity between two clusterings, adjusted for chance.

- **Range**: -1 to 1
- **Interpretation**:
    - 1.0: Perfect agreement
    - 0.0: Random labeling
    - Negative: Worse than random

```python
from cluster_scoring import AdjustedRandIndex

ari = AdjustedRandIndex()
score = ari.compute(y_true, y_pred)
print(f"ARI: {score:.4f}")
```

**References**:

- Hubert, L., & Arabie, P. (1985). Comparing partitions. Journal of classification, 2(1), 193-218.

### 2. Normalized Mutual Information (NMI)

NMI measures the mutual information between two clusterings, normalized to be between 0 and 1.

- **Range**: 0 to 1
- **Interpretation**:
    - 1.0: Perfect agreement
    - 0.0: No mutual information

```python
from cluster_scoring import NormalizedMutualInformation

# Default: arithmetic mean normalization
nmi = NormalizedMutualInformation()
score = nmi.compute(y_true, y_pred)

# Or use different normalization methods
nmi_geometric = NormalizedMutualInformation(average_method='geometric')
nmi_min = NormalizedMutualInformation(average_method='min')
nmi_max = NormalizedMutualInformation(average_method='max')
```

**Normalization Methods**:

- `arithmetic`: (H(U) + H(V)) / 2 (default)
- `geometric`: sqrt(H(U) \* H(V))
- `min`: min(H(U), H(V))
- `max`: max(H(U), H(V))

**References**:

- Strehl, A., & Ghosh, J. (2002). Cluster ensembles—a knowledge reuse framework for combining multiple partitions.

### 3. Hungarian Accuracy (Clustering Accuracy)

Hungarian Accuracy finds the optimal one-to-one assignment between predicted and true clusters using the Hungarian algorithm.

- **Range**: 0 to 1
- **Interpretation**:
    - 1.0: Perfect clustering (after optimal assignment)
    - 0.0: No correct assignments

```python
from cluster_scoring import HungarianAccuracy

hungarian = HungarianAccuracy()
score = hungarian.compute(y_true, y_pred)

# Get the optimal cluster assignment mapping
result = hungarian.compute_with_assignment(y_true, y_pred)
print(f"Accuracy: {result['accuracy']:.4f}")
print(f"Assignment: {result['assignment']}")
```

**References**:

- Kuhn, H. W. (1955). The Hungarian method for the assignment problem.

## Usage Examples

### Basic Evaluation

```python
from cluster_scoring import ClusteringEvaluator

evaluator = ClusteringEvaluator()
results = evaluator.evaluate(y_true, y_pred)

for metric_name, score in results.items():
    print(f"{metric_name}: {score:.4f}")
```

### Comparing Multiple Algorithms

```python
from cluster_scoring import ClusteringEvaluator

# Ground truth
y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2])

# Different clustering results
predictions = {
    'KMeans': np.array([0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2]),
    'DBSCAN': np.array([1, 1, 1, 1, 2, 2, 2, 2, 0, 0, 0, 0]),
    'Spectral': np.array([0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 0, 0])
}

evaluator = ClusteringEvaluator()
results = evaluator.evaluate_multiple(y_true, predictions)

# Print comparison table
for algo_name, scores in results.items():
    print(f"{algo_name}: ARI={scores['ARI']:.3f}, NMI={scores['NMI']:.3f}, Hungarian={scores['Hungarian']:.3f}")
```

### Custom Evaluator Configuration

```python
from cluster_scoring import (
    ClusteringEvaluator,
    AdjustedRandIndex,
    NormalizedMutualInformation,
    HungarianAccuracy
)

# Create evaluator with custom metrics
evaluator = ClusteringEvaluator(
    metrics=[
        AdjustedRandIndex(name='ARI'),
        NormalizedMutualInformation(name='NMI_arithmetic', average_method='arithmetic'),
        NormalizedMutualInformation(name='NMI_geometric', average_method='geometric'),
        HungarianAccuracy(name='Accuracy')
    ],
    include_default=False
)

# List available metrics
print(f"Available metrics: {evaluator.list_metrics()}")

# Evaluate with specific metrics only
results = evaluator.evaluate(y_true, y_pred, metrics=['ARI', 'Accuracy'])
```

### Individual Metrics

```python
from cluster_scoring import AdjustedRandIndex, NormalizedMutualInformation, HungarianAccuracy

# Use metrics individually
ari = AdjustedRandIndex()
nmi = NormalizedMutualInformation()
hungarian = HungarianAccuracy()

ari_score = ari(y_true, y_pred)  # Can call as function
nmi_score = nmi.compute(y_true, y_pred)  # Or use compute method
hungarian_score = hungarian.compute(y_true, y_pred)

print(f"ARI: {ari_score:.4f}")
print(f"NMI: {nmi_score:.4f}")
print(f"Hungarian: {hungarian_score:.4f}")
```

### Working with Different Label Types

The package handles different label types automatically:

```python
# String labels
y_true = np.array(['cat', 'cat', 'dog', 'dog', 'bird', 'bird'])
y_pred = np.array(['A', 'A', 'B', 'B', 'C', 'C'])

evaluator = ClusteringEvaluator()
results = evaluator.evaluate(y_true, y_pred)
# Works perfectly! Labels are automatically mapped

# Non-sequential numeric labels
y_true = np.array([10, 10, 20, 20, 30, 30])
y_pred = np.array([5, 5, 15, 15, 25, 25])

results = evaluator.evaluate(y_true, y_pred)
# Also works! No need for labels to be 0, 1, 2, ...
```

## API Reference

### ClusteringEvaluator

Main class for evaluating clustering results with multiple metrics.

**Methods**:

- `__init__(metrics=None, include_default=True)`: Initialize evaluator
- `evaluate(labels_true, labels_pred, metrics=None, **kwargs)`: Evaluate clustering
- `evaluate_multiple(labels_true, predictions, **kwargs)`: Evaluate multiple predictions
- `summary(labels_true, labels_pred, **kwargs)`: Generate formatted summary
- `add_metric(metric)`: Add a metric to the evaluator
- `remove_metric(name)`: Remove a metric by name
- `get_metric(name)`: Get a metric by name
- `list_metrics()`: List all metric names

### ClusteringMetric (Base Class)

Abstract base class for all clustering metrics.

**Methods**:

- `compute(labels_true, labels_pred, **kwargs)`: Compute the metric
- `__call__(labels_true, labels_pred, **kwargs)`: Allow calling as function

### Utility Functions

- `validate_labels(labels_true, labels_pred)`: Validate and convert labels to numpy arrays
- `contingency_matrix(labels_true, labels_pred)`: Build contingency matrix for clustering

## Examples

For more detailed examples, see the `examples/` directory:

- `basic_usage.py`: Comprehensive examples covering all features

To run the examples:

```bash
cd examples
python basic_usage.py
```

## Development

### Setup Development Environment

```bash
git clone <repository-url>
cd cluster_scoring
pip install -e ".[dev]"
```

### Running Tests

```bash
pytest tests/
```

## Dependencies

- Python >= 3.13
- NumPy >= 1.20.0
- SciPy >= 1.7.0

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

[Add your license here]

## Citation

If you use this package in your research, please cite:

```bibtex
@software{cluster_scoring,
  title={Cluster Scoring: A Python Package for Clustering Evaluation},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/cluster_scoring}
}
```

## Changelog

### Version 0.1.0 (Initial Release)

- Implemented Adjusted Rand Index (ARI)
- Implemented Normalized Mutual Information (NMI) with multiple normalization methods
- Implemented Hungarian Accuracy (Clustering Accuracy)
- Created ClusteringEvaluator for batch evaluation
- Added comprehensive documentation and examples

## Support

For questions, issues, or feature requests, please open an issue on GitHub.

## Acknowledgments

This package implements algorithms from the following papers:

- Hubert, L., & Arabie, P. (1985). Comparing partitions. Journal of classification, 2(1), 193-218.
- Strehl, A., & Ghosh, J. (2002). Cluster ensembles—a knowledge reuse framework for combining multiple partitions.
- Kuhn, H. W. (1955). The Hungarian method for the assignment problem. Naval research logistics quarterly, 2(1‐2), 83-97.
