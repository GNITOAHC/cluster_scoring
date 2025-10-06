"""Basic usage examples for the cluster_scoring package.

This script demonstrates various ways to use the cluster scoring metrics
to evaluate clustering results.
"""

import sys
from pathlib import Path

# Add src directory to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
from cluster_scoring import (
    ClusteringEvaluator,
    AdjustedRandIndex,
    NormalizedMutualInformation,
    HungarianAccuracy,
)


def example_1_basic_evaluation():
    """Example 1: Basic evaluation with default metrics."""
    print("=" * 60)
    print("Example 1: Basic Evaluation")
    print("=" * 60)

    # Ground truth labels
    y_true = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])

    # Predicted labels (with some errors)
    y_pred = np.array([0, 0, 1, 1, 1, 1, 2, 2, 0])

    # Create evaluator with default metrics
    evaluator = ClusteringEvaluator()

    # Evaluate
    results = evaluator.evaluate(y_true, y_pred)

    print("\nResults:")
    for metric_name, score in results.items():
        print(f"  {metric_name}: {score:.4f}")

    # Print formatted summary
    print("\n" + evaluator.summary(y_true, y_pred))
    print()


def example_2_individual_metrics():
    """Example 2: Using individual metrics."""
    print("=" * 60)
    print("Example 2: Individual Metrics")
    print("=" * 60)

    # Perfect clustering
    y_true = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
    y_pred = np.array([5, 5, 5, 3, 3, 3, 7, 7, 7])  # Different labels, same clustering

    # Compute ARI
    ari = AdjustedRandIndex()
    ari_score = ari.compute(y_true, y_pred)
    print(f"\nARI: {ari_score:.4f}")

    # Compute NMI with different normalization methods
    nmi_arithmetic = NormalizedMutualInformation(average_method="arithmetic")
    nmi_geometric = NormalizedMutualInformation(average_method="geometric")

    print(f"NMI (arithmetic): {nmi_arithmetic.compute(y_true, y_pred):.4f}")
    print(f"NMI (geometric): {nmi_geometric.compute(y_true, y_pred):.4f}")

    # Compute Hungarian accuracy
    hungarian = HungarianAccuracy()
    hungarian_score = hungarian.compute(y_true, y_pred)
    print(f"Hungarian: {hungarian_score:.4f}")

    # Get Hungarian assignment mapping
    result = hungarian.compute_with_assignment(y_true, y_pred)
    print(f"\nOptimal cluster assignment:")
    for pred_label, true_label in result["assignment"].items():
        print(f"  Predicted cluster {pred_label} -> True cluster {true_label}")
    print()


def example_3_multiple_predictions():
    """Example 3: Evaluating multiple clustering algorithms."""
    print("=" * 60)
    print("Example 3: Multiple Predictions")
    print("=" * 60)

    # Ground truth
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2])

    # Different clustering results
    predictions = {
        "Algorithm A": np.array([0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2]),
        "Algorithm B": np.array([1, 1, 1, 1, 2, 2, 2, 2, 0, 0, 0, 0]),
        "Algorithm C": np.array([0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 0, 0]),
    }

    evaluator = ClusteringEvaluator()
    results = evaluator.evaluate_multiple(y_true, predictions)

    print("\nComparison of clustering algorithms:")
    print("-" * 60)
    print(f"{'Algorithm':<15} {'ARI':>10} {'NMI':>10} {'Hungarian':>10}")
    print("-" * 60)

    for algo_name, scores in results.items():
        print(
            f"{algo_name:<15} {scores['ARI']:>10.4f} {scores['NMI']:>10.4f} {scores['Hungarian']:>10.4f}"
        )

    print()


def example_4_custom_evaluator():
    """Example 4: Creating a custom evaluator with specific metrics."""
    print("=" * 60)
    print("Example 4: Custom Evaluator")
    print("=" * 60)

    # Create evaluator with custom metrics
    evaluator = ClusteringEvaluator(
        metrics=[
            AdjustedRandIndex(name="ARI"),
            NormalizedMutualInformation(
                name="NMI_arithmetic", average_method="arithmetic"
            ),
            NormalizedMutualInformation(
                name="NMI_geometric", average_method="geometric"
            ),
            NormalizedMutualInformation(name="NMI_max", average_method="max"),
            HungarianAccuracy(name="Clustering_Accuracy"),
        ],
        include_default=False,
    )

    print(f"\nAvailable metrics: {evaluator.list_metrics()}")

    # Sample data
    y_true = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    y_pred = np.array([1, 1, 0, 0, 2, 2, 3, 3])

    # Evaluate with all metrics
    results = evaluator.evaluate(y_true, y_pred)

    print("\nResults:")
    for metric_name, score in results.items():
        print(f"  {metric_name}: {score:.4f}")

    # Evaluate with only specific metrics
    print("\nEvaluating only ARI and Clustering_Accuracy:")
    results_subset = evaluator.evaluate(
        y_true, y_pred, metrics=["ARI", "Clustering_Accuracy"]
    )
    for metric_name, score in results_subset.items():
        print(f"  {metric_name}: {score:.4f}")

    print()


def example_5_edge_cases():
    """Example 5: Edge cases and special scenarios."""
    print("=" * 60)
    print("Example 5: Edge Cases")
    print("=" * 60)

    evaluator = ClusteringEvaluator()

    # Case 1: Perfect clustering with different label names
    print("\nCase 1: Perfect clustering (labels remapped)")
    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_pred = np.array([5, 5, 3, 3, 8, 8])
    results = evaluator.evaluate(y_true, y_pred)
    print(f"  ARI: {results['ARI']:.4f} (should be 1.0)")
    print(f"  Hungarian: {results['Hungarian']:.4f} (should be 1.0)")

    # Case 2: Completely random clustering
    print("\nCase 2: Random clustering")
    np.random.seed(42)
    y_true = np.array([0] * 10 + [1] * 10 + [2] * 10)
    y_pred = np.random.randint(0, 3, size=30)
    results = evaluator.evaluate(y_true, y_pred)
    print(f"  ARI: {results['ARI']:.4f} (should be close to 0)")

    # Case 3: All samples in one cluster
    print("\nCase 3: Single cluster prediction")
    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_pred = np.array([0, 0, 0, 0, 0, 0])
    results = evaluator.evaluate(y_true, y_pred)
    print(f"  ARI: {results['ARI']:.4f}")
    print(f"  NMI: {results['NMI']:.4f}")
    print(f"  Hungarian: {results['Hungarian']:.4f}")

    # Case 4: Each sample in its own cluster
    print("\nCase 4: Each sample in own cluster")
    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_pred = np.array([0, 1, 2, 3, 4, 5])
    results = evaluator.evaluate(y_true, y_pred)
    print(f"  ARI: {results['ARI']:.4f}")
    print(f"  Hungarian: {results['Hungarian']:.4f}")

    print()


def example_6_real_world_scenario():
    """Example 6: Simulated real-world clustering scenario."""
    print("=" * 60)
    print("Example 6: Real-World Scenario Simulation")
    print("=" * 60)

    # Simulate document clustering with 4 topics
    np.random.seed(123)
    n_samples = 100

    # True labels: 4 balanced clusters
    y_true = np.repeat([0, 1, 2, 3], n_samples // 4)

    # Simulate different algorithm performances
    def simulate_clustering(accuracy=0.9):
        """Simulate a clustering with given accuracy."""
        y_pred = y_true.copy()
        # Randomly reassign some labels to simulate errors
        n_errors = int(n_samples * (1 - accuracy))
        error_indices = np.random.choice(n_samples, n_errors, replace=False)
        y_pred[error_indices] = np.random.randint(0, 4, n_errors)
        return y_pred

    # Generate predictions for different algorithms
    algorithms = {
        "K-Means": simulate_clustering(0.85),
        "Spectral": simulate_clustering(0.80),
        "Hierarchical": simulate_clustering(0.75),
        "DBSCAN": simulate_clustering(0.70),
    }

    # Evaluate all algorithms
    evaluator = ClusteringEvaluator()
    results = evaluator.evaluate_multiple(y_true, algorithms)

    # Display results in a table
    print("\nClustering Algorithm Comparison (100 documents, 4 topics)")
    print("-" * 70)
    print(f"{'Algorithm':<15} {'ARI':>12} {'NMI':>12} {'Hungarian':>12}")
    print("-" * 70)

    # Sort by Hungarian accuracy
    sorted_algos = sorted(
        results.items(), key=lambda x: x[1]["Hungarian"], reverse=True
    )

    for algo_name, scores in sorted_algos:
        print(
            f"{algo_name:<15} "
            f"{scores['ARI']:>12.4f} "
            f"{scores['NMI']:>12.4f} "
            f"{scores['Hungarian']:>12.4f}"
        )

    print("-" * 70)
    print(f"Best algorithm: {sorted_algos[0][0]}")
    print()


def main():
    """Run all examples."""
    print("\n")
    print("*" * 60)
    print("  CLUSTER SCORING PACKAGE - USAGE EXAMPLES")
    print("*" * 60)
    print()

    example_1_basic_evaluation()
    example_2_individual_metrics()
    example_3_multiple_predictions()
    example_4_custom_evaluator()
    example_5_edge_cases()
    example_6_real_world_scenario()

    print("*" * 60)
    print("  ALL EXAMPLES COMPLETED")
    print("*" * 60)
    print()


if __name__ == "__main__":
    main()
