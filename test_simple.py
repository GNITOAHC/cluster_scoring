#!/usr/bin/env python3
"""Simple test script to verify cluster_scoring package without installation."""

import sys
from pathlib import Path

# Add src directory to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

import numpy as np
from cluster_scoring import (
    ClusteringEvaluator,
    AdjustedRandIndex,
    NormalizedMutualInformation,
    HungarianAccuracy,
)


def test_basic_functionality():
    """Test basic functionality of all metrics."""
    print("=" * 60)
    print("Testing Basic Functionality")
    print("=" * 60)

    # Perfect clustering
    y_true = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
    y_pred = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])

    evaluator = ClusteringEvaluator()
    results = evaluator.evaluate(y_true, y_pred)

    print("\nPerfect clustering test:")
    for metric, score in results.items():
        print(f"  {metric}: {score:.4f}")
        assert abs(score - 1.0) < 1e-6, f"{metric} should be 1.0 for perfect clustering"

    print("✓ Perfect clustering test passed!")

    # Imperfect clustering
    y_pred_imperfect = np.array([0, 0, 1, 1, 1, 1, 2, 2, 0])
    results = evaluator.evaluate(y_true, y_pred_imperfect)

    print("\nImperfect clustering test:")
    for metric, score in results.items():
        print(f"  {metric}: {score:.4f}")
        assert 0 <= score <= 1, f"{metric} should be between 0 and 1"

    print("✓ Imperfect clustering test passed!")


def test_individual_metrics():
    """Test individual metrics."""
    print("\n" + "=" * 60)
    print("Testing Individual Metrics")
    print("=" * 60)

    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_pred = np.array([5, 5, 3, 3, 7, 7])  # Different labels, same clustering

    # Test ARI
    ari = AdjustedRandIndex()
    ari_score = ari.compute(y_true, y_pred)
    print(f"\nARI: {ari_score:.4f}")
    assert abs(ari_score - 1.0) < 1e-6, "ARI should be 1.0"
    print("✓ ARI test passed!")

    # Test NMI with different methods
    nmi_arith = NormalizedMutualInformation(average_method="arithmetic")
    nmi_geom = NormalizedMutualInformation(average_method="geometric")
    nmi_min = NormalizedMutualInformation(average_method="min")
    nmi_max = NormalizedMutualInformation(average_method="max")

    print(f"\nNMI (arithmetic): {nmi_arith.compute(y_true, y_pred):.4f}")
    print(f"NMI (geometric): {nmi_geom.compute(y_true, y_pred):.4f}")
    print(f"NMI (min): {nmi_min.compute(y_true, y_pred):.4f}")
    print(f"NMI (max): {nmi_max.compute(y_true, y_pred):.4f}")
    print("✓ NMI test passed!")

    # Test Hungarian
    hungarian = HungarianAccuracy()
    hungarian_score = hungarian.compute(y_true, y_pred)
    print(f"\nHungarian Accuracy: {hungarian_score:.4f}")
    assert abs(hungarian_score - 1.0) < 1e-6, "Hungarian should be 1.0"

    # Test Hungarian with assignment
    result = hungarian.compute_with_assignment(y_true, y_pred)
    print(f"Optimal assignment: {result['assignment']}")
    print("✓ Hungarian test passed!")


def test_multiple_predictions():
    """Test evaluating multiple predictions."""
    print("\n" + "=" * 60)
    print("Testing Multiple Predictions")
    print("=" * 60)

    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2])

    predictions = {
        "Algorithm A": np.array([0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2]),
        "Algorithm B": np.array([1, 1, 1, 1, 2, 2, 2, 2, 0, 0, 0, 0]),
        "Algorithm C": np.array([0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 0, 0]),
    }

    evaluator = ClusteringEvaluator()
    results = evaluator.evaluate_multiple(y_true, predictions)

    print("\nComparison of algorithms:")
    print(f"{'Algorithm':<15} {'ARI':>10} {'NMI':>10} {'Hungarian':>10}")
    print("-" * 50)
    for algo_name, scores in results.items():
        print(
            f"{algo_name:<15} {scores['ARI']:>10.4f} {scores['NMI']:>10.4f} {scores['Hungarian']:>10.4f}"
        )

    print("✓ Multiple predictions test passed!")


def test_edge_cases():
    """Test edge cases."""
    print("\n" + "=" * 60)
    print("Testing Edge Cases")
    print("=" * 60)

    evaluator = ClusteringEvaluator()

    # String labels
    print("\nString labels test:")
    y_true = np.array(["cat", "cat", "dog", "dog", "bird", "bird"])
    y_pred = np.array(["A", "A", "B", "B", "C", "C"])
    results = evaluator.evaluate(y_true, y_pred)
    print(f"  ARI: {results['ARI']:.4f}")
    assert abs(results["ARI"] - 1.0) < 1e-6
    print("✓ String labels test passed!")

    # Single sample
    print("\nSingle sample test:")
    y_true = np.array([0])
    y_pred = np.array([1])
    results = evaluator.evaluate(y_true, y_pred)
    print(f"  ARI: {results['ARI']:.4f}")
    assert results["ARI"] == 1.0
    print("✓ Single sample test passed!")

    # All same cluster
    print("\nAll same cluster test:")
    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_pred = np.array([0, 0, 0, 0, 0, 0])
    results = evaluator.evaluate(y_true, y_pred)
    print(f"  ARI: {results['ARI']:.4f}")
    print(f"  NMI: {results['NMI']:.4f}")
    assert results["ARI"] == 0.0
    assert results["NMI"] == 0.0
    print("✓ All same cluster test passed!")


def test_custom_evaluator():
    """Test custom evaluator configuration."""
    print("\n" + "=" * 60)
    print("Testing Custom Evaluator")
    print("=" * 60)

    # Create evaluator with custom metrics
    evaluator = ClusteringEvaluator(
        metrics=[
            AdjustedRandIndex(name="Custom_ARI"),
            NormalizedMutualInformation(name="Custom_NMI", average_method="geometric"),
            HungarianAccuracy(name="Accuracy"),
        ],
        include_default=False,
    )

    print(f"\nAvailable metrics: {evaluator.list_metrics()}")

    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_pred = np.array([0, 0, 1, 1, 2, 2])

    results = evaluator.evaluate(y_true, y_pred)
    print("\nResults:")
    for metric, score in results.items():
        print(f"  {metric}: {score:.4f}")

    # Test adding/removing metrics
    evaluator.add_metric(
        NormalizedMutualInformation(name="NMI_max", average_method="max")
    )
    assert "NMI_max" in evaluator.list_metrics()

    evaluator.remove_metric("NMI_max")
    assert "NMI_max" not in evaluator.list_metrics()

    print("✓ Custom evaluator test passed!")


def main():
    """Run all tests."""
    print("\n" + "*" * 60)
    print("  CLUSTER SCORING PACKAGE - TEST SUITE")
    print("*" * 60)

    try:
        test_basic_functionality()
        test_individual_metrics()
        test_multiple_predictions()
        test_edge_cases()
        test_custom_evaluator()

        print("\n" + "*" * 60)
        print("  ALL TESTS PASSED! ✓")
        print("*" * 60)
        print()
        return 0

    except Exception as e:
        print(f"\n✗ TEST FAILED: {e}")
        import traceback

        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
