"""Comprehensive test suite for cluster_scoring package."""

import numpy as np
import pytest
from cluster_scoring import (
    ClusteringEvaluator,
    AdjustedRandIndex,
    NormalizedMutualInformation,
    HungarianAccuracy,
    validate_labels,
    contingency_matrix,
)


class TestValidateLabels:
    """Tests for validate_labels utility function."""

    def test_valid_labels(self):
        """Test validation with valid labels."""
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([0, 1, 0, 1])
        validated_true, validated_pred = validate_labels(y_true, y_pred)
        assert len(validated_true) == len(validated_pred)
        assert isinstance(validated_true, np.ndarray)
        assert isinstance(validated_pred, np.ndarray)

    def test_different_lengths(self):
        """Test that different lengths raise ValueError."""
        y_true = np.array([0, 0, 1])
        y_pred = np.array([0, 1])
        with pytest.raises(ValueError, match="must have the same length"):
            validate_labels(y_true, y_pred)

    def test_empty_labels(self):
        """Test that empty labels raise ValueError."""
        y_true = np.array([])
        y_pred = np.array([])
        with pytest.raises(ValueError, match="cannot be empty"):
            validate_labels(y_true, y_pred)

    def test_list_input(self):
        """Test that lists are converted to arrays."""
        y_true = [0, 0, 1, 1]
        y_pred = [0, 1, 0, 1]
        validated_true, validated_pred = validate_labels(y_true, y_pred)
        assert isinstance(validated_true, np.ndarray)
        assert isinstance(validated_pred, np.ndarray)


class TestContingencyMatrix:
    """Tests for contingency_matrix utility function."""

    def test_basic_contingency(self):
        """Test basic contingency matrix computation."""
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([0, 0, 1, 1])
        cont = contingency_matrix(y_true, y_pred)
        assert cont.shape == (2, 2)
        assert cont[0, 0] == 2  # True cluster 0, pred cluster 0
        assert cont[1, 1] == 2  # True cluster 1, pred cluster 1
        assert cont[0, 1] == 0
        assert cont[1, 0] == 0

    def test_misaligned_clusters(self):
        """Test contingency matrix with misaligned clusters."""
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([1, 1, 0, 0])
        cont = contingency_matrix(y_true, y_pred)
        assert cont.shape == (2, 2)
        assert cont[0, 1] == 2  # True cluster 0, pred cluster 1
        assert cont[1, 0] == 2  # True cluster 1, pred cluster 0

    def test_different_cluster_counts(self):
        """Test with different numbers of clusters."""
        y_true = np.array([0, 0, 1, 1, 2, 2])
        y_pred = np.array([0, 0, 0, 1, 1, 1])
        cont = contingency_matrix(y_true, y_pred)
        assert cont.shape == (3, 2)


class TestAdjustedRandIndex:
    """Tests for AdjustedRandIndex metric."""

    def test_perfect_clustering(self):
        """Test ARI with perfect clustering."""
        ari = AdjustedRandIndex()
        y_true = np.array([0, 0, 1, 1, 2, 2])
        y_pred = np.array([0, 0, 1, 1, 2, 2])
        score = ari.compute(y_true, y_pred)
        assert score == pytest.approx(1.0, abs=1e-6)

    def test_perfect_clustering_different_labels(self):
        """Test ARI with perfect clustering but different label names."""
        ari = AdjustedRandIndex()
        y_true = np.array([0, 0, 1, 1, 2, 2])
        y_pred = np.array([5, 5, 3, 3, 7, 7])
        score = ari.compute(y_true, y_pred)
        assert score == pytest.approx(1.0, abs=1e-6)

    def test_random_clustering(self):
        """Test ARI with completely opposite clustering."""
        ari = AdjustedRandIndex()
        y_true = np.array([0, 0, 0, 1, 1, 1])
        y_pred = np.array([0, 1, 2, 0, 1, 2])
        score = ari.compute(y_true, y_pred)
        # ARI should be low for random clustering
        assert score < 0.1

    def test_single_sample(self):
        """Test ARI with single sample."""
        ari = AdjustedRandIndex()
        y_true = np.array([0])
        y_pred = np.array([1])
        score = ari.compute(y_true, y_pred)
        assert score == 1.0

    def test_all_same_cluster(self):
        """Test ARI when all samples in same cluster."""
        ari = AdjustedRandIndex()
        y_true = np.array([0, 0, 1, 1, 2, 2])
        y_pred = np.array([0, 0, 0, 0, 0, 0])
        score = ari.compute(y_true, y_pred)
        assert score == 0.0

    def test_callable(self):
        """Test that metric can be called as function."""
        ari = AdjustedRandIndex()
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([0, 0, 1, 1])
        score1 = ari.compute(y_true, y_pred)
        score2 = ari(y_true, y_pred)
        assert score1 == score2


class TestNormalizedMutualInformation:
    """Tests for NormalizedMutualInformation metric."""

    def test_perfect_clustering(self):
        """Test NMI with perfect clustering."""
        nmi = NormalizedMutualInformation()
        y_true = np.array([0, 0, 1, 1, 2, 2])
        y_pred = np.array([0, 0, 1, 1, 2, 2])
        score = nmi.compute(y_true, y_pred)
        assert score == pytest.approx(1.0, abs=1e-6)

    def test_perfect_clustering_different_labels(self):
        """Test NMI with perfect clustering but different labels."""
        nmi = NormalizedMutualInformation()
        y_true = np.array([0, 0, 1, 1, 2, 2])
        y_pred = np.array([5, 5, 3, 3, 7, 7])
        score = nmi.compute(y_true, y_pred)
        assert score == pytest.approx(1.0, abs=1e-6)

    def test_single_sample(self):
        """Test NMI with single sample."""
        nmi = NormalizedMutualInformation()
        y_true = np.array([0])
        y_pred = np.array([1])
        score = nmi.compute(y_true, y_pred)
        assert score == 1.0

    def test_all_same_cluster(self):
        """Test NMI when all samples in same cluster."""
        nmi = NormalizedMutualInformation()
        y_true = np.array([0, 0, 1, 1, 2, 2])
        y_pred = np.array([0, 0, 0, 0, 0, 0])
        score = nmi.compute(y_true, y_pred)
        assert score == 0.0

    def test_different_normalization_methods(self):
        """Test different normalization methods."""
        y_true = np.array([0, 0, 1, 1, 2, 2, 3, 3])
        y_pred = np.array([0, 0, 1, 1, 0, 0, 1, 1])

        nmi_arith = NormalizedMutualInformation(average_method="arithmetic")
        nmi_geom = NormalizedMutualInformation(average_method="geometric")
        nmi_min = NormalizedMutualInformation(average_method="min")
        nmi_max = NormalizedMutualInformation(average_method="max")

        score_arith = nmi_arith.compute(y_true, y_pred)
        score_geom = nmi_geom.compute(y_true, y_pred)
        score_min = nmi_min.compute(y_true, y_pred)
        score_max = nmi_max.compute(y_true, y_pred)

        # All should be between 0 and 1
        assert 0 <= score_arith <= 1
        assert 0 <= score_geom <= 1
        assert 0 <= score_min <= 1
        assert 0 <= score_max <= 1

    def test_invalid_normalization_method(self):
        """Test that invalid normalization method raises error."""
        nmi = NormalizedMutualInformation(average_method="invalid")
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([0, 1, 0, 1])
        with pytest.raises(ValueError, match="Unknown average_method"):
            nmi.compute(y_true, y_pred)


class TestHungarianAccuracy:
    """Tests for HungarianAccuracy metric."""

    def test_perfect_clustering(self):
        """Test Hungarian accuracy with perfect clustering."""
        hungarian = HungarianAccuracy()
        y_true = np.array([0, 0, 1, 1, 2, 2])
        y_pred = np.array([0, 0, 1, 1, 2, 2])
        score = hungarian.compute(y_true, y_pred)
        assert score == pytest.approx(1.0, abs=1e-6)

    def test_perfect_clustering_different_labels(self):
        """Test Hungarian with perfect clustering but permuted labels."""
        hungarian = HungarianAccuracy()
        y_true = np.array([0, 0, 1, 1, 2, 2])
        y_pred = np.array([2, 2, 0, 0, 1, 1])  # Labels are permuted
        score = hungarian.compute(y_true, y_pred)
        assert score == pytest.approx(1.0, abs=1e-6)

    def test_single_sample(self):
        """Test Hungarian with single sample."""
        hungarian = HungarianAccuracy()
        y_true = np.array([0])
        y_pred = np.array([1])
        score = hungarian.compute(y_true, y_pred)
        assert score == 1.0

    def test_completely_wrong(self):
        """Test Hungarian with worst case scenario."""
        hungarian = HungarianAccuracy()
        y_true = np.array([0, 0, 0, 1, 1, 1])
        y_pred = np.array([1, 1, 1, 0, 0, 0])
        score = hungarian.compute(y_true, y_pred)
        # Hungarian should still achieve perfect accuracy by swapping labels
        assert score == pytest.approx(1.0, abs=1e-6)

    def test_compute_with_assignment(self):
        """Test compute_with_assignment returns correct structure."""
        hungarian = HungarianAccuracy()
        y_true = np.array([0, 0, 1, 1, 2, 2])
        y_pred = np.array([5, 5, 3, 3, 7, 7])
        result = hungarian.compute_with_assignment(y_true, y_pred)

        assert "accuracy" in result
        assert "assignment" in result
        assert "contingency" in result
        assert result["accuracy"] == pytest.approx(1.0, abs=1e-6)
        assert isinstance(result["assignment"], dict)
        assert len(result["assignment"]) == 3  # 3 clusters


class TestClusteringEvaluator:
    """Tests for ClusteringEvaluator class."""

    def test_default_initialization(self):
        """Test evaluator with default metrics."""
        evaluator = ClusteringEvaluator()
        metrics = evaluator.list_metrics()
        assert "ARI" in metrics
        assert "NMI" in metrics
        assert "Hungarian" in metrics
        assert len(evaluator) == 3

    def test_custom_metrics(self):
        """Test evaluator with custom metrics."""
        evaluator = ClusteringEvaluator(
            metrics=[AdjustedRandIndex(name="CustomARI")], include_default=False
        )
        metrics = evaluator.list_metrics()
        assert metrics == ["CustomARI"]
        assert len(evaluator) == 1

    def test_evaluate(self):
        """Test basic evaluation."""
        evaluator = ClusteringEvaluator()
        y_true = np.array([0, 0, 1, 1, 2, 2])
        y_pred = np.array([0, 0, 1, 1, 2, 2])
        results = evaluator.evaluate(y_true, y_pred)

        assert "ARI" in results
        assert "NMI" in results
        assert "Hungarian" in results
        assert results["ARI"] == pytest.approx(1.0, abs=1e-6)
        assert results["NMI"] == pytest.approx(1.0, abs=1e-6)
        assert results["Hungarian"] == pytest.approx(1.0, abs=1e-6)

    def test_evaluate_specific_metrics(self):
        """Test evaluation with specific metrics."""
        evaluator = ClusteringEvaluator()
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([0, 0, 1, 1])
        results = evaluator.evaluate(y_true, y_pred, metrics=["ARI", "NMI"])

        assert "ARI" in results
        assert "NMI" in results
        assert "Hungarian" not in results

    def test_evaluate_invalid_metric(self):
        """Test that requesting invalid metric raises error."""
        evaluator = ClusteringEvaluator()
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([0, 0, 1, 1])
        with pytest.raises(ValueError, match="not found"):
            evaluator.evaluate(y_true, y_pred, metrics=["InvalidMetric"])

    def test_evaluate_multiple(self):
        """Test evaluating multiple predictions."""
        evaluator = ClusteringEvaluator()
        y_true = np.array([0, 0, 1, 1, 2, 2])
        predictions = {
            "algo1": np.array([0, 0, 1, 1, 2, 2]),
            "algo2": np.array([0, 0, 0, 1, 1, 1]),
        }
        results = evaluator.evaluate_multiple(y_true, predictions)

        assert "algo1" in results
        assert "algo2" in results
        assert results["algo1"]["ARI"] == pytest.approx(1.0, abs=1e-6)
        assert results["algo2"]["ARI"] < 1.0

    def test_add_remove_metric(self):
        """Test adding and removing metrics."""
        evaluator = ClusteringEvaluator(include_default=False)
        assert len(evaluator) == 0

        evaluator.add_metric(AdjustedRandIndex(name="ARI"))
        assert len(evaluator) == 1
        assert "ARI" in evaluator.list_metrics()

        evaluator.remove_metric("ARI")
        assert len(evaluator) == 0

    def test_get_metric(self):
        """Test getting metric by name."""
        evaluator = ClusteringEvaluator()
        ari = evaluator.get_metric("ARI")
        assert ari is not None
        assert isinstance(ari, AdjustedRandIndex)

        invalid = evaluator.get_metric("InvalidMetric")
        assert invalid is None

    def test_summary(self):
        """Test summary generation."""
        evaluator = ClusteringEvaluator()
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([0, 0, 1, 1])
        summary = evaluator.summary(y_true, y_pred)

        assert isinstance(summary, str)
        assert "ARI" in summary
        assert "NMI" in summary
        assert "Hungarian" in summary

    def test_repr(self):
        """Test string representation."""
        evaluator = ClusteringEvaluator()
        repr_str = repr(evaluator)
        assert "ClusteringEvaluator" in repr_str
        assert "ARI" in repr_str


class TestEdgeCases:
    """Tests for edge cases and special scenarios."""

    def test_string_labels(self):
        """Test that string labels work correctly."""
        evaluator = ClusteringEvaluator()
        y_true = np.array(["cat", "cat", "dog", "dog"])
        y_pred = np.array(["A", "A", "B", "B"])
        results = evaluator.evaluate(y_true, y_pred)

        assert results["ARI"] == pytest.approx(1.0, abs=1e-6)
        assert results["Hungarian"] == pytest.approx(1.0, abs=1e-6)

    def test_non_sequential_labels(self):
        """Test non-sequential numeric labels."""
        evaluator = ClusteringEvaluator()
        y_true = np.array([10, 10, 20, 20, 30, 30])
        y_pred = np.array([100, 100, 200, 200, 300, 300])
        results = evaluator.evaluate(y_true, y_pred)

        assert results["ARI"] == pytest.approx(1.0, abs=1e-6)

    def test_single_cluster_each(self):
        """Test when each sample is its own cluster."""
        evaluator = ClusteringEvaluator()
        y_true = np.array([0, 0, 1, 1])
        y_pred = np.array([0, 1, 2, 3])
        results = evaluator.evaluate(y_true, y_pred)

        # Results should be poor but valid
        assert 0 <= results["ARI"] <= 1
        assert 0 <= results["NMI"] <= 1
        assert 0 <= results["Hungarian"] <= 1

    def test_large_dataset(self):
        """Test with larger dataset."""
        np.random.seed(42)
        n_samples = 1000
        y_true = np.repeat(range(10), n_samples // 10)
        y_pred = y_true.copy()
        # Add some noise
        noise_indices = np.random.choice(n_samples, 50, replace=False)
        y_pred[noise_indices] = np.random.randint(0, 10, 50)

        evaluator = ClusteringEvaluator()
        results = evaluator.evaluate(y_true, y_pred)

        # Should have high scores with only 5% noise
        assert results["ARI"] > 0.85
        assert results["NMI"] > 0.85
        assert results["Hungarian"] > 0.85
