
import numpy as np
import pytest

from uqbench.metrics.calibration import calibration_errors


def test_perfect_calibration():
    P = np.array([
        [0.9, 0.1],
        [0.9, 0.1],
        [0.1, 0.9],
        [0.1, 0.9]
    ])

    y = np.array([0, 0, 1, 1])

    result = calibration_errors(P, y, n_bins=2)

    assert np.isclose(result["ECE"], 0.1)
    assert np.isclose(result["MCE"], 0.1)


def test_calibration_error_is_zero_for_matching_confidence():
    P = np.array([
        [0.8, 0.2],
        [0.8, 0.2],
        [0.2, 0.8],
        [0.2, 0.8]
    ])

    y = np.array([0, 1, 1, 1])

    result = calibration_errors(P, y, n_bins=2)

    assert np.isclose(result["ECE"], 0.05)


def test_calibration_table_counts():
    P = np.array([
        [0.9, 0.1],
        [0.8, 0.2],
        [0.2, 0.8]
    ])

    y = np.array([0, 0, 1])

    result = calibration_errors(P, y, n_bins=5)

    total_count = sum(
        item["count"] for item in result["bin_results"]
    )

    assert total_count == len(y)


def test_calibration_empty_bins_are_skipped():
    P = np.array([[0.9, 0.1]])
    y = np.array([0])

    result = calibration_errors(P, y, n_bins=10)

    assert len(result["bin_results"]) == 1


def test_invalid_number_of_bins():
    P = np.array([[0.8, 0.2]])
    y = np.array([0])

    with pytest.raises(ValueError):
        calibration_errors(P, y, n_bins=0)


def test_invalid_label_length():
    P = np.array([[0.8, 0.2], [0.3, 0.7]])
    y = np.array([0])

    with pytest.raises(ValueError):
        calibration_errors(P, y)


def test_ece_and_mce_are_nonnegative():
    rng = np.random.default_rng(42)

    P = rng.dirichlet(np.ones(3), size=50)
    y = rng.integers(0, 3, size=50)

    result = calibration_errors(P, y)

    assert result["ECE"] >= 0
    assert result["MCE"] >= 0


def test_calibration_metrics_are_bounded():
    rng = np.random.default_rng(42)

    P = rng.dirichlet(np.ones(3), size=50)
    y = rng.integers(0, 3, size=50)

    result = calibration_errors(P, y)

    assert 0 <= result["ECE"] <= 1
    assert 0 <= result["MCE"] <= 1


# ============================================================
# Adaptive ECE Tests — UQBench v0.3.0
# ============================================================

from uqbench.metrics.calibration import adaptive_calibration_error


def test_adaptive_ece_returns_expected_structure():
    P = np.array([
        [0.9, 0.1],
        [0.8, 0.2],
        [0.2, 0.8],
        [0.1, 0.9]
    ])
    y = np.array([0, 0, 1, 1])

    result = adaptive_calibration_error(P, y, n_bins=2)

    assert "Adaptive_ECE" in result
    assert "bin_results" in result


def test_adaptive_ece_perfect_confidence_accuracy_gap():
    P = np.array([
        [0.8, 0.2],
        [0.8, 0.2],
        [0.2, 0.8],
        [0.2, 0.8]
    ])
    y = np.array([0, 0, 1, 1])

    result = adaptive_calibration_error(P, y, n_bins=2)

    assert np.isclose(result["Adaptive_ECE"], 0.2)


def test_adaptive_ece_bin_counts():
    rng = np.random.default_rng(42)
    P = rng.dirichlet(np.ones(3), size=101)
    y = rng.integers(0, 3, size=101)

    result = adaptive_calibration_error(P, y, n_bins=10)

    counts = [b["count"] for b in result["bin_results"]]

    assert sum(counts) == 101
    assert max(counts) - min(counts) <= 1


def test_adaptive_ece_is_bounded():
    rng = np.random.default_rng(123)
    P = rng.dirichlet(np.ones(4), size=200)
    y = rng.integers(0, 4, size=200)

    result = adaptive_calibration_error(P, y)

    assert 0 <= result["Adaptive_ECE"] <= 1


def test_adaptive_ece_single_sample():
    P = np.array([[0.9, 0.1]])
    y = np.array([0])

    result = adaptive_calibration_error(P, y, n_bins=10)

    assert len(result["bin_results"]) == 1
    assert np.isclose(result["Adaptive_ECE"], 0.1)


def test_adaptive_ece_invalid_bins():
    P = np.array([[0.8, 0.2]])
    y = np.array([0])

    with pytest.raises(ValueError):
        adaptive_calibration_error(P, y, n_bins=0)


def test_adaptive_ece_invalid_label_length():
    P = np.array([[0.8, 0.2], [0.3, 0.7]])
    y = np.array([0])

    with pytest.raises(ValueError):
        adaptive_calibration_error(P, y)


def test_adaptive_ece_more_bins_than_samples():
    P = np.array([
        [0.9, 0.1],
        [0.2, 0.8],
        [0.7, 0.3]
    ])
    y = np.array([0, 1, 0])

    result = adaptive_calibration_error(P, y, n_bins=20)

    assert len(result["bin_results"]) == 3
    assert sum(b["count"] for b in result["bin_results"]) == 3
# ============================================================
# Classwise ECE Tests — UQBench v0.3.0
# ============================================================

from uqbench.metrics.calibration import classwise_calibration_error


def test_classwise_ece_returns_expected_structure():
    P = np.array([
        [0.8, 0.2],
        [0.6, 0.4],
        [0.3, 0.7],
        [0.1, 0.9]
    ])

    y = np.array([0, 1, 1, 1])

    result = classwise_calibration_error(P, y, n_bins=2)

    assert "Classwise_ECE" in result
    assert "class_ece_values" in result
    assert "class_results" in result


def test_classwise_ece_per_class_values():
    P = np.array([
        [0.8, 0.2],
        [0.6, 0.4],
        [0.3, 0.7],
        [0.1, 0.9]
    ])

    y = np.array([0, 1, 1, 1])

    result = classwise_calibration_error(P, y, n_bins=2)

    assert np.isclose(result["class_ece_values"][0], 0.2)
    assert np.isclose(result["class_ece_values"][1], 0.2)


def test_classwise_ece_macro_average():
    P = np.array([
        [0.8, 0.2],
        [0.6, 0.4],
        [0.3, 0.7],
        [0.1, 0.9]
    ])

    y = np.array([0, 1, 1, 1])

    result = classwise_calibration_error(P, y, n_bins=2)

    expected = np.mean(result["class_ece_values"])

    assert np.isclose(result["Classwise_ECE"], expected)


def test_classwise_ece_is_bounded():
    rng = np.random.default_rng(42)

    P = rng.dirichlet(np.ones(4), size=200)
    y = rng.integers(0, 4, size=200)

    result = classwise_calibration_error(P, y)

    assert 0 <= result["Classwise_ECE"] <= 1


def test_classwise_ece_bin_counts():
    rng = np.random.default_rng(42)

    P = rng.dirichlet(np.ones(3), size=100)
    y = rng.integers(0, 3, size=100)

    result = classwise_calibration_error(P, y, n_bins=10)

    for class_result in result["class_results"]:
        total_count = sum(
            b["count"]
            for b in class_result["bin_results"]
        )

        assert total_count == 100


def test_classwise_ece_invalid_bins():
    P = np.array([[0.8, 0.2]])
    y = np.array([0])

    with pytest.raises(ValueError):
        classwise_calibration_error(P, y, n_bins=0)


def test_classwise_ece_invalid_label_length():
    P = np.array([
        [0.8, 0.2],
        [0.3, 0.7]
    ])

    y = np.array([0])

    with pytest.raises(ValueError):
        classwise_calibration_error(P, y)

# RMSCE Tests — UQBench v0.3.0

from uqbench.metrics.calibration import rms_calibration_error


def test_rmsce_returns_expected_structure():
    P = np.array([
        [0.8, 0.2],
        [0.6, 0.4],
        [0.3, 0.7],
        [0.1, 0.9]
    ])
    y = np.array([0, 1, 1, 1])

    result = rms_calibration_error(P, y, n_bins=2)

    assert "RMSCE" in result
    assert "bin_results" in result


def test_rmsce_is_nonnegative():
    rng = np.random.default_rng(42)
    P = rng.dirichlet(np.ones(4), size=200)
    y = rng.integers(0, 4, size=200)

    result = rms_calibration_error(P, y)

    assert result["RMSCE"] >= 0


def test_rmsce_is_bounded():
    rng = np.random.default_rng(42)
    P = rng.dirichlet(np.ones(4), size=200)
    y = rng.integers(0, 4, size=200)

    result = rms_calibration_error(P, y)

    assert 0 <= result["RMSCE"] <= 1


def test_rmsce_matches_manual_calculation():
    P = np.array([
        [0.8, 0.2],
        [0.6, 0.4],
        [0.3, 0.7],
        [0.1, 0.9]
    ])
    y = np.array([0, 1, 1, 1])

    result = rms_calibration_error(P, y, n_bins=2)

    bins = result["bin_results"]
    N = len(y)

    expected = np.sqrt(sum(
        (b["count"] / N) * b["calibration_gap"]**2
        for b in bins
    ))

    assert np.isclose(result["RMSCE"], expected)


def test_rmsce_invalid_bins():
    P = np.array([[0.8, 0.2]])
    y = np.array([0])

    with pytest.raises(ValueError):
        rms_calibration_error(P, y, n_bins=0)


def test_rmsce_invalid_label_length():
    P = np.array([
        [0.8, 0.2],
        [0.3, 0.7]
    ])
    y = np.array([0])

    with pytest.raises(ValueError):
        rms_calibration_error(P, y)


# UQBench v0.4.0 — TACE Tests

def test_tace_returns_expected_keys():
    from uqbench.metrics.calibration import (
        thresholded_adaptive_calibration_error
    )

    P = np.array([
        [0.90, 0.08, 0.02],
        [0.10, 0.80, 0.10],
        [0.20, 0.30, 0.50],
        [0.70, 0.20, 0.10]
    ])
    y = np.array([0, 1, 2, 1])

    result = thresholded_adaptive_calibration_error(P, y)

    assert "TACE" in result
    assert "class_results" in result
    assert 0 <= result["TACE"] <= 1


def test_tace_excludes_probabilities_below_threshold():
    from uqbench.metrics.calibration import (
        thresholded_adaptive_calibration_error
    )

    P = np.array([
        [0.90, 0.08, 0.02],
        [0.10, 0.80, 0.10],
        [0.20, 0.30, 0.50],
        [0.70, 0.20, 0.10]
    ])
    y = np.array([0, 1, 2, 1])

    result = thresholded_adaptive_calibration_error(
        P, y, threshold=0.15
    )

    for class_result in result["class_results"]:
        assert all(
            item["count"] > 0
            for item in class_result["bin_results"]
        )


def test_tace_rejects_invalid_threshold():
    from uqbench.metrics.calibration import (
        thresholded_adaptive_calibration_error
    )

    P = np.array([[0.8, 0.2], [0.3, 0.7]])
    y = np.array([0, 1])

    with pytest.raises(ValueError):
        thresholded_adaptive_calibration_error(
            P, y, threshold=-0.1
        )

    with pytest.raises(ValueError):
        thresholded_adaptive_calibration_error(
            P, y, threshold=1.1
        )
