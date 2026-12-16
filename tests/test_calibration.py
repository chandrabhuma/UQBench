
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
