
import numpy as np
import pytest
from scipy.integrate import trapezoid

from uqbench.metrics.selective import (
    selective_prediction_metrics,
    risk_coverage_curve,
    area_under_risk_coverage_curve
)

@pytest.fixture
def test_data():
    probabilities = np.array([
        [0.90, 0.05, 0.05],
        [0.80, 0.10, 0.10],
        [0.45, 0.40, 0.15],
        [0.20, 0.70, 0.10],
        [0.34, 0.33, 0.33]
    ])

    y_true = np.array([0, 1, 0, 1, 2])

    return probabilities, y_true

def test_selective_prediction_returns_expected_results(test_data):

    probabilities, y_true = test_data

    results = selective_prediction_metrics(
        probabilities, y_true, threshold=0.70
    )

    assert results["coverage"] == pytest.approx(0.60)
    assert results["selective_risk"] == pytest.approx(1 / 3)
    assert results["accepted_count"] == 3
    assert results["rejected_count"] == 2
    assert results["threshold"] == 0.70

    assert np.array_equal(
        results["accepted_mask"],
        [True, True, False, True, False]
    )

def test_selective_prediction_perfect_predictions():

    probabilities = np.array([
        [0.90, 0.10],
        [0.10, 0.90],
        [0.80, 0.20]
    ])

    y_true = np.array([0, 1, 0])

    results = selective_prediction_metrics(
        probabilities, y_true, threshold=0.5
    )

    assert results["coverage"] == 1.0
    assert results["selective_risk"] == 0.0

def test_selective_prediction_no_accepted_samples():

    probabilities = np.array([
        [0.60, 0.40],
        [0.55, 0.45]
    ])

    y_true = np.array([0, 1])

    results = selective_prediction_metrics(
        probabilities, y_true, threshold=0.8
    )

    assert results["coverage"] == 0.0
    assert np.isnan(results["selective_risk"])
    assert results["accepted_count"] == 0
    assert results["rejected_count"] == 2

def test_selective_prediction_all_samples_accepted(test_data):

    probabilities, y_true = test_data

    results = selective_prediction_metrics(
        probabilities, y_true, threshold=0.0
    )

    assert results["coverage"] == 1.0
    assert results["accepted_count"] == 5
    assert results["rejected_count"] == 0

def test_selective_prediction_threshold_boundary():

    probabilities = np.array([
        [0.70, 0.30],
        [0.60, 0.40],
        [0.90, 0.10]
    ])

    y_true = np.array([0, 0, 0])

    results = selective_prediction_metrics(
        probabilities, y_true, threshold=0.70
    )

    assert results["accepted_count"] == 2
    assert results["coverage"] == pytest.approx(2 / 3)

@pytest.mark.parametrize(
    "threshold",
    [-0.1, 1.1, np.nan, np.inf, -np.inf, "0.5", True, None]
)
def test_selective_prediction_invalid_threshold(test_data, threshold):

    probabilities, y_true = test_data

    with pytest.raises(ValueError):
        selective_prediction_metrics(
            probabilities, y_true, threshold=threshold
        )

@pytest.mark.parametrize(
    "probabilities",
    [
        np.array([0.5, 0.5]),
        np.array([[0.5, 0.5], [0.2, 0.8, 0.0]], dtype=object),
        np.array([[0.7, 0.7]]),
        np.array([[np.nan, 0.5]]),
        np.array([[-0.1, 1.1]])
    ]
)
def test_selective_prediction_invalid_probabilities(probabilities):

    y_true = np.zeros(probabilities.shape[0], dtype=int)

    with pytest.raises(ValueError):
        selective_prediction_metrics(probabilities, y_true)

def test_selective_prediction_invalid_label_length(test_data):

    probabilities, _ = test_data

    with pytest.raises(ValueError):
        selective_prediction_metrics(
            probabilities,
            np.array([0, 1]),
            threshold=0.5
        )

def test_selective_prediction_invalid_label_range(test_data):

    probabilities, _ = test_data

    y_true = np.array([0, 1, 0, 1, 3])

    with pytest.raises(ValueError):
        selective_prediction_metrics(
            probabilities, y_true, threshold=0.5
        )

def test_risk_coverage_curve_expected_results(test_data):

    probabilities, y_true = test_data

    curve = risk_coverage_curve(probabilities, y_true)

    assert curve["coverage"][0] == 0.0
    assert curve["coverage"][-1] == 1.0

    assert len(curve["coverage"]) == len(curve["risk"])
    assert len(curve["thresholds"]) == len(curve["coverage"]) - 1

    assert np.all(np.diff(curve["coverage"]) > 0)

    assert np.all(curve["risk"] >= 0)
    assert np.all(curve["risk"] <= 1)

def test_risk_coverage_curve_tied_confidence():

    probabilities = np.array([
        [0.80, 0.20],
        [0.80, 0.20],
        [0.60, 0.40]
    ])

    y_true = np.array([0, 1, 0])

    curve = risk_coverage_curve(probabilities, y_true)

    # Equal-confidence samples must be accepted together
    assert np.allclose(
        curve["coverage"],
        [0.0, 2 / 3, 1.0]
    )

    assert np.allclose(
        curve["risk"],
        [0.0, 0.5, 1 / 3]
    )

def test_risk_coverage_curve_threshold_order(test_data):

    probabilities, y_true = test_data

    curve = risk_coverage_curve(probabilities, y_true)

    assert np.all(np.diff(curve["thresholds"]) < 0)

def test_aurc_matches_manual_calculation(test_data):

    probabilities, y_true = test_data

    curve = risk_coverage_curve(probabilities, y_true)

    expected_aurc = trapezoid(
        curve["risk"],
        curve["coverage"]
    )

    aurc = area_under_risk_coverage_curve(
        probabilities, y_true
    )

    assert aurc == pytest.approx(expected_aurc)

def test_aurc_is_bounded(test_data):

    probabilities, y_true = test_data

    aurc = area_under_risk_coverage_curve(
        probabilities, y_true
    )

    assert 0.0 <= aurc <= 1.0
# UQBench v0.4.0 — Excess AURC Tests

def test_excess_aurc_is_zero_for_optimal_ranking():
    from uqbench.metrics.selective import excess_area_under_risk_coverage_curve

    P = np.array([
        [0.90, 0.10],  # Correct
        [0.85, 0.15],  # Correct
        [0.60, 0.40],  # Incorrect
        [0.55, 0.45]   # Incorrect
    ])

    y = np.array([0, 0, 1, 1])

    result = excess_area_under_risk_coverage_curve(P, y)

    assert np.isclose(result, 0.0, atol=1e-10)


def test_excess_aurc_positive_for_poor_ranking():
    from uqbench.metrics.selective import (
        excess_area_under_risk_coverage_curve
    )

    P = np.array([
        [0.99, 0.01],  # Incorrect, high confidence
        [0.95, 0.05],  # Incorrect, high confidence
        [0.60, 0.40],  # Correct, lower confidence
        [0.55, 0.45]   # Correct, lower confidence
    ])

    y = np.array([1, 1, 0, 0])

    result = excess_area_under_risk_coverage_curve(P, y)

    assert result > 0
def test_excess_aurc_zero_for_perfect_classifier():
    from uqbench.metrics.selective import excess_area_under_risk_coverage_curve

    P = np.array([
        [0.90, 0.10],
        [0.20, 0.80],
        [0.85, 0.15],
        [0.10, 0.90]
    ])

    y = np.array([0, 1, 0, 1])

    result = excess_area_under_risk_coverage_curve(P, y)

    assert np.isclose(result, 0.0, atol=1e-10)

def test_excess_aurc_with_tied_confidence_scores():
    from uqbench.metrics.selective import (
        excess_area_under_risk_coverage_curve
    )

    # All samples have identical confidence.
    # Predictions are class 0 for all samples.
    P = np.array([
        [0.80, 0.20],
        [0.80, 0.20],
        [0.80, 0.20],
        [0.80, 0.20]
    ])

    # Two correct and two incorrect predictions.
    y = np.array([0, 1, 0, 1])

    result = excess_area_under_risk_coverage_curve(P, y)

    assert result > 0.0
    assert result <= 1.0
