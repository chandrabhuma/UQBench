
import numpy as np
import pytest

from uqbench import classification_report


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


def test_selective_prediction_results(test_data):
    probabilities, y_true = test_data
    report = classification_report(probabilities, y_true)

    results = report.selective_prediction_results(threshold=0.7)

    assert results["Coverage"] == pytest.approx(0.6)
    assert results["Selective Risk"] == pytest.approx(1 / 3)
    assert results["Accepted Samples"] == 3
    assert results["Rejected Samples"] == 2


def test_accepted_mask(test_data):
    probabilities, y_true = test_data
    report = classification_report(probabilities, y_true)

    report.selective_prediction_results(threshold=0.7)

    expected_mask = np.array([True, True, False, True, False])

    np.testing.assert_array_equal(report.accepted_mask, expected_mask)


def test_risk_coverage_results(test_data):
    probabilities, y_true = test_data
    report = classification_report(probabilities, y_true)

    results = report.risk_coverage_results()

    expected_coverage = np.array([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    expected_risk = np.array([0, 0, 0.5, 1/3, 0.25, 0.4])

    np.testing.assert_allclose(results["Coverage"], expected_coverage)
    np.testing.assert_allclose(results["Risk"], expected_risk)


def test_aurc(test_data):
    probabilities, y_true = test_data
    report = classification_report(probabilities, y_true)

    report.risk_coverage_results()

    assert report.aurc == pytest.approx(0.25666666666666665)


def test_selective_prediction_without_labels(test_data):
    probabilities, _ = test_data
    report = classification_report(probabilities)

    with pytest.raises(ValueError):
        report.selective_prediction_results()


def test_risk_coverage_without_labels(test_data):
    probabilities, _ = test_data
    report = classification_report(probabilities)

    with pytest.raises(ValueError):
        report.risk_coverage_results()
