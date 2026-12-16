
import numpy as np
import pytest

from uqbench import classification_report


@pytest.fixture
def sample_data():
    P = np.array([
        [0.90, 0.05, 0.05],
        [0.10, 0.80, 0.10],
        [0.20, 0.30, 0.50],
        [0.70, 0.20, 0.10]
    ])

    y = np.array([0, 1, 2, 1])

    return P, y


def test_create_classification_report(sample_data):
    P, y = sample_data

    report = classification_report(P, y)

    assert report is not None


def test_summary_contains_expected_metrics(sample_data, capsys):
    P, y = sample_data

    report = classification_report(P, y)
    report.summary()

    captured = capsys.readouterr()
    summary = captured.out

    assert "Accuracy" in summary
    assert "Multiclass Brier Score" in summary
    assert "Negative Log-Likelihood" in summary
    assert "Expected Calibration Error" in summary
    assert "Maximum Calibration Error" in summary

def test_sample_results_shape(sample_data):
    P, y = sample_data

    report = classification_report(P, y)
    results = report.sample_results()

    assert len(results) == len(y)


def test_sample_results_have_uncertainty_columns(sample_data):
    P, y = sample_data

    report = classification_report(P, y)
    results = report.sample_results()

    expected_columns = [
        "predicted_class",
        "entropy",
        "normalized_entropy",
        "maximum_probability",
        "prediction_margin",
        "variation_ratio",
        "gini_uncertainty"
    ]

    for column in expected_columns:
        assert column in results.columns


def test_calibration_results_available(sample_data):
    P, y = sample_data

    report = classification_report(P, y)
    calibration = report.calibration_results()

    assert calibration is not None
    assert len(calibration) > 0


def test_report_without_ground_truth(sample_data, capsys):
    P, y = sample_data

    report = classification_report(P)
    report.summary()

    captured = capsys.readouterr()
    summary = captured.out

    assert "Accuracy" not in summary
    assert "Multiclass Brier Score" not in summary
    assert report.calibration_table is None


def test_invalid_probability_input():
    P = np.array([[0.8, 0.3]])

    with pytest.raises(ValueError):
        classification_report(P)


def test_class_names(sample_data):
    P, y = sample_data

    names = ["Class A", "Class B", "Class C"]

    report = classification_report(
        P, y, class_names=names
    )

    assert report is not None
