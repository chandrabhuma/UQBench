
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
# UQBench v0.3.0 — Calibration Integration Tests

def test_summary_contains_new_calibration_metrics(sample_data):
    P, y = sample_data

    report = classification_report(P, y)
    metrics = report.calibration_metrics

    assert "Adaptive Expected Calibration Error" in metrics.index
    assert "Classwise Expected Calibration Error" in metrics.index


def test_adaptive_calibration_results_available(sample_data):
    P, y = sample_data

    report = classification_report(P, y)

    adaptive_results = report.adaptive_calibration_results()

    assert adaptive_results is not None
    assert len(adaptive_results) > 0
    assert "confidence" in adaptive_results.columns
    assert "accuracy" in adaptive_results.columns


def test_classwise_calibration_results_available(sample_data):
    P, y = sample_data

    report = classification_report(P, y)

    classwise_results = report.classwise_calibration_results()

    assert classwise_results is not None
    assert len(classwise_results) == P.shape[1]
    assert "class" in classwise_results.columns
    assert "Classwise_ECE" in classwise_results.columns


def test_calibration_tables_without_ground_truth(sample_data):
    P, y = sample_data

    report = classification_report(P)

    assert report.adaptive_calibration_table is None
    assert report.classwise_calibration_table is None
# RMSCE Integration Tests — UQBench v0.3.0

def test_rmsce_appears_in_calibration_metrics(sample_data):
    P, y = sample_data

    report = classification_report(P, y)

    assert "Root Mean Squared Calibration Error" in (
        report.calibration_metrics.index
    )


def test_rmsce_value_is_bounded(sample_data):
    P, y = sample_data

    report = classification_report(P, y)

    rmsce = report.calibration_metrics[
        "Root Mean Squared Calibration Error"
    ]

    assert 0 <= rmsce <= 1


def test_rmsce_is_absent_without_ground_truth(sample_data):
    P, y = sample_data

    report = classification_report(P)

    assert report.calibration_metrics is None


# UQBench v0.4.0 — Complete Summary Tests

def test_summary_contains_selective_prediction_metrics(sample_data, capsys):
    P, y = sample_data

    report = classification_report(P, y)

    report.selective_prediction_results(threshold=0.70)
    report.risk_coverage_results()

    report.summary()

    summary = capsys.readouterr().out

    assert "Selective Prediction Metrics" in summary
    assert "Coverage" in summary
    assert "Selective Risk" in summary
    assert "AURC" in summary


def test_summary_without_selective_results(sample_data, capsys):
    P, y = sample_data

    report = classification_report(P, y)
    report.summary()

    summary = capsys.readouterr().out

    assert "Selective Prediction Metrics" not in summary


# UQBench v0.4.0 — Readable Report Representation Tests

def test_str_returns_readable_report(sample_data):
    P, y = sample_data

    report = classification_report(P, y)
    result = str(report)

    assert isinstance(result, str)
    assert "UQBench - Classification Report" in result
    assert "Predictive Uncertainty Metrics" in result
    assert "Accuracy" in result


def test_print_report_matches_summary(sample_data, capsys):
    P, y = sample_data

    report = classification_report(P, y)

    report.summary()
    summary_output = capsys.readouterr().out

    print(report)
    print_output = capsys.readouterr().out

    assert print_output == summary_output


def test_repr_contains_report_dimensions(sample_data):
    P, y = sample_data

    report = classification_report(P, y)
    representation = repr(report)

    assert "ClassificationReport" in representation
    assert f"n_samples={len(y)}" in representation
    assert f"n_classes={P.shape[1]}" in representation
# UQBench v0.4.0 — TACE Integration Tests

def test_classification_report_contains_tace(sample_data):
    P, y = sample_data

    report = classification_report(P, y)

    assert (
        "Thresholded Adaptive Calibration Error"
        in report.calibration_metrics.index
    )


def test_summary_displays_tace(sample_data, capsys):
    P, y = sample_data

    report = classification_report(P, y)
    report.summary()

    output = capsys.readouterr().out

    assert "Thresholded Adaptive Calibration Error" in output

def test_class_names_are_normalized(sample_data):
    P, y = sample_data

    report = classification_report(
        P, y, class_names=[" Class A ", "Class B", " Class C"]
    )

    assert report.class_names == ["Class A", "Class B", "Class C"]


@pytest.mark.parametrize(
    "names, error",
    [
        (["Class A", "Class B"], ValueError),
        (["Class A", "", "Class C"], ValueError),
        (["Class A", "   ", "Class C"], ValueError),
        (["Class A", "Class A", "Class C"], ValueError),
        (["Class A", 2, "Class C"], TypeError),
    ]
)
def test_invalid_class_names(sample_data, names, error):
    P, y = sample_data

    with pytest.raises(error):
        classification_report(P, y, class_names=names)


def test_class_names_reject_unsupported_container(sample_data):
    P, y = sample_data

    with pytest.raises(TypeError):
        classification_report(P, y, class_names="ABC")


def test_class_names_reject_multidimensional_array(sample_data):
    P, y = sample_data

    names = np.array([["Class A", "Class B", "Class C"]])

    with pytest.raises(ValueError):
        classification_report(P, y, class_names=names)
