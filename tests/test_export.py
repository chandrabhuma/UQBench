
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import matplotlib.pyplot as plt

from uqbench import classification_report


@pytest.fixture
def test_data():
    np.random.seed(42)

    n_samples = 100
    n_classes = 4

    y_true = np.random.randint(0, n_classes, n_samples)
    probabilities = np.zeros((n_samples, n_classes))

    for i in range(n_samples):
        alpha = np.ones(n_classes) * 0.5
        alpha[y_true[i]] = 5.0
        probabilities[i] = np.random.dirichlet(alpha)

    return probabilities, y_true


def test_export_all_formats(tmp_path, test_data, monkeypatch):

    monkeypatch.setattr(plt, "show", lambda: None)

    probabilities, y_true = test_data

    report = classification_report(
        probabilities=probabilities,
        y_true=y_true
    )

    exported = report.export_results(
        output_dir=str(tmp_path),
        formats=["csv", "png", "pdf"]
    )

    assert len(exported) == 19

    # Verify selective prediction exports
    assert "risk_coverage_results" in exported
    assert "risk_coverage_curve_png" in exported
    assert "risk_coverage_curve_pdf" in exported

    # Verify exported files exist
    for key in [
        "risk_coverage_results",
        "risk_coverage_curve_png",
        "risk_coverage_curve_pdf"
    ]:
        assert Path(exported[key]).exists()

    # Verify newly added v0.3.0 calibration exports
    assert "adaptive_calibration_results" in exported
    assert "classwise_calibration_results" in exported
    assert "adaptive_reliability_diagram_png" in exported
    assert "adaptive_reliability_diagram_pdf" in exported
    assert "classwise_ece_png" in exported
    assert "classwise_ece_pdf" in exported

    for file_path in exported.values():
        assert tmp_path.joinpath(
            file_path.replace(str(tmp_path) + "/", "")
        ).exists()


def test_export_without_labels(tmp_path, test_data, monkeypatch):

    monkeypatch.setattr(plt, "show", lambda: None)

    probabilities, _ = test_data

    report = classification_report(probabilities=probabilities)

    exported = report.export_results(
        output_dir=str(tmp_path),
        formats=["csv", "png"]
    )

    assert "sample_results" in exported
    assert "uncertainty_metrics" in exported
    assert "summary_metrics" in exported

    assert "calibration_results" not in exported
    assert "reliability_diagram_png" not in exported


def test_export_invalid_format(tmp_path, test_data):

    probabilities, y_true = test_data

    report = classification_report(probabilities, y_true)

    with pytest.raises(ValueError):
        report.export_results(
            output_dir=str(tmp_path),
            formats=["csv", "jpg"]
        )


def test_export_empty_formats(tmp_path, test_data):

    probabilities, y_true = test_data

    report = classification_report(probabilities, y_true)

    with pytest.raises(ValueError):
        report.export_results(
            output_dir=str(tmp_path),
            formats=[]
        )


def test_export_with_conformal_results(tmp_path, test_data, monkeypatch):

    monkeypatch.setattr(plt, "show", lambda: None)

    probabilities, y_true = test_data

    class_names = ["covered", "true_class", "prediction_set_size", "Class_D"]

    report = classification_report(
        probabilities=probabilities,
        y_true=y_true,
        class_names=class_names
    )

    # Create valid Boolean prediction sets.
    prediction_sets = probabilities >= 0.15

    # Ensure every sample's true class is included.
    prediction_sets[np.arange(len(y_true)), y_true] = True

    report.conformal_prediction_results(prediction_sets)

    exported = report.export_results(
        output_dir=str(tmp_path),
        formats=["csv", "png", "pdf"]
    )

    expected_keys = [
        "conformal_prediction_results",
        "conformal_set_size_distribution_png",
        "conformal_set_size_distribution_pdf",
        "conformal_classwise_coverage_png",
        "conformal_classwise_coverage_pdf"
    ]

    for key in expected_keys:
        assert key in exported
        assert Path(exported[key]).exists()

    # Verify per-sample conformal CSV.
    conformal_df = pd.read_csv(
        exported["conformal_prediction_results"]
    )

    expected_columns = [
        "true_class",
        "prediction_set_size",
        "covered",
        *[
            f"class_{i} ({name})"
            for i, name in enumerate(class_names)
        ]
    ]

    assert list(conformal_df.columns) == expected_columns
    assert len(conformal_df) == len(y_true)
    assert conformal_df["covered"].all()

    # Verify aggregate conformal metrics in summary CSV.
    summary_df = pd.read_csv(
        exported["summary_metrics"]
    )

    conformal_summary = summary_df[
        summary_df["Metric Group"] == "Conformal Prediction"
    ]

    assert len(conformal_summary) == 4
    assert set(conformal_summary["Metric"]) == {
        "Empirical Coverage",
        "Average Set Size",
        "Singleton Rate",
        "Empty Set Rate"
    }
