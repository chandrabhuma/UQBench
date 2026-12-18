
import numpy as np
import pandas as pd
import pytest

import matplotlib
matplotlib.use("Agg")

from uqbench.plots.classification_plots import plot_risk_coverage_curve


@pytest.fixture
def risk_coverage_data():
    return pd.DataFrame({
        "Coverage": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        "Risk": [0.0, 0.0, 0.5, 1/3, 0.25, 0.4],
        "Threshold": [np.nan, 0.9, 0.8, 0.7, 0.45, 0.34]
    })


def test_plot_risk_coverage_curve(risk_coverage_data):
    fig, ax = plot_risk_coverage_curve(
        risk_coverage_data,
        aurc=0.256667
    )

    assert ax.get_xlabel() == "Coverage"
    assert ax.get_ylabel() == "Selective Risk"

    import matplotlib.pyplot as plt
    plt.close(fig)


def test_plot_without_aurc(risk_coverage_data):
    fig, ax = plot_risk_coverage_curve(risk_coverage_data)

    assert ax.get_title() == "Risk-Coverage Curve"

    import matplotlib.pyplot as plt
    plt.close(fig)


def test_plot_missing_column():
    invalid_data = pd.DataFrame({
        "Coverage": [0.0, 1.0]
    })

    with pytest.raises(ValueError):
        plot_risk_coverage_curve(invalid_data)


def test_plot_empty_table():
    empty_data = pd.DataFrame(columns=["Coverage", "Risk"])

    with pytest.raises(ValueError):
        plot_risk_coverage_curve(empty_data)


def test_plot_invalid_values():
    invalid_data = pd.DataFrame({
        "Coverage": [0.0, 1.2],
        "Risk": [0.0, 0.5]
    })

    with pytest.raises(ValueError):
        plot_risk_coverage_curve(invalid_data)
