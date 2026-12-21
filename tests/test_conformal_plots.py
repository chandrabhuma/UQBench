
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from uqbench.plots.conformal_plots import (
    plot_prediction_set_size_distribution,
    plot_classwise_coverage
)


def test_prediction_set_size_distribution():
    prediction_sets = np.array([
        [True, False, False],
        [True, True, False],
        [False, True, False],
        [False, False, True],
        [False, False, False],
        [True, True, True]
    ], dtype=bool)

    fig, ax = plot_prediction_set_size_distribution(prediction_sets)

    assert fig is not None
    assert len(ax.patches) == 4
    assert [int(bar.get_height()) for bar in ax.patches] == [1, 3, 1, 1]

    plt.close(fig)


def test_prediction_set_size_invalid_input():
    with pytest.raises(ValueError):
        plot_prediction_set_size_distribution([[1, 0], [0, 1]])

    with pytest.raises(ValueError):
        plot_prediction_set_size_distribution(np.array([True, False]))


def test_classwise_coverage_values():
    prediction_sets = np.array([
        [True, False, False],
        [True, True, False],
        [False, True, False],
        [True, False, False],
        [False, False, True]
    ], dtype=bool)

    y_true = np.array([0, 0, 1, 1, 2])

    fig, ax = plot_classwise_coverage(
        prediction_sets,
        y_true,
        class_names=["A", "B", "C"]
    )

    heights = [bar.get_height() for bar in ax.patches]

    assert np.allclose(heights, [1.0, 0.5, 1.0])

    plt.close(fig)


def test_classwise_coverage_absent_class():
    prediction_sets = np.array([
        [True, False, False, False],
        [False, True, False, False],
        [False, False, True, False]
    ], dtype=bool)

    y_true = np.array([0, 1, 2])

    fig, ax = plot_classwise_coverage(
        prediction_sets,
        y_true,
        class_names=["A", "B", "C", "D"]
    )

    assert len(ax.patches) == 3
    assert len(ax.get_xticklabels()) == 4
    assert ax.get_xticklabels()[3].get_text() == "D"

    plt.close(fig)


def test_classwise_coverage_invalid_class_names():
    prediction_sets = np.array([
        [True, False],
        [False, True]
    ], dtype=bool)

    y_true = np.array([0, 1])

    with pytest.raises(ValueError):
        plot_classwise_coverage(
            prediction_sets,
            y_true,
            class_names=["Only one name"]
        )



def test_prediction_set_size_distribution_saves_file(tmp_path):
    prediction_sets = np.array([
        [True, False, False],
        [True, True, False],
        [False, False, True],
        [False, False, False]
    ], dtype=bool)

    output_path = tmp_path / "set_size.png"

    fig, ax = plot_prediction_set_size_distribution(
        prediction_sets,
        save_path=output_path
    )

    assert output_path.exists()
    assert output_path.stat().st_size > 0

    plt.close(fig)


def test_classwise_coverage_saves_file(tmp_path):
    prediction_sets = np.array([
        [True, False],
        [False, True],
        [True, False],
        [False, True]
    ], dtype=bool)

    y_true = np.array([0, 1, 0, 1])

    output_path = tmp_path / "classwise_coverage.png"

    fig, ax = plot_classwise_coverage(
        prediction_sets,
        y_true,
        save_path=output_path
    )

    assert output_path.exists()
    assert output_path.stat().st_size > 0

    plt.close(fig)
