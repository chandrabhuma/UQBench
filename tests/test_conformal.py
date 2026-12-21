import numpy as np
import pytest

from uqbench.metrics.conformal import conformal_prediction_metrics


@pytest.fixture
def test_data():
    prediction_sets = np.array([
        [True,  False, False],
        [True,  True,  False],
        [False, True,  False],
        [False, False, True ],
        [False, False, False]
    ])

    y_true = np.array([0, 1, 0, 2, 1])

    return prediction_sets, y_true


def test_conformal_metrics_expected_results(test_data):

    prediction_sets, y_true = test_data

    results = conformal_prediction_metrics(
        prediction_sets, y_true
    )

    assert results["empirical_coverage"] == pytest.approx(0.6)
    assert results["average_set_size"] == pytest.approx(1.0)
    assert results["singleton_rate"] == pytest.approx(0.6)
    assert results["empty_set_rate"] == pytest.approx(0.2)

    assert results["classwise_coverage"] == {
        0: pytest.approx(0.5),
        1: pytest.approx(0.5),
        2: pytest.approx(1.0)
    }


def test_conformal_metrics_perfect_coverage():

    prediction_sets = np.array([
        [True, False],
        [False, True],
        [True, False]
    ])

    y_true = np.array([0, 1, 0])

    results = conformal_prediction_metrics(
        prediction_sets, y_true
    )

    assert results["empirical_coverage"] == 1.0
    assert results["average_set_size"] == 1.0
    assert results["singleton_rate"] == 1.0
    assert results["empty_set_rate"] == 0.0


def test_conformal_metrics_all_empty_sets():

    prediction_sets = np.zeros((4, 3), dtype=bool)
    y_true = np.array([0, 1, 2, 0])

    results = conformal_prediction_metrics(
        prediction_sets, y_true
    )

    assert results["empirical_coverage"] == 0.0
    assert results["average_set_size"] == 0.0
    assert results["singleton_rate"] == 0.0
    assert results["empty_set_rate"] == 1.0


def test_conformal_metrics_all_classes_included():

    prediction_sets = np.ones((4, 3), dtype=bool)
    y_true = np.array([0, 1, 2, 0])

    results = conformal_prediction_metrics(
        prediction_sets, y_true
    )

    assert results["empirical_coverage"] == 1.0
    assert results["average_set_size"] == 3.0
    assert results["singleton_rate"] == 0.0
    assert results["empty_set_rate"] == 0.0


def test_conformal_metrics_absent_class():

    prediction_sets = np.array([
        [True, False, False],
        [False, True, False]
    ])

    y_true = np.array([0, 1])

    results = conformal_prediction_metrics(
        prediction_sets, y_true
    )

    assert results["classwise_coverage"][0] == 1.0
    assert results["classwise_coverage"][1] == 1.0
    assert np.isnan(results["classwise_coverage"][2])


@pytest.mark.parametrize(
    "prediction_sets",
    [
        np.array([True, False]),
        np.array([[[True, False]]]),
        np.empty((0, 2), dtype=bool),
        np.empty((2, 0), dtype=bool),
        np.array([[1, 0], [0, 1]]),
        np.array([[0.0, 1.0], [1.0, 0.0]])
    ]
)
def test_conformal_metrics_invalid_prediction_sets(prediction_sets):

    y_true = np.zeros(
        prediction_sets.shape[0], dtype=int
    )

    with pytest.raises(ValueError):
        conformal_prediction_metrics(
            prediction_sets, y_true
        )


def test_conformal_metrics_invalid_label_dimension():

    prediction_sets = np.ones((3, 2), dtype=bool)
    y_true = np.array([[0, 1, 0]])

    with pytest.raises(ValueError):
        conformal_prediction_metrics(
            prediction_sets, y_true
        )


def test_conformal_metrics_invalid_label_length():

    prediction_sets = np.ones((3, 2), dtype=bool)
    y_true = np.array([0, 1])

    with pytest.raises(ValueError):
        conformal_prediction_metrics(
            prediction_sets, y_true
        )


@pytest.mark.parametrize(
    "y_true",
    [
        np.array([-1, 0]),
        np.array([0, 2]),
        np.array([0.0, 1.0]),
        np.array([True, False])
    ]
)
def test_conformal_metrics_invalid_labels(y_true):

    prediction_sets = np.ones((2, 2), dtype=bool)

    with pytest.raises(ValueError):
        conformal_prediction_metrics(
            prediction_sets, y_true
        )


from uqbench.classification import ClassificationReport


def test_classification_report_conformal_integration():

    probabilities = np.array([
        [0.80, 0.15, 0.05],
        [0.10, 0.75, 0.15],
        [0.60, 0.25, 0.15],
        [0.10, 0.20, 0.70],
        [0.20, 0.65, 0.15]
    ])

    y_true = np.array([0, 1, 0, 2, 1])

    prediction_sets = np.array([
        [True, False, False],
        [True, True, False],
        [False, True, False],
        [False, False, True],
        [False, False, False]
    ])

    report = ClassificationReport(probabilities, y_true)

    results = report.conformal_prediction_results(prediction_sets)

    assert results["Empirical Coverage"] == pytest.approx(0.6)
    assert results["Average Set Size"] == pytest.approx(1.0)
    assert results["Singleton Rate"] == pytest.approx(0.6)
    assert results["Empty Set Rate"] == pytest.approx(0.2)

    assert report.conformal_metrics is not None


def test_classification_report_conformal_without_labels():

    probabilities = np.array([
        [0.8, 0.2],
        [0.3, 0.7]
    ])

    prediction_sets = np.array([
        [True, False],
        [False, True]
    ])

    report = ClassificationReport(probabilities)

    with pytest.raises(ValueError):
        report.conformal_prediction_results(prediction_sets)


def test_classification_report_conformal_summary():

    probabilities = np.array([
        [0.8, 0.2],
        [0.3, 0.7]
    ])

    y_true = np.array([0, 1])

    prediction_sets = np.array([
        [True, False],
        [False, True]
    ])

    report = ClassificationReport(probabilities, y_true)

    summary_before = str(report)

    assert "5. Conformal Prediction Metrics" not in summary_before

    report.conformal_prediction_results(prediction_sets)

    summary_after = str(report)

    assert "5. Conformal Prediction Metrics" in summary_after
    assert "Empirical Coverage" in summary_after


def test_classification_report_stores_prediction_sets():

    probabilities = np.array([
        [0.8, 0.1, 0.1],
        [0.2, 0.7, 0.1],
        [0.1, 0.2, 0.7]
    ])

    y_true = np.array([0, 1, 2])

    prediction_sets = np.array([
        [True, False, False],
        [True, True, False],
        [False, False, True]
    ], dtype=bool)

    report = ClassificationReport(probabilities, y_true)
    report.conformal_prediction_results(prediction_sets)

    assert np.array_equal(
        report.conformal_prediction_sets,
        prediction_sets
    )

    assert report.conformal_prediction_sets is not prediction_sets


def test_classification_report_conformal_plot_methods():

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    probabilities = np.array([
        [0.8, 0.1, 0.1],
        [0.2, 0.7, 0.1],
        [0.1, 0.2, 0.7],
        [0.3, 0.6, 0.1]
    ])

    y_true = np.array([0, 1, 2, 1])

    prediction_sets = np.array([
        [True, False, False],
        [True, True, False],
        [False, False, True],
        [False, False, True]
    ], dtype=bool)

    report = ClassificationReport(
        probabilities,
        y_true,
        class_names=["A", "B", "C"]
    )

    report.conformal_prediction_results(prediction_sets)

    fig1, ax1 = report.plot_prediction_set_size_distribution()
    assert fig1 is not None
    assert len(ax1.patches) == 4
    plt.close(fig1)

    fig2, ax2 = report.plot_classwise_coverage()
    assert fig2 is not None
    assert len(ax2.patches) == 3
    plt.close(fig2)


def test_classification_report_conformal_plots_before_evaluation():

    probabilities = np.array([
        [0.8, 0.2],
        [0.3, 0.7]
    ])

    report = ClassificationReport(
        probabilities,
        y_true=np.array([0, 1])
    )

    with pytest.raises(ValueError):
        report.plot_prediction_set_size_distribution()

    with pytest.raises(ValueError):
        report.plot_classwise_coverage()




def test_classification_report_repeated_conformal_evaluation():
    probabilities = np.array([
        [0.8, 0.2],
        [0.3, 0.7],
        [0.6, 0.4]
    ])

    y_true = np.array([0, 1, 0])

    report = ClassificationReport(probabilities, y_true)

    first_sets = np.array([
        [True, False],
        [False, True],
        [True, True]
    ])

    second_sets = np.array([
        [True, True],
        [False, True],
        [False, True]
    ])

    report.conformal_prediction_results(first_sets)
    report.conformal_prediction_results(second_sets)

    assert np.array_equal(
        report.conformal_prediction_sets,
        second_sets
    )

    assert report.conformal_metrics["Empirical Coverage"] == pytest.approx(
        2 / 3
    )


def test_classification_report_failed_evaluation_preserves_previous_results():
    probabilities = np.array([
        [0.8, 0.2],
        [0.3, 0.7],
        [0.6, 0.4]
    ])

    y_true = np.array([0, 1, 0])

    report = ClassificationReport(probabilities, y_true)

    valid_sets = np.array([
        [True, False],
        [False, True],
        [True, True]
    ])

    report.conformal_prediction_results(valid_sets)

    previous_metrics = report.conformal_metrics.copy()
    previous_sets = report.conformal_prediction_sets.copy()

    invalid_sets = np.array([
        [True, False],
        [False, True]
    ])

    with pytest.raises(ValueError):
        report.conformal_prediction_results(invalid_sets)

    assert report.conformal_metrics.equals(previous_metrics)

    assert np.array_equal(
        report.conformal_prediction_sets,
        previous_sets
    )
