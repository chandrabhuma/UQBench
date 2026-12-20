
import numpy as np
import matplotlib
matplotlib.use("Agg")

from uqbench import classification_report


def test_reliability_diagram():
    P = np.array([
        [0.9, 0.1],
        [0.8, 0.2],
        [0.3, 0.7],
        [0.2, 0.8]
    ])
    y = np.array([0, 0, 1, 1])

    report = classification_report(P, y)

    fig, ax = report.plot_reliability_diagram()

    assert fig is not None
    assert ax is not None

    import matplotlib.pyplot as plt
    plt.close(fig)


def test_confidence_distribution():
    P = np.array([
        [0.9, 0.1],
        [0.8, 0.2],
        [0.3, 0.7],
        [0.2, 0.8]
    ])

    report = classification_report(P)

    fig, ax = report.plot_confidence_distribution()

    assert fig is not None
    assert ax is not None

    import matplotlib.pyplot as plt
    plt.close(fig)


def test_uncertainty_distribution():
    P = np.array([
        [0.9, 0.1],
        [0.8, 0.2],
        [0.3, 0.7],
        [0.2, 0.8]
    ])

    report = classification_report(P)

    fig, axes, uncertainty = report.plot_uncertainty_distribution()

    assert fig is not None
    assert axes.size == 4
    assert len(uncertainty) == 4

    import matplotlib.pyplot as plt
    plt.close(fig)


def test_reliability_diagram_requires_labels():
    P = np.array([
        [0.9, 0.1],
        [0.2, 0.8]
    ])

    report = classification_report(P)

    try:
        report.plot_reliability_diagram()
        assert False, "Expected ValueError"
    except ValueError:
        pass


# UQBench v0.4.0 — Automatic Class Label Tests

def test_classwise_plot_auto_labels_short_names():
    P = np.array([
        [0.9, 0.1],
        [0.2, 0.8],
        [0.8, 0.2],
        [0.1, 0.9]
    ])
    y = np.array([0, 1, 0, 1])

    report = classification_report(
        P, y, class_names=["Fibres", "Particles"]
    )

    fig, ax = report.plot_classwise_calibration()

    labels = [tick.get_text() for tick in ax.get_xticklabels()]
    assert labels == ["Fibres", "Particles"]

    import matplotlib.pyplot as plt
    plt.close(fig)


def test_classwise_plot_auto_wraps_long_names():
    P = np.array([
        [0.9, 0.1],
        [0.2, 0.8],
        [0.8, 0.2],
        [0.1, 0.9]
    ])
    y = np.array([0, 1, 0, 1])

    names = [
        "Long scientific material classification name",
        "Another very lengthy material category name"
    ]

    report = classification_report(P, y, class_names=names)

    fig, ax = report.plot_classwise_calibration()

    labels = [tick.get_text() for tick in ax.get_xticklabels()]
    assert any("\n" in label for label in labels)

    import matplotlib.pyplot as plt
    plt.close(fig)


def test_classwise_plot_index_labels():
    P = np.array([
        [0.9, 0.1],
        [0.2, 0.8],
        [0.8, 0.2],
        [0.1, 0.9]
    ])
    y = np.array([0, 1, 0, 1])

    report = classification_report(
        P, y, class_names=["Fibres", "Particles"]
    )

    fig, ax = report.plot_classwise_calibration(
        label_style="index"
    )

    labels = [tick.get_text() for tick in ax.get_xticklabels()]
    assert labels == ["Class 0", "Class 1"]

    import matplotlib.pyplot as plt
    plt.close(fig)
