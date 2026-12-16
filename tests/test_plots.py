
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
