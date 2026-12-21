
import numpy as np
import matplotlib.pyplot as plt

from uqbench.metrics.conformal import conformal_prediction_metrics


def plot_prediction_set_size_distribution(
    prediction_sets,
    title="Prediction Set Size Distribution",
    figsize=(8, 5),
    save_path=None
):
    """Plot the distribution of conformal prediction set sizes."""

    S = np.asarray(prediction_sets)

    if S.ndim != 2:
        raise ValueError("prediction_sets must be a two-dimensional matrix.")

    if S.dtype != np.bool_:
        raise ValueError("prediction_sets must contain Boolean values.")

    if S.shape[0] == 0 or S.shape[1] == 0:
        raise ValueError(
            "prediction_sets must contain at least one sample and one class."
        )

    set_sizes = np.sum(S, axis=1)
    size_counts = np.bincount(set_sizes, minlength=S.shape[1] + 1)
    set_size_labels = np.arange(S.shape[1] + 1)

    fig, ax = plt.subplots(figsize=figsize)

    bars = ax.bar(
        set_size_labels,
        size_counts,
        edgecolor="black",
        alpha=0.8
    )

    for bar, count in zip(bars, size_counts):
        if count > 0:
            ax.annotate(
                str(int(count)),
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                fontsize=10
            )

    ax.set_xlabel("Prediction Set Size", fontsize=12)
    ax.set_ylabel("Number of Samples", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xticks(set_size_labels)
    ax.set_xlim(-0.5, S.shape[1] + 0.5)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()

    return fig, ax


def plot_classwise_coverage(
    prediction_sets,
    y_true,
    class_names=None,
    title="Class-wise Conformal Prediction Coverage",
    figsize=(9, 5),
    save_path=None
):
    """Plot empirical conformal prediction coverage for each class."""

    results = conformal_prediction_metrics(prediction_sets, y_true)

    S = np.asarray(prediction_sets)
    n_classes = S.shape[1]
    classwise_coverage = results["classwise_coverage"]

    if class_names is None:
        labels = [str(i) for i in range(n_classes)]
    else:
        if len(class_names) != n_classes:
            raise ValueError(
                "class_names must contain one name for each class."
            )
        labels = [str(name) for name in class_names]

    coverage_values = np.array(
        [classwise_coverage[i] for i in range(n_classes)],
        dtype=float
    )

    x = np.arange(n_classes)
    valid = np.isfinite(coverage_values)

    fig, ax = plt.subplots(figsize=figsize)

    bars = ax.bar(
        x[valid],
        coverage_values[valid],
        edgecolor="black",
        alpha=0.8
    )

    for bar, value in zip(bars, coverage_values[valid]):
        ax.annotate(
            f"{value:.3f}",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            fontsize=9
        )

    for i in x[~valid]:
        ax.text(
            i, 0.03, "N/A",
            ha="center", va="bottom", fontsize=9
        )

    ax.set_xlabel("Class", fontsize=12)
    ax.set_ylabel("Empirical Coverage", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.08)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()

    return fig, ax
