
import numpy as np
import matplotlib.pyplot as plt


def plot_reliability_diagram(
    calibration_table,
    title="Reliability Diagram",
    figsize=(8, 7),
    save_path=None,
    show_counts=True
):

    required_columns = [
        "confidence", "accuracy", "count"
    ]

    for column in required_columns:
        if column not in calibration_table.columns:
            raise ValueError(
                f"Calibration table must contain '{column}'."
            )

    if calibration_table.empty:
        raise ValueError("Calibration table is empty.")

    confidence = calibration_table["confidence"].to_numpy()
    accuracy = calibration_table["accuracy"].to_numpy()
    counts = calibration_table["count"].to_numpy()

    if np.any(counts <= 0):
        raise ValueError("Bin counts must be positive.")

    # Scale marker sizes according to bin sample counts
    max_count = np.max(counts)

    marker_sizes = 50 + 200 * (counts / max_count)

    fig, ax = plt.subplots(figsize=figsize)

    # Perfect calibration reference
    ax.plot(
        [0, 1], [0, 1],
        linestyle="--",
        color="black",
        linewidth=1.5,
        label="Perfect calibration"
    )

    # Calibration curve
    ax.plot(
        confidence,
        accuracy,
        color="tab:blue",
        linewidth=2,
        alpha=0.8,
        label="Model calibration"
    )

    # Variable-size markers
    scatter = ax.scatter(
        confidence,
        accuracy,
        s=marker_sizes,
        color="tab:blue",
        edgecolor="black",
        linewidth=0.8,
        alpha=0.8,
        zorder=3
    )

    # Annotate sample counts
    if show_counts:
        for x, y, n in zip(confidence, accuracy, counts):

            ax.annotate(
                f"n={n}",
                (x, y),
                xytext=(0, 11),
                textcoords="offset points",
                ha="center",
                fontsize=9
            )

    # Axes and formatting
    ax.set_xlabel(
        "Mean Predicted Confidence",
        fontsize=12
    )

    ax.set_ylabel(
        "Observed Accuracy",
        fontsize=12
    )

    ax.set_title(
        title,
        fontsize=14,
        fontweight="bold"
    )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    ax.set_xticks(np.linspace(0, 1, 6))
    ax.set_yticks(np.linspace(0, 1, 6))

    ax.grid(alpha=0.25)

    ax.legend(loc="upper left")

    # Marker-size explanation
    legend_sizes = [
        max(1, int(max_count * 0.25)),
        max(1, int(max_count * 0.60)),
        int(max_count)
    ]

    legend_sizes = sorted(set(legend_sizes))

    handles = [
        ax.scatter(
            [], [],
            s=50 + 200 * (n / max_count),
            color="tab:blue",
            edgecolor="black",
            alpha=0.8,
            label=f"{n} samples"
        )
        for n in legend_sizes
    ]

    ax.legend(
        handles=handles,
        title="Bin sample count",
        loc="lower right",
        frameon=True
    )

    # Restore calibration legend
    from matplotlib.lines import Line2D

    calibration_handles = [
        Line2D(
            [0], [0],
            color="black",
            linestyle="--",
            label="Perfect calibration"
        ),
        Line2D(
            [0], [0],
            color="tab:blue",
            linewidth=2,
            marker="o",
            label="Model calibration"
        )
    ]

    ax.add_artist(
        ax.legend(handles=calibration_handles, loc="upper left")
    )

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(
            save_path,
            dpi=300,
            bbox_inches="tight"
        )

    plt.show()

    return fig, ax

def plot_confidence_distribution(
    probabilities,
    title="Prediction Confidence Distribution",
    figsize=(8, 5),
    bins=15,
    save_path=None,
    show_mean=True
):
    import numpy as np
    import matplotlib.pyplot as plt

    from uqbench.metrics.entropy import _validate_probabilities

    P = _validate_probabilities(probabilities)

    if not isinstance(bins, (int, np.integer)) or isinstance(bins, bool) or bins < 1:
        raise ValueError("bins must be a positive integer.")

    confidence = np.max(P, axis=1)
    mean_confidence = np.mean(confidence)

    fig, ax = plt.subplots(figsize=figsize)

    ax.hist(
        confidence,
        bins=np.linspace(0, 1, bins + 1),
        edgecolor="black",
        alpha=0.8
    )

    if show_mean:
        ax.axvline(
            mean_confidence,
            linestyle="--",
            linewidth=2,
            color="red",
            label=f"Mean confidence = {mean_confidence:.3f}"
        )
        ax.legend()

    ax.set_xlabel("Maximum Predicted Probability", fontsize=12)
    ax.set_ylabel("Number of Samples", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")

    ax.set_xlim(0, 1)
    ax.set_xticks(np.linspace(0, 1, 6))
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()

    return fig, ax

def plot_uncertainty_distribution(
    probabilities,
    title="Uncertainty Distribution",
    figsize=(12, 9),
    bins=15,
    save_path=None
):
    import numpy as np
    import matplotlib.pyplot as plt

    from uqbench.metrics.entropy import (
        _validate_probabilities,
        predictive_entropy,
        normalized_entropy
    )

    from uqbench.metrics.confidence import (
        variation_ratio,
        gini_uncertainty
    )

    P = _validate_probabilities(probabilities)

    if not isinstance(bins, (int, np.integer)) or isinstance(bins, bool) or bins < 1:
        raise ValueError("bins must be a positive integer.")

    # Calculate uncertainty metrics
    uncertainty = {
        "Predictive Entropy": predictive_entropy(P),
        "Normalized Entropy": normalized_entropy(P),
        "Variation Ratio": variation_ratio(P),
        "Gini Uncertainty": gini_uncertainty(P)
    }

    # Create 2 x 2 subplot layout
    fig, axes = plt.subplots(2, 2, figsize=figsize)

    axes = axes.flatten()

    for ax, (metric_name, values) in zip(
        axes, uncertainty.items()
    ):

        # Appropriate histogram range
        if metric_name == "Predictive Entropy":
            hist_range = (0, np.log(P.shape[1]))
        else:
            hist_range = (0, 1)

        ax.hist(
            values,
            bins=bins,
            range=hist_range,
            edgecolor="black",
            alpha=0.8
        )

        # Mean uncertainty reference
        mean_value = np.mean(values)

        ax.axvline(
            mean_value,
            color="red",
            linestyle="--",
            linewidth=2,
            label=f"Mean = {mean_value:.3f}"
        )

        ax.set_title(
            metric_name,
            fontsize=13,
            fontweight="bold"
        )

        ax.set_xlabel("Uncertainty Value", fontsize=11)
        ax.set_ylabel("Number of Samples", fontsize=11)

        ax.grid(axis="y", alpha=0.25)
        ax.legend()

        ax.set_xlim(hist_range)

    fig.suptitle(
        title,
        fontsize=16,
        fontweight="bold",
        y=1.02
    )

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(
            save_path,
            dpi=300,
            bbox_inches="tight"
        )

    plt.show()

    return fig, axes, uncertainty



def plot_classwise_ece(
    classwise_table,
    title="Classwise Expected Calibration Error",
    figsize=(8, 5),
    save_path=None,
    class_names=None,
    label_style="auto"
):
    """
    Plot Expected Calibration Error for individual classes.

    Parameters
    ----------
    label_style : str, default="auto"
        "auto"     : Display short names and wrap long names.
        "original" : Display original class names without wrapping.
        "index"    : Display Class 0, Class 1, etc.
    """

    import textwrap

    required_columns = ["class", "Classwise_ECE"]

    for column in required_columns:
        if column not in classwise_table.columns:
            raise ValueError(
                f"Classwise table must contain '{column}'."
            )

    if classwise_table.empty:
        raise ValueError("Classwise calibration table is empty.")

    if label_style not in ("auto", "original", "index"):
        raise ValueError(
            "label_style must be 'auto', 'original', or 'index'."
        )

    ece_values = classwise_table["Classwise_ECE"].to_numpy(
        dtype=float
    )

    if not np.all(np.isfinite(ece_values)):
        raise ValueError("ECE values must be finite.")

    if np.any((ece_values < 0) | (ece_values > 1)):
        raise ValueError("ECE values must be between 0 and 1.")

    if class_names is not None:
        if len(class_names) != len(classwise_table):
            raise ValueError(
                "class_names length must match the number of classes."
            )
        original_labels = [str(name) for name in class_names]
    else:
        original_labels = [
            f"Class {c}"
            for c in classwise_table["class"]
        ]

    if label_style == "index":
        labels = [
            f"Class {c}"
            for c in classwise_table["class"]
        ]

    elif label_style == "original":
        labels = original_labels

    else:
        labels = [
            textwrap.fill(label, width=14)
            if len(label) > 14 else label
            for label in original_labels
        ]

    fig, ax = plt.subplots(figsize=figsize)

    bars = ax.bar(
        labels,
        ece_values,
        edgecolor="black",
        alpha=0.8
    )

    for bar, value in zip(bars, ece_values):
        ax.annotate(
            f"{value:.4f}",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            fontsize=10
        )

    ax.set_xlabel("Class", fontsize=12)
    ax.set_ylabel("Expected Calibration Error", fontsize=12)

    ax.set_title(
        title,
        fontsize=14,
        fontweight="bold"
    )

    if len(labels) >= 8:
        plt.setp(
            ax.get_xticklabels(),
            rotation=30,
            ha="right"
        )

    ax.set_ylim(0, max(0.1, np.max(ece_values) * 1.2))
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(
            save_path,
            dpi=300,
            bbox_inches="tight"
        )

    plt.show()

    return fig, ax

def plot_risk_coverage_curve(
    risk_coverage_table,
    aurc=None,
    title="Risk-Coverage Curve",
    figsize=(8, 6),
    save_path=None
):
    """
    Plot the risk-coverage curve.

    Parameters
    ----------
    risk_coverage_table : pandas.DataFrame
        Must contain Coverage and Risk columns.
    aurc : float, optional
        Area Under the Risk-Coverage Curve.
    title : str
        Plot title.
    figsize : tuple
        Figure dimensions.
    save_path : str, optional
        File path to save the figure.

    Returns
    -------
    fig, ax
    """
    required_columns = ["Coverage", "Risk"]

    for column in required_columns:
        if column not in risk_coverage_table.columns:
            raise ValueError(
                f"Risk-coverage table must contain '{column}'."
            )

    if risk_coverage_table.empty:
        raise ValueError("Risk-coverage table is empty.")

    coverage = risk_coverage_table["Coverage"].to_numpy(dtype=float)
    risk = risk_coverage_table["Risk"].to_numpy(dtype=float)

    if not np.all(np.isfinite(coverage)) or not np.all(np.isfinite(risk)):
        raise ValueError("Coverage and risk values must be finite.")

    if np.any((coverage < 0) | (coverage > 1)):
        raise ValueError("Coverage values must be between 0 and 1.")

    if np.any((risk < 0) | (risk > 1)):
        raise ValueError("Risk values must be between 0 and 1.")

    fig, ax = plt.subplots(figsize=figsize)

    ax.plot(
        coverage,
        risk,
        marker="o",
        linewidth=2,
        markersize=7,
        color="tab:blue",
        label="Risk-coverage curve"
    )

    ax.fill_between(
        coverage,
        risk,
        alpha=0.15,
        color="tab:blue"
    )

    ax.set_xlabel("Coverage", fontsize=12)
    ax.set_ylabel("Selective Risk", fontsize=12)

    if aurc is not None:
        ax.set_title(
            f"{title}\nAURC = {aurc:.4f}",
            fontsize=14,
            fontweight="bold"
        )
    else:
        ax.set_title(title, fontsize=14, fontweight="bold")

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    ax.set_xticks(np.linspace(0, 1, 6))
    ax.set_yticks(np.linspace(0, 1, 6))

    ax.grid(alpha=0.25)
    ax.legend(loc="best")

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(
            save_path,
            dpi=300,
            bbox_inches="tight"
        )

    plt.show()

    return fig, ax
