import numpy as np

from .scoring import _validate_labels


def conformal_prediction_metrics(prediction_sets, y_true):
    """
    Evaluate conformal prediction sets using coverage and set-size metrics.

    Parameters
    ----------
    prediction_sets : array-like of shape (n_samples, n_classes)
        Boolean matrix indicating which classes are included in each
        prediction set. True means the corresponding class is included.

    y_true : array-like of shape (n_samples,)
        Ground-truth class labels as integer class indices.

    Returns
    -------
    dict
        empirical_coverage : float
            Fraction of prediction sets containing the true class.

        average_set_size : float
            Average number of classes in each prediction set.

        singleton_rate : float
            Fraction of prediction sets containing exactly one class.

        empty_set_rate : float
            Fraction of prediction sets containing no classes.

        classwise_coverage : dict
            Coverage calculated separately for each true class.
            Classes absent from y_true receive NaN.
    """

    # Validate prediction sets
    S = np.asarray(prediction_sets)

    if S.ndim != 2:
        raise ValueError(
            "prediction_sets must be a two-dimensional matrix."
        )

    if S.dtype != np.bool_:
        raise ValueError(
            "prediction_sets must contain Boolean values (True/False)."
        )

    if S.shape[0] == 0 or S.shape[1] == 0:
        raise ValueError(
            "prediction_sets must contain at least one sample and one class."
        )

    # Validate ground-truth labels
    y = _validate_labels(
        y_true, S.shape[0], S.shape[1]
    )

    # Check whether each prediction set contains its true class
    covered = S[np.arange(len(y)), y]

    # Set sizes
    set_sizes = np.sum(S, axis=1)

    # Overall metrics
    empirical_coverage = float(np.mean(covered))
    average_set_size = float(np.mean(set_sizes))
    singleton_rate = float(np.mean(set_sizes == 1))
    empty_set_rate = float(np.mean(set_sizes == 0))

    # Class-wise coverage
    classwise_coverage = {}

    for class_index in range(S.shape[1]):
        class_mask = (y == class_index)

        if np.any(class_mask):
            classwise_coverage[class_index] = float(
                np.mean(covered[class_mask])
            )
        else:
            classwise_coverage[class_index] = float("nan")

    return {
        "empirical_coverage": empirical_coverage,
        "average_set_size": average_set_size,
        "singleton_rate": singleton_rate,
        "empty_set_rate": empty_set_rate,
        "classwise_coverage": classwise_coverage
    }
