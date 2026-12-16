
import numpy as np

from .entropy import _validate_probabilities


def _validate_labels(y_true, n_samples, n_classes):

    y = np.asarray(y_true)

    if y.ndim != 1:
        raise ValueError("y_true must be a one-dimensional array.")

    if len(y) != n_samples:
        raise ValueError("Number of labels must match number of samples.")

    if not np.issubdtype(y.dtype, np.integer):
        raise ValueError("y_true must contain integer class indices.")

    if np.any(y < 0) or np.any(y >= n_classes):
        raise ValueError("Class indices are outside the valid range.")

    return y


def multiclass_brier_score(probabilities, y_true):

    P = _validate_probabilities(probabilities)

    y = _validate_labels(
        y_true, P.shape[0], P.shape[1]
    )

    one_hot = np.eye(P.shape[1])[y]

    return np.mean(np.sum((P - one_hot) ** 2, axis=1))


def negative_log_likelihood(probabilities, y_true, eps=1e-15):

    P = _validate_probabilities(probabilities)

    y = _validate_labels(
        y_true, P.shape[0], P.shape[1]
    )

    true_class_probabilities = P[np.arange(len(y)), y]

    true_class_probabilities = np.clip(
        true_class_probabilities, eps, 1.0
    )

    return -np.mean(np.log(true_class_probabilities))
