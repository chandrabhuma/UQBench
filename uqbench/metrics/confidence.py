
import numpy as np
from .entropy import _validate_probabilities


def maximum_probability(probabilities):
    """
    Calculate the maximum predicted class probability per sample.

    Higher values indicate more concentrated predictions.

    Returns
    -------
    numpy.ndarray
        Maximum probability for each sample.
    """
    P = _validate_probabilities(probabilities)
    return np.max(P, axis=1)


def prediction_margin(probabilities):
    """
    Calculate the difference between the largest and second-largest
    class probabilities.

    Larger margins indicate a clearer preference for the predicted class.

    Returns
    -------
    numpy.ndarray
        Prediction margin for each sample.
    """
    P = _validate_probabilities(probabilities)

    sorted_P = np.sort(P, axis=1)

    return sorted_P[:, -1] - sorted_P[:, -2]


def variation_ratio(probabilities):
    """
    Calculate predictive variation ratio: 1 - maximum probability.

    Higher values indicate greater predictive uncertainty.

    Returns
    -------
    numpy.ndarray
        Variation ratio for each sample.
    """
    P = _validate_probabilities(probabilities)

    return 1.0 - np.max(P, axis=1)


def gini_uncertainty(probabilities):
    """
    Calculate Gini uncertainty for each sample.

    Gini uncertainty = 1 - sum(p_k ** 2)

    Higher values indicate a more distributed probability vector.

    Returns
    -------
    numpy.ndarray
        Gini uncertainty for each sample.
    """
    P = _validate_probabilities(probabilities)

    return 1.0 - np.sum(P ** 2, axis=1)
