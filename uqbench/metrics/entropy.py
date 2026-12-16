
import numpy as np
from scipy.special import xlogy


def _validate_probabilities(probabilities):
    """
    Validate a multiclass probability matrix.

    Parameters
    ----------
    probabilities : array-like, shape (n_samples, n_classes)

    Returns
    -------
    numpy.ndarray
        Validated probability matrix.
    """

    P = np.asarray(probabilities, dtype=float)

    if P.ndim != 2:
        raise ValueError("Probabilities must be a 2D matrix.")

    if P.shape[0] == 0 or P.shape[1] < 2:
        raise ValueError("Provide at least one sample and two classes.")

    if not np.all(np.isfinite(P)):
        raise ValueError("Probabilities must contain finite values.")

    if np.any(P < 0) or np.any(P > 1):
        raise ValueError("Probabilities must be between 0 and 1.")

    if not np.allclose(P.sum(axis=1), 1.0, atol=1e-6):
        raise ValueError("Each probability row must sum to 1.")

    return P


def predictive_entropy(probabilities):
    """
    Calculate predictive entropy for each sample.

    Uses natural logarithms, so entropy is measured in nats.

    Parameters
    ----------
    probabilities : array-like, shape (n_samples, n_classes)

    Returns
    -------
    numpy.ndarray
        Entropy values for each sample.
    """

    P = _validate_probabilities(probabilities)

    entropy = -np.sum(xlogy(P, P), axis=1)

    return entropy


def normalized_entropy(probabilities):
    """
    Calculate normalized predictive entropy.

    Values range from 0 (minimum uncertainty)
    to 1 (maximum uncertainty).

    Parameters
    ----------
    probabilities : array-like, shape (n_samples, n_classes)

    Returns
    -------
    numpy.ndarray
        Normalized entropy for each sample.
    """

    P = _validate_probabilities(probabilities)

    entropy = predictive_entropy(P)

    max_entropy = np.log(P.shape[1])

    return entropy / max_entropy
