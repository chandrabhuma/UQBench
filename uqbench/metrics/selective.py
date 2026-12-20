import numpy as np
from scipy.integrate import trapezoid

from .entropy import _validate_probabilities
from .scoring import _validate_labels

def selective_prediction_metrics(probabilities, y_true, threshold=0.5):
    """
    Calculate coverage and selective risk using confidence-based
    selective prediction.

    Predictions are accepted when their maximum class probability
    is greater than or equal to the specified threshold.

    Parameters
    ----------
    probabilities : array-like of shape (n_samples, n_classes)
        Predicted class probabilities.

    y_true : array-like of shape (n_samples,)
        Ground-truth class labels.

    threshold : float, default=0.5
        Minimum confidence required to accept a prediction.
        Must be between 0 and 1.

    Returns
    -------
    dict
        Coverage, selective risk, accepted/rejected counts,
        threshold and accepted sample mask.
    """

    # Validate probabilities and labels
    P = _validate_probabilities(probabilities)

    y = _validate_labels(
        y_true, P.shape[0], P.shape[1]
    )

    # Validate threshold
    if (
        not isinstance(threshold, (int, float, np.integer, np.floating))
        or isinstance(threshold, (bool, np.bool_))
        or not np.isfinite(threshold)
        or not 0.0 <= threshold <= 1.0
    ):
        raise ValueError("threshold must be a finite number between 0 and 1.")

    # Predicted class and confidence
    predictions = np.argmax(P, axis=1)
    confidence = np.max(P, axis=1)

    # Accept predictions meeting the confidence threshold
    accepted_mask = confidence >= threshold

    accepted_count = int(np.sum(accepted_mask))
    rejected_count = int(len(y) - accepted_count)

    # Coverage
    coverage = accepted_count / len(y)

    # Selective risk
    if accepted_count > 0:
        errors = predictions[accepted_mask] != y[accepted_mask]
        selective_risk = float(np.mean(errors))
    else:
        selective_risk = float("nan")

    return {
        "coverage": float(coverage),
        "selective_risk": selective_risk,
        "accepted_count": accepted_count,
        "rejected_count": rejected_count,
        "threshold": float(threshold),
        "accepted_mask": accepted_mask
    }

def risk_coverage_curve(probabilities, y_true):
    """
    Calculate the risk-coverage curve using confidence-based ranking.

    Samples are sorted by descending maximum predicted probability.
    Samples with identical confidence values are accepted together.

    Returns
    -------
    dict
        coverage : numpy.ndarray
            Coverage values, starting at zero.

        risk : numpy.ndarray
            Selective risk at each coverage level.

        thresholds : numpy.ndarray
            Confidence thresholds corresponding to each point.
    """

    P = _validate_probabilities(probabilities)

    y = _validate_labels(
        y_true, P.shape[0], P.shape[1]
    )

    predictions = np.argmax(P, axis=1)
    confidence = np.max(P, axis=1)
    errors = (predictions != y).astype(int)

    # Sort samples by descending confidence
    sorted_indices = np.argsort(-confidence, kind="stable")

    confidence_sorted = confidence[sorted_indices]
    errors_sorted = errors[sorted_indices]

    # Identify boundaries of distinct confidence groups
    group_ends = np.r_[
        np.flatnonzero(
            confidence_sorted[:-1] != confidence_sorted[1:]
        ),
        len(y) - 1
    ]

    cumulative_errors = np.cumsum(errors_sorted)

    accepted_counts = group_ends + 1
    accepted_errors = cumulative_errors[group_ends]

    coverage = accepted_counts / len(y)
    risk = accepted_errors / accepted_counts

    # Include the origin
    coverage = np.insert(coverage, 0, 0.0)
    risk = np.insert(risk, 0, 0.0)

    thresholds = confidence_sorted[group_ends]

    return {
        "coverage": coverage,
        "risk": risk,
        "thresholds": thresholds
    }

def area_under_risk_coverage_curve(probabilities, y_true):
    """
    Calculate Area Under the Risk-Coverage Curve (AURC).

    Uses trapezoidal integration over the grouped risk-coverage
    curve, including the origin.

    Returns
    -------
    float
        Area under the risk-coverage curve.
    """

    curve = risk_coverage_curve(probabilities, y_true)

    aurc = trapezoid(
        curve["risk"],
        curve["coverage"]
    )

    return float(aurc)
def excess_area_under_risk_coverage_curve(probabilities, y_true):
    """
    Calculate Excess Area Under the Risk-Coverage Curve (E-AURC).

    E-AURC is the difference between the model's AURC and the
    optimal AURC obtained by ranking correctly classified samples
    before incorrectly classified samples.

    The optimal baseline uses the same trapezoidal integration
    and grouped-coverage convention as risk_coverage_curve().

    Parameters
    ----------
    probabilities : array-like of shape (n_samples, n_classes)
        Predicted class probabilities.

    y_true : array-like of shape (n_samples,)
        Ground-truth class labels.

    Returns
    -------
    float
        Excess area under the risk-coverage curve.
    """

    P = _validate_probabilities(probabilities)

    y = _validate_labels(
        y_true, P.shape[0], P.shape[1]
    )

    predictions = np.argmax(P, axis=1)
    errors = (predictions != y).astype(int)

    # Model AURC
    model_aurc = area_under_risk_coverage_curve(P, y)

    # Optimal ranking: correct predictions first, errors last
    sorted_errors = np.sort(errors, kind="stable")

    cumulative_errors = np.cumsum(sorted_errors)

    accepted_counts = np.arange(1, len(y) + 1)

    coverage = accepted_counts / len(y)
    risk = cumulative_errors / accepted_counts

    # Group identical risk values to use the same integration
    # convention as the confidence-grouped model risk-coverage curve.
    group_ends = np.r_[
        np.flatnonzero(risk[:-1] != risk[1:]),
        len(y) - 1
    ]

    optimal_coverage = coverage[group_ends]
    optimal_risk = risk[group_ends]

    optimal_coverage = np.insert(
        optimal_coverage, 0, 0.0
    )
    optimal_risk = np.insert(
        optimal_risk, 0, 0.0
    )

    optimal_aurc = trapezoid(
        optimal_risk,
        optimal_coverage
    )

    excess_aurc = model_aurc - optimal_aurc

    # Avoid tiny negative floating-point errors
    return float(max(0.0, excess_aurc))