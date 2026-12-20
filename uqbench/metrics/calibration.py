
import numpy as np

from .entropy import _validate_probabilities
from .scoring import _validate_labels


def calibration_errors(probabilities, y_true, n_bins=15):

    P = _validate_probabilities(probabilities)

    y = _validate_labels(
        y_true, P.shape[0], P.shape[1]
    )

    if not isinstance(n_bins, (int, np.integer)) or n_bins < 1:
        raise ValueError("n_bins must be a positive integer.")

    confidence = np.max(P, axis=1)
    predictions = np.argmax(P, axis=1)
    correctness = (predictions == y).astype(float)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)

    ece = 0.0
    mce = 0.0

    bin_results = []

    for i in range(n_bins):

        lower = bin_edges[i]
        upper = bin_edges[i + 1]

        if i == n_bins - 1:
            mask = (confidence >= lower) & (confidence <= upper)
        else:
            mask = (confidence >= lower) & (confidence < upper)

        count = np.sum(mask)

        if count == 0:
            continue

        bin_accuracy = np.mean(correctness[mask])
        bin_confidence = np.mean(confidence[mask])

        gap = abs(bin_accuracy - bin_confidence)

        ece += (count / len(y)) * gap
        mce = max(mce, gap)

        bin_results.append({
            "bin_lower": lower,
            "bin_upper": upper,
            "count": count,
            "accuracy": bin_accuracy,
            "confidence": bin_confidence,
            "calibration_gap": gap
        })

    return {
        "ECE": ece,
        "MCE": mce,
        "bin_results": bin_results
    }



def adaptive_calibration_error(probabilities, y_true, n_bins=15):
    """
    Calculate Adaptive Expected Calibration Error (Adaptive ECE).

    Samples are sorted by their maximum predicted probability and
    divided into approximately equal-sized bins.

    Parameters
    ----------
    probabilities : array-like of shape (n_samples, n_classes)
        Predicted class probabilities.

    y_true : array-like of shape (n_samples,)
        Ground-truth class labels.

    n_bins : int, default=15
        Maximum number of approximately equal-frequency bins.

    Returns
    -------
    dict
        Adaptive ECE and bin-level calibration statistics.
    """

    P = _validate_probabilities(probabilities)

    y = _validate_labels(
        y_true, P.shape[0], P.shape[1]
    )

    if not isinstance(n_bins, (int, np.integer)) or isinstance(n_bins, (bool, np.bool_)) or n_bins < 1:
        raise ValueError("n_bins must be a positive integer.")

    confidence = np.max(P, axis=1)
    predictions = np.argmax(P, axis=1)
    correctness = (predictions == y).astype(float)

    # Sort samples according to confidence
    sorted_indices = np.argsort(confidence, kind="stable")

    confidence_sorted = confidence[sorted_indices]
    correctness_sorted = correctness[sorted_indices]

    # Split into approximately equal-frequency bins
    bins = np.array_split(
        np.arange(len(y)),
        min(n_bins, len(y))
    )

    adaptive_ece = 0.0
    bin_results = []

    for i, indices in enumerate(bins):

        if len(indices) == 0:
            continue

        bin_accuracy = np.mean(correctness_sorted[indices])
        bin_confidence = np.mean(confidence_sorted[indices])

        gap = abs(bin_accuracy - bin_confidence)

        weight = len(indices) / len(y)

        adaptive_ece += weight * gap

        bin_results.append({
            "bin": i + 1,
            "count": len(indices),
            "accuracy": bin_accuracy,
            "confidence": bin_confidence,
            "calibration_gap": gap
        })

    return {
        "Adaptive_ECE": adaptive_ece,
        "bin_results": bin_results
    }

def classwise_calibration_error(probabilities, y_true, n_bins=15):
    """
    Calculate Classwise Expected Calibration Error (Classwise ECE).

    Uses a one-vs-rest approach to evaluate calibration separately
    for each class. The overall Classwise ECE is the macro-average
    of the individual class ECE values.

    Parameters
    ----------
    probabilities : array-like of shape (n_samples, n_classes)
        Predicted class probabilities.

    y_true : array-like of shape (n_samples,)
        Ground-truth class labels.

    n_bins : int, default=15
        Number of fixed-width probability bins.

    Returns
    -------
    dict
        Overall Classwise ECE and per-class calibration statistics.
    """

    P = _validate_probabilities(probabilities)

    y = _validate_labels(
        y_true, P.shape[0], P.shape[1]
    )

    if (not isinstance(n_bins, (int, np.integer))
            or isinstance(n_bins, (bool, np.bool_))
            or n_bins < 1):
        raise ValueError("n_bins must be a positive integer.")

    n_classes = P.shape[1]

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)

    class_ece_values = []
    class_results = []

    for c in range(n_classes):

        class_confidence = P[:, c]
        class_correctness = (y == c).astype(float)

        class_ece = 0.0
        bin_results = []

        for i in range(n_bins):

            lower = bin_edges[i]
            upper = bin_edges[i + 1]

            if i == n_bins - 1:
                mask = (
                    (class_confidence >= lower)
                    & (class_confidence <= upper)
                )
            else:
                mask = (
                    (class_confidence >= lower)
                    & (class_confidence < upper)
                )

            count = np.sum(mask)

            if count == 0:
                continue

            bin_accuracy = np.mean(class_correctness[mask])
            bin_confidence = np.mean(class_confidence[mask])

            gap = abs(bin_accuracy - bin_confidence)

            class_ece += (count / len(y)) * gap

            bin_results.append({
                "bin_lower": lower,
                "bin_upper": upper,
                "count": int(count),
                "accuracy": bin_accuracy,
                "confidence": bin_confidence,
                "calibration_gap": gap
            })

        class_ece_values.append(class_ece)

        class_results.append({
            "class": c,
            "Classwise_ECE": class_ece,
            "bin_results": bin_results
        })

    return {
        "Classwise_ECE": float(np.mean(class_ece_values)),
        "class_ece_values": class_ece_values,
        "class_results": class_results
    }

def rms_calibration_error(probabilities, y_true, n_bins=15):
    """
    Calculate Root Mean Squared Calibration Error (RMSCE).

    Uses fixed-width confidence bins and computes the weighted
    root mean square of the bin-level calibration gaps.

    Parameters
    ----------
    probabilities : array-like of shape (n_samples, n_classes)
        Predicted class probabilities.

    y_true : array-like of shape (n_samples,)
        Ground-truth class labels.

    n_bins : int, default=15
        Number of fixed-width confidence bins.

    Returns
    -------
    dict
        RMSCE and bin-level calibration statistics.
    """

    results = calibration_errors(
        probabilities, y_true, n_bins=n_bins
    )

    bin_results = results["bin_results"]
    n_samples = len(y_true)

    squared_error = sum(
        (item["count"] / n_samples)
        * (item["calibration_gap"] ** 2)
        for item in bin_results
    )

    rmsce = float(np.sqrt(squared_error))

    return {
        "RMSCE": rmsce,
        "bin_results": bin_results
    }
def thresholded_adaptive_calibration_error(
    probabilities,
    y_true,
    n_bins=15,
    threshold=0.01
):
    """
    Calculate Thresholded Adaptive Calibration Error (TACE).

    Uses a one-vs-rest approach for each class. Probabilities below
    the threshold are excluded. Remaining probabilities are sorted
    and divided into approximately equal-frequency bins.

    TACE is calculated by averaging the calibration gaps across
    non-empty bins for each class, followed by a macro-average
    across classes containing retained probabilities.

    Parameters
    ----------
    probabilities : array-like of shape (n_samples, n_classes)
        Predicted class probabilities.

    y_true : array-like of shape (n_samples,)
        Ground-truth class labels.

    n_bins : int, default=15
        Maximum number of adaptive bins per class.

    threshold : float, default=0.01
        Minimum class probability retained for calibration.

    Returns
    -------
    dict
        TACE value and per-class calibration statistics.
    """

    P = _validate_probabilities(probabilities)

    y = _validate_labels(
        y_true, P.shape[0], P.shape[1]
    )

    if (
        not isinstance(n_bins, (int, np.integer))
        or isinstance(n_bins, (bool, np.bool_))
        or n_bins < 1
    ):
        raise ValueError("n_bins must be a positive integer.")

    if (
        not isinstance(threshold, (int, float, np.integer, np.floating))
        or isinstance(threshold, (bool, np.bool_))
        or not np.isfinite(threshold)
        or not 0 <= threshold <= 1
    ):
        raise ValueError("threshold must be between 0 and 1.")

    n_classes = P.shape[1]

    class_results = []
    class_tace_values = []

    for c in range(n_classes):

        class_probabilities = P[:, c]
        class_correctness = (y == c).astype(float)

        # Retain probabilities above the threshold
        mask = class_probabilities >= threshold

        retained_probabilities = class_probabilities[mask]
        retained_correctness = class_correctness[mask]

        bin_results = []

        if len(retained_probabilities) == 0:
            class_results.append({
                "class": c,
                "TACE": None,
                "retained_samples": 0,
                "bin_results": bin_results
            })
            continue

        # Sort retained probabilities
        sorted_indices = np.argsort(
            retained_probabilities,
            kind="stable"
        )

        probabilities_sorted = retained_probabilities[sorted_indices]
        correctness_sorted = retained_correctness[sorted_indices]

        # Divide into approximately equal-frequency bins
        bins = np.array_split(
            np.arange(len(probabilities_sorted)),
            min(n_bins, len(probabilities_sorted))
        )

        gaps = []

        for i, indices in enumerate(bins):

            bin_confidence = np.mean(
                probabilities_sorted[indices]
            )

            bin_accuracy = np.mean(
                correctness_sorted[indices]
            )

            gap = abs(bin_accuracy - bin_confidence)
            gaps.append(gap)

            bin_results.append({
                "bin": i + 1,
                "count": len(indices),
                "accuracy": bin_accuracy,
                "confidence": bin_confidence,
                "calibration_gap": gap
            })

        class_tace = float(np.mean(gaps))
        class_tace_values.append(class_tace)

        class_results.append({
            "class": c,
            "TACE": class_tace,
            "retained_samples": len(retained_probabilities),
            "bin_results": bin_results
        })

    # Macro-average across classes with retained probabilities
    tace = (
        float(np.mean(class_tace_values))
        if class_tace_values else 0.0
    )

    return {
        "TACE": tace,
        "class_tace_values": class_tace_values,
        "class_results": class_results,
        "threshold": float(threshold),
        "n_bins": n_bins
    }