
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
