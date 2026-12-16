
import numpy as np
import pytest

from uqbench.metrics.confidence import (
    maximum_probability,
    prediction_margin,
    variation_ratio,
    gini_uncertainty
)


def test_maximum_probability():
    P = np.array([
        [0.8, 0.1, 0.1],
        [0.2, 0.5, 0.3]
    ])

    result = maximum_probability(P)

    assert np.allclose(result, [0.8, 0.5])


def test_prediction_margin():
    P = np.array([
        [0.8, 0.1, 0.1],
        [0.2, 0.5, 0.3]
    ])

    result = prediction_margin(P)

    assert np.allclose(result, [0.7, 0.2])


def test_variation_ratio():
    P = np.array([
        [1.0, 0.0, 0.0],
        [1/3, 1/3, 1/3],
        [0.8, 0.1, 0.1]
    ])

    result = variation_ratio(P)

    assert np.allclose(result, [0.0, 2/3, 0.2])


def test_gini_uncertainty():
    P = np.array([
        [1.0, 0.0, 0.0],
        [1/3, 1/3, 1/3],
        [0.8, 0.1, 0.1]
    ])

    result = gini_uncertainty(P)

    assert np.allclose(result, [0.0, 2/3, 0.34])


def test_confidence_output_shape():
    P = np.array([
        [0.7, 0.2, 0.1],
        [0.1, 0.3, 0.6]
    ])

    assert maximum_probability(P).shape == (2,)
    assert prediction_margin(P).shape == (2,)
    assert variation_ratio(P).shape == (2,)
    assert gini_uncertainty(P).shape == (2,)


@pytest.mark.parametrize("P", [
    np.array([[0.5, 0.3]]),
    np.array([[0.5, -0.5, 1.0]]),
    np.array([[np.nan, 0.5, 0.5]])
])
def test_invalid_probabilities(P):
    with pytest.raises(ValueError):
        maximum_probability(P)
