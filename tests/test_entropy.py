
import numpy as np
import pytest

from uqbench.metrics.entropy import (
    predictive_entropy,
    normalized_entropy
)


def test_entropy_for_certain_prediction():
    P = np.array([[1.0, 0.0, 0.0]])

    result = predictive_entropy(P)

    assert np.allclose(result, [0.0])


def test_entropy_for_uniform_prediction():
    P = np.array([[1/3, 1/3, 1/3]])

    result = predictive_entropy(P)

    assert np.allclose(result, [np.log(3)])


def test_normalized_entropy_for_uniform_prediction():
    P = np.array([[1/3, 1/3, 1/3]])

    result = normalized_entropy(P)

    assert np.allclose(result, [1.0])


def test_entropy_output_shape():
    P = np.array([
        [0.7, 0.2, 0.1],
        [0.1, 0.3, 0.6]
    ])

    result = predictive_entropy(P)

    assert result.shape == (2,)


@pytest.mark.parametrize("P", [
    np.array([0.5, 0.5]),
    np.array([[0.5, 0.3]]),
    np.array([[0.5, -0.5, 1.0]]),
    np.array([[np.nan, 0.5, 0.5]])
])
def test_invalid_probabilities(P):
    with pytest.raises(ValueError):
        predictive_entropy(P)
