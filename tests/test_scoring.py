
import numpy as np
import pytest

from uqbench.metrics.scoring import (
    multiclass_brier_score,
    negative_log_likelihood
)


def test_brier_score_perfect_prediction():
    P = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0]
    ])
    y = np.array([0, 1])

    result = multiclass_brier_score(P, y)

    assert np.isclose(result, 0.0)


def test_brier_score_known_value():
    P = np.array([[0.8, 0.1, 0.1]])
    y = np.array([0])

    result = multiclass_brier_score(P, y)

    assert np.isclose(result, 0.06)


def test_nll_perfect_prediction():
    P = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0]
    ])
    y = np.array([0, 1])

    result = negative_log_likelihood(P, y)

    assert np.isclose(result, 0.0, atol=1e-12)


def test_nll_known_value():
    P = np.array([[0.8, 0.1, 0.1]])
    y = np.array([0])

    result = negative_log_likelihood(P, y)

    assert np.isclose(result, -np.log(0.8))


def test_nll_zero_probability_is_finite():
    P = np.array([[0.0, 1.0, 0.0]])
    y = np.array([0])

    result = negative_log_likelihood(P, y)

    assert np.isfinite(result)
    assert np.isclose(result, -np.log(1e-15))


def test_invalid_label_length():
    P = np.array([[0.8, 0.2], [0.3, 0.7]])
    y = np.array([0])

    with pytest.raises(ValueError):
        multiclass_brier_score(P, y)


def test_invalid_label_range():
    P = np.array([[0.8, 0.2]])
    y = np.array([2])

    with pytest.raises(ValueError):
        negative_log_likelihood(P, y)


def test_non_integer_labels():
    P = np.array([[0.8, 0.2]])
    y = np.array([0.5])

    with pytest.raises(ValueError):
        multiclass_brier_score(P, y)
