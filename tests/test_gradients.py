"""Backpropagation is verified against finite differences.

This is the test that would have caught the two bugs found while building the
network: an output layer that re-applied its activation, and a loss that was
fed probabilities instead of logits.  A wrong gradient still trains, so the
comparison with a numerical gradient is the only cheap proof.
"""

from __future__ import annotations

import numpy as np
import pytest

from src import config
from src.nn import (
    MLP,
    analytic_gradient,
    binary_cross_entropy_with_logits,
    numerical_gradient,
    softmax_cross_entropy_with_logits,
)


def _loss(model: MLP, X: np.ndarray, y: np.ndarray) -> float:
    return binary_cross_entropy_with_logits(model.forward(X), y)[0]


@pytest.fixture()
def toy_data():
    from src.rng import Rng

    rng = Rng(7)
    X = np.array([[rng.normal() for _ in range(5)] for _ in range(12)])
    y = np.array([1.0 if rng.random() < 0.45 else 0.0 for _ in range(12)])
    return X, y


def test_gradient_matches_finite_differences_for_smooth_network(toy_data):
    X, y = toy_data
    model = MLP([5, 4, 3, 1], hidden_activation="tanh", seed=11)
    numeric = numerical_gradient(_loss, model, X, y)
    analytic = analytic_gradient(binary_cross_entropy_with_logits, model, X, y)
    assert numeric.size == model.n_parameters
    np.testing.assert_allclose(analytic, numeric, atol=1e-7)


def test_gradient_matches_for_relu_network_away_from_kinks(toy_data):
    X, y = toy_data
    model = MLP([5, 4, 3, 1], hidden_activation="relu", seed=11)
    # ReLU is not differentiable at z = 0, and the random initialisation can put
    # a pre-activation exactly there (bias 0 with an all-zero input row).  A
    # small bias shift moves every unit off the kink so the comparison is fair.
    for layer in model.layers:
        layer.b = layer.b + 0.1

    model.forward(X)
    smallest = min(float(np.min(np.abs(layer.z))) for layer in model.layers[:-1])
    assert smallest > 1e-5, "a unit sits on the ReLU kink; the finite difference would be undefined"

    numeric = numerical_gradient(_loss, model, X, y)
    analytic = analytic_gradient(binary_cross_entropy_with_logits, model, X, y)
    np.testing.assert_allclose(analytic, numeric, atol=1e-6)


def test_gradient_matches_on_the_real_architecture(encoded):
    model = MLP([14, 16, 8, 1], seed=config.SEED)
    for layer in model.layers:
        layer.b = layer.b + 0.1
    X = encoded["X_train"][:32]
    y = encoded["y_train"][:32].astype(float)

    numeric = numerical_gradient(_loss, model, X, y)
    analytic = analytic_gradient(binary_cross_entropy_with_logits, model, X, y)
    np.testing.assert_allclose(analytic, numeric, atol=1e-7)


def test_softmax_gradient_matches_finite_differences():
    from src.rng import Rng

    rng = Rng(3)
    X = np.array([[rng.normal() for _ in range(4)] for _ in range(9)])
    classes = np.array([0, 1, 2] * 3)
    model = MLP([4, 5, 3], output_activation="softmax", hidden_activation="tanh", seed=5)

    def loss(model_, X_, y_):
        return softmax_cross_entropy_with_logits(model_.forward(X_), y_)[0]

    numeric = numerical_gradient(loss, model, X, classes)
    analytic = analytic_gradient(softmax_cross_entropy_with_logits, model, X, classes)
    np.testing.assert_allclose(analytic, numeric, atol=1e-7)


def test_l2_term_is_included_when_requested(toy_data):
    X, y = toy_data
    model = MLP([5, 3, 1], hidden_activation="tanh", seed=2)
    plain = analytic_gradient(binary_cross_entropy_with_logits, model, X, y)
    with_l2 = analytic_gradient(binary_cross_entropy_with_logits, model, X, y, l2=0.5)
    assert not np.allclose(plain, with_l2)


def test_input_gradient_has_the_input_shape(encoded):
    model = MLP([14, 16, 8, 1], seed=0)
    gradient = model.input_gradient_wrt_logits(encoded["X_test"][:5])
    assert gradient.shape == (5, 14)
    assert np.isfinite(gradient).all()


def test_input_gradient_matches_finite_difference_on_one_feature(encoded):
    """d(logit)/dx for a single feature, checked pointwise."""
    model = MLP([14, 16, 8, 1], hidden_activation="tanh", seed=9)
    row = encoded["X_test"][[0]].copy()
    analytic = model.input_gradient_wrt_logits(row)[0]
    epsilon = 1e-6
    for feature in (0, 3, 7, 13):
        plus = row.copy()
        plus[0, feature] += epsilon
        minus = row.copy()
        minus[0, feature] -= epsilon
        numeric = (model.forward(plus)[0, 0] - model.forward(minus)[0, 0]) / (2 * epsilon)
        assert abs(numeric - analytic[feature]) < 1e-5
