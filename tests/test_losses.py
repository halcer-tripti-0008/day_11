"""Activations, losses and the loss-to-task mapping (acceptance criterion 2)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src import config
from src.nn import (
    LOSS_SELECTION,
    binary_cross_entropy_with_logits,
    mean_squared_error,
    relu,
    relu_backward,
    sigmoid,
    softmax,
    softmax_cross_entropy_with_logits,
    tanh,
)


def test_relu_forward_and_backward():
    z = np.array([[-2.0, 0.0, 3.0]])
    np.testing.assert_array_equal(relu(z), [[0.0, 0.0, 3.0]])
    np.testing.assert_array_equal(relu_backward(np.ones_like(z), z), [[0.0, 0.0, 1.0]])


def test_sigmoid_is_stable_at_extremes():
    assert math.isclose(float(sigmoid(np.array([0.0]))[0]), 0.5)
    assert float(sigmoid(np.array([1000.0]))[0]) == 1.0
    assert float(sigmoid(np.array([-1000.0]))[0]) == 0.0
    assert np.isfinite(sigmoid(np.array([-800.0, 800.0]))).all()


def test_softmax_normalises_rows_and_survives_large_logits():
    logits = np.array([[1.0, 2.0, 3.0], [1000.0, 1000.0, 1000.0]])
    probabilities = softmax(logits)
    np.testing.assert_allclose(probabilities.sum(axis=1), [1.0, 1.0])
    np.testing.assert_allclose(probabilities[1], [1 / 3, 1 / 3, 1 / 3])


def test_tanh_matches_numpy():
    z = np.array([-1.0, 0.0, 1.0])
    np.testing.assert_allclose(tanh(z), np.tanh(z))


def test_binary_cross_entropy_matches_manual_formula():
    # logit 0 -> p = 0.5 -> loss = log(2) for either label
    loss, d_logits = binary_cross_entropy_with_logits(np.zeros((2, 1)), np.array([0.0, 1.0]))
    assert math.isclose(loss, math.log(2.0), rel_tol=1e-12)
    assert d_logits.shape == (2, 1)
    # dL/dz = (p - y) / n with p = 0.5, n = 2
    np.testing.assert_allclose(d_logits.ravel(), [0.25, -0.25], atol=1e-12)


def test_binary_cross_entropy_gradient_is_probability_minus_target():
    logits = np.array([[2.0], [-1.0], [0.3]])
    targets = np.array([1.0, 0.0, 1.0])
    loss, d_logits = binary_cross_entropy_with_logits(logits, targets)
    expected = (sigmoid(logits).ravel() - targets) / targets.size
    np.testing.assert_allclose(d_logits.ravel(), expected)
    assert loss > 0


def test_binary_cross_entropy_rewards_correct_confident_predictions():
    targets = np.array([1.0, 1.0])
    confident = binary_cross_entropy_with_logits(np.array([[3.0], [3.0]]), targets)[0]
    wrong = binary_cross_entropy_with_logits(np.array([[-3.0], [-3.0]]), targets)[0]
    assert confident < wrong
    assert confident < 0.05


def test_binary_cross_entropy_rejects_shape_mismatch():
    with pytest.raises(ValueError, match="logits"):
        binary_cross_entropy_with_logits(np.zeros((3, 1)), np.zeros(2))


def test_softmax_cross_entropy_matches_negative_log_probability():
    logits = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    loss, d_logits = softmax_cross_entropy_with_logits(logits, np.array([0, 2]))
    assert math.isclose(loss, math.log(3.0), rel_tol=1e-12)
    np.testing.assert_allclose(d_logits.sum(axis=1), [0.0, 0.0], atol=1e-12)


def test_mean_squared_error_zero_at_perfect_prediction():
    predictions = np.array([0.5, 0.25])
    loss, gradient = mean_squared_error(predictions, predictions.copy())
    assert loss == 0.0
    np.testing.assert_allclose(gradient, 0.0)


def test_loss_selection_matches_this_task():
    task = LOSS_SELECTION["binary_classification"]
    assert task["loss"] == config.LOSS == "binary_cross_entropy_with_logits"
    assert task["output_activation"] == config.OUTPUT_ACTIVATION == "sigmoid"
    assert config.TARGET_COLUMN == "churned"  # one 0/1 column, not a class index


def test_every_task_type_has_a_loss():
    assert set(LOSS_SELECTION) == {"binary_classification", "multi_class_classification", "regression"}
    assert LOSS_SELECTION["multi_class_classification"]["loss"] == "softmax_cross_entropy_with_logits"
    assert LOSS_SELECTION["regression"]["loss"] == "mean_squared_error"


def test_softmax_and_sigmoid_disagree_on_shape():
    """Regression guard: the multi-class loss must not be used on this target."""
    logits = np.zeros((4, 1))
    with pytest.raises(IndexError):
        softmax_cross_entropy_with_logits(logits, np.array([0, 1, 0, 1]))
