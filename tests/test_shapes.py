"""Acceptance criterion 1: tensor shapes are correct.

Every assertion here compares a computed shape with the rule that produced it,
so a broadcasting bug cannot pass by producing the right *number* by accident.
"""

from __future__ import annotations

import numpy as np
import pytest

from src import config, experiment
from src.nn import MLP, Dense


def test_dense_forward_shapes_and_cache():
    layer = Dense(4, 3, "relu", W=np.zeros((4, 3)), b=np.zeros(3))
    X = np.zeros((7, 4))
    out = layer.forward(X)
    assert out.shape == (7, 3)
    assert layer.z.shape == (7, 3)
    assert layer.a_prev.shape == (7, 4)
    assert layer.a.shape == (7, 3)


def test_dense_backward_shapes():
    layer = Dense(4, 3, "relu", W=np.zeros((4, 3)), b=np.zeros(3))
    layer.forward(np.zeros((5, 4)))
    d_x, d_w, d_b = layer.backward(np.ones((5, 3)))
    assert d_x.shape == (5, 4)
    assert d_w.shape == (4, 3)
    assert d_b.shape == (3,)


def test_dense_rejects_wrong_input_width():
    layer = Dense(4, 3, "relu", W=np.zeros((4, 3)), b=np.zeros(3))
    with pytest.raises(ValueError, match="expected X of shape"):
        layer.forward(np.zeros((5, 5)))


def test_dense_rejects_mismatched_weights():
    with pytest.raises(ValueError, match="W shape"):
        Dense(4, 3, "relu", W=np.zeros((3, 4)), b=np.zeros(3))


@pytest.mark.parametrize("batch_size", [1, 8, 64])
def test_mlp_forward_output_is_one_logit_per_row(batch_size):
    model = MLP([14, 16, 8, 1], seed=0)
    X = np.zeros((batch_size, 14))
    assert model.forward(X).shape == (batch_size, 1)
    assert model.predict_proba(X).shape == (batch_size,)


def test_shape_trace_matches_a_real_forward_pass(encoded):
    model = experiment.build_model(encoded["preprocessor"].n_features, seed=config.SEED)
    batch = encoded["X_train"][:16]
    assert model.forward(batch).shape == (16, 1)

    trace = model.shape_trace(batch_size=16)
    assert [row["name"] for row in trace] == ["dense_1", "dense_2", "dense_3"]
    assert [row["activation"] for row in trace] == ["relu", "relu", "sigmoid"]
    assert trace[0]["input_shape"] == (16, 14)
    assert trace[0]["weight_shape"] == (14, 16)
    assert trace[0]["output_shape"] == (16, 16)
    assert trace[1]["weight_shape"] == (16, 8)
    assert trace[2]["weight_shape"] == (8, 1)
    assert trace[-1]["output_shape"] == (16, 1)
    assert sum(row["parameters"] for row in trace) == model.n_parameters == 385


def test_shape_chain_is_consistent():
    """Each layer's output width is the next layer's input width."""
    model = MLP([14, 16, 8, 1], seed=0)
    trace = model.shape_trace(batch_size=4)
    for previous, current in zip(trace, trace[1:]):
        assert previous["output_shape"] == current["input_shape"]


def test_predictions_on_dataset_have_expected_shape(encoded, results):
    model = results["model"]
    probabilities = model.predict_proba(encoded["X_test"])
    predictions = model.predict(encoded["X_test"])
    assert probabilities.shape == (encoded["y_test"].size,)
    assert predictions.shape == (encoded["y_test"].size,)
    assert set(np.unique(predictions)) <= {0, 1}


def test_saved_shapes_artifact_lists_every_layer(results, tmp_path):
    path = experiment.write_shapes_markdown(results, tmp_path / "shapes.md")
    text = path.read_text(encoding="utf-8")
    assert "| dense_1 |" in text and "| dense_2 |" in text and "| dense_3 |" in text
    assert "(14, 16)" in text and "(16, 8)" in text and "(8, 1)" in text
    assert "Total parameters:** 385" in text
