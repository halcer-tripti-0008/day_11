"""The training loop: batching, epochs, checkpoints, early stopping, determinism."""

from __future__ import annotations

import numpy as np
import pytest

from src import config, training
from src.nn import MLP
from src.rng import Rng


# ---------------------------------------------------------------------------
# Batching
# ---------------------------------------------------------------------------
def test_batches_cover_every_row_exactly_once():
    indices = list(training.batch_indices(97, 16, Rng(0)))
    flat = np.concatenate(indices)
    assert sorted(flat.tolist()) == list(range(97))
    assert len(indices) == 7  # ceil(97 / 16)
    assert max(len(batch) for batch in indices) <= 16


def test_batches_are_shuffled_but_reproducible():
    first = [batch.copy() for batch in training.batch_indices(64, 16, Rng(1))]
    same = [batch.copy() for batch in training.batch_indices(64, 16, Rng(1))]
    other = [batch.copy() for batch in training.batch_indices(64, 16, Rng(2))]
    assert all(np.array_equal(a, b) for a, b in zip(first, same))
    assert not all(np.array_equal(a, b) for a, b in zip(first, other))
    assert not np.array_equal(first[0], np.arange(16))


def test_batch_indices_rejects_bad_sizes():
    with pytest.raises(ValueError):
        list(training.batch_indices(0, 8, Rng(0)))
    with pytest.raises(ValueError):
        list(training.batch_indices(10, 0, Rng(0)))


# ---------------------------------------------------------------------------
# Optimisation
# ---------------------------------------------------------------------------
def test_training_reduces_the_loss(encoded, fast_training_config):
    model = MLP([14, 16, 8, 1], seed=config.SEED)
    before = training.evaluate_loss(model, encoded["X_train"], encoded["y_train"])
    fit = training.train_mlp(
        model,
        encoded["X_train"],
        encoded["y_train"],
        encoded["X_validation"],
        encoded["y_validation"],
        fast_training_config,
    )
    after = training.evaluate_loss(model, encoded["X_train"], encoded["y_train"])
    assert after < before
    assert fit.history[-1]["train_loss"] < fit.history[0]["train_loss"]
    assert fit.best_val_loss <= fit.history[0]["validation_loss"]


def test_history_records_both_splits_every_epoch(encoded, fast_training_config):
    model = MLP([14, 8, 1], seed=3)
    fit = training.train_mlp(
        model,
        encoded["X_train"],
        encoded["y_train"],
        encoded["X_validation"],
        encoded["y_validation"],
        fast_training_config,
    )
    assert 1 <= len(fit.history) <= fast_training_config.epochs
    for row in fit.history:
        for key in ("epoch", "train_loss", "validation_loss", "train_accuracy", "validation_accuracy", "validation_f1", "validation_roc_auc"):
            assert key in row
            assert np.isfinite(row[key])
    epochs = [row["epoch"] for row in fit.history]
    assert epochs == sorted(epochs) and epochs[0] == 1


def test_best_checkpoint_is_restored(encoded, fast_training_config):
    model = MLP([14, 16, 8, 1], seed=config.SEED)
    fit = training.train_mlp(
        model,
        encoded["X_train"],
        encoded["y_train"],
        encoded["X_validation"],
        encoded["y_validation"],
        fast_training_config,
    )
    restored = training.evaluate_loss(model, encoded["X_validation"], encoded["y_validation"])
    assert restored == pytest.approx(fit.best_val_loss, abs=1e-9)
    assert fit.best_epoch == 1 + int(np.argmin([row["validation_loss"] for row in fit.history]))
    # the reported best loss really is the smallest across the run
    assert fit.best_val_loss <= min(row["validation_loss"] for row in fit.history) + 1e-12


def test_early_stopping_stops_before_the_epoch_budget(encoded):
    """With patience 2 the loop must stop well before 300 epochs."""
    config_with_strict_patience = training.TrainingConfig(
        epochs=300, batch_size=32, learning_rate=0.02, l2=0.0, patience=2, min_delta=1e-6, seed=0
    )
    model = MLP([14, 16, 8, 1], seed=0)
    fit = training.train_mlp(
        model,
        encoded["X_train"],
        encoded["y_train"],
        encoded["X_validation"],
        encoded["y_validation"],
        config_with_strict_patience,
    )
    assert fit.stopped_epoch > 0
    assert len(fit.history) < 300


def test_training_is_deterministic(encoded, fast_training_config):
    predictions = []
    losses = []
    for _ in range(2):
        model = MLP([14, 16, 8, 1], seed=config.SEED)
        fit = training.train_mlp(
            model,
            encoded["X_train"],
            encoded["y_train"],
            encoded["X_validation"],
            encoded["y_validation"],
            fast_training_config,
        )
        predictions.append(model.predict_proba(encoded["X_test"]))
        losses.append(fit.best_val_loss)
    np.testing.assert_array_equal(predictions[0], predictions[1])
    assert losses[0] == losses[1]


def test_training_rejects_a_width_mismatch(encoded, fast_training_config):
    model = MLP([5, 3, 1], seed=0)
    with pytest.raises(ValueError, match="features"):
        training.train_mlp(
            model,
            encoded["X_train"],
            encoded["y_train"],
            encoded["X_validation"],
            encoded["y_validation"],
            fast_training_config,
        )


def test_training_rejects_a_row_mismatch(encoded, fast_training_config):
    model = MLP([14, 3, 1], seed=0)
    with pytest.raises(ValueError, match="rows"):
        training.train_mlp(
            model,
            encoded["X_train"],
            encoded["y_train"][:-1],
            encoded["X_validation"],
            encoded["y_validation"],
            fast_training_config,
        )


# ---------------------------------------------------------------------------
# Diagnosis rules
# ---------------------------------------------------------------------------
def _summary(**overrides):
    base = {
        "final_train_loss": 0.45,
        "final_validation_loss": 0.47,
        "final_gap_validation_minus_train": 0.02,
        "final_train_accuracy": 0.80,
        "final_validation_accuracy": 0.79,
        "accuracy_gap": 0.01,
        "baseline_loss": 0.62,
    }
    base.update(overrides)
    return base


def test_diagnose_curve_calls_a_starved_model_underfitting():
    verdict, reason = training.diagnose_curve(_summary(final_train_loss=0.62, final_validation_loss=0.63))
    assert verdict == "underfitting"
    assert "constant-predictor" in reason


def test_diagnose_curve_calls_a_memorising_model_overfitting():
    verdict, reason = training.diagnose_curve(
        _summary(final_train_loss=0.20, final_validation_loss=0.55, final_gap_validation_minus_train=0.35, accuracy_gap=0.15)
    )
    assert verdict == "overfitting"
    assert "memorising" in reason


def test_diagnose_curve_calls_a_balanced_run_healthy():
    verdict, reason = training.diagnose_curve(_summary())
    assert verdict == "healthy_generalisation"
    assert "neither starving nor memorising" in reason


def test_summarise_includes_the_baseline_reference(fast_training_config, encoded):
    model = MLP([14, 8, 1], seed=0)
    fit = training.train_mlp(
        model,
        encoded["X_train"],
        encoded["y_train"],
        encoded["X_validation"],
        encoded["y_validation"],
        fast_training_config,
    )
    summary = training.summarise_curve(fit, baseline_loss=0.62)
    assert summary["baseline_loss"] == 0.62
    assert 0.0 < summary["relative_loss_reduction"] < 1.0
    assert summary["epochs_run"] == len(fit.history)
