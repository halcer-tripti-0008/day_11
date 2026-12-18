"""Training loop: mini-batches, epochs, validation monitoring, early stopping.

The loop is deliberately explicit.  One pass over the code answers the four
questions the day asks about training workflows:

* what a **batch** is (a slice of shuffled training rows, one weight update),
* what an **epoch** is (one full pass over the training rows),
* what **validation** is used for (monitoring and checkpoint selection only),
* what a **checkpoint** is (a copy of the parameters at the best epoch).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np

from . import config, metrics
from .nn import Adam, MLP, binary_cross_entropy_with_logits
from .rng import Rng


@dataclass
class TrainingConfig:
    epochs: int = config.EPOCHS
    batch_size: int = config.BATCH_SIZE
    learning_rate: float = config.LEARNING_RATE
    beta1: float = config.ADAM_BETA1
    beta2: float = config.ADAM_BETA2
    epsilon: float = config.ADAM_EPSILON
    l2: float = config.L2_PENALTY
    patience: int = config.EARLY_STOPPING_PATIENCE
    min_delta: float = config.EARLY_STOPPING_MIN_DELTA
    seed: int = config.SEED

    def to_dict(self) -> Dict[str, object]:
        return {
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "adam_beta1": self.beta1,
            "adam_beta2": self.beta2,
            "adam_epsilon": self.epsilon,
            "l2_penalty": self.l2,
            "early_stopping_patience": self.patience,
            "early_stopping_min_delta": self.min_delta,
            "shuffle_seed": self.seed,
        }


@dataclass
class TrainingResult:
    history: List[Dict[str, float]] = field(default_factory=list)
    best_epoch: int = 0
    best_val_loss: float = float("inf")
    stopped_epoch: int = 0
    best_parameters: Optional[np.ndarray] = None
    seconds: float = 0.0
    n_batches_per_epoch: int = 0


def batch_indices(n_rows: int, batch_size: int, rng: Rng) -> Iterator[np.ndarray]:
    """Yield shuffled mini-batch row indices covering every row once."""
    if n_rows <= 0:
        raise ValueError("cannot batch an empty dataset")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    order = np.array(rng.permutation(n_rows), dtype=np.int64)
    for start in range(0, n_rows, batch_size):
        yield order[start : start + batch_size]


def evaluate_loss(model: MLP, X: np.ndarray, y: np.ndarray) -> float:
    logits = model.forward(X)
    loss, _ = binary_cross_entropy_with_logits(logits, y)
    return loss


def train_mlp(
    model: MLP,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_validation: np.ndarray,
    y_validation: np.ndarray,
    training: TrainingConfig,
) -> TrainingResult:
    """Train ``model`` in place; return the curve and the best checkpoint.

    The model is left loaded with the parameters from the epoch with the lowest
    validation loss, which is the checkpoint that gets evaluated on test data.
    """
    if X_train.shape[0] != y_train.size:
        raise ValueError(f"X_train has {X_train.shape[0]} rows but y_train has {y_train.size}")
    if X_train.shape[1] != model.layer_sizes[0]:
        raise ValueError(f"X_train has {X_train.shape[1]} features, model expects {model.layer_sizes[0]}")

    rng = Rng(training.seed)
    optimiser = Adam(
        model,
        learning_rate=training.learning_rate,
        beta1=training.beta1,
        beta2=training.beta2,
        epsilon=training.epsilon,
        l2=training.l2,
    )

    result = TrainingResult(best_parameters=model.get_params().copy())
    n_batches = int(np.ceil(X_train.shape[0] / training.batch_size))
    result.n_batches_per_epoch = n_batches
    best_parameters = model.get_params().copy()
    epochs_without_improvement = 0
    started = time.perf_counter()

    for epoch in range(1, training.epochs + 1):
        batch_losses = []
        for index in batch_indices(X_train.shape[0], training.batch_size, rng):
            X_batch = X_train[index]
            y_batch = y_train[index]

            logits = model.forward(X_batch)
            loss, d_logits = binary_cross_entropy_with_logits(logits, y_batch)
            grads = model.backward(d_logits)
            optimiser.step(grads)
            batch_losses.append(loss)

        train_loss = evaluate_loss(model, X_train, y_train)
        validation_loss = evaluate_loss(model, X_validation, y_validation)

        train_probabilities = model.predict_proba(X_train)
        validation_probabilities = model.predict_proba(X_validation)
        row = {
            "epoch": float(epoch),
            "train_loss": train_loss,
            "validation_loss": validation_loss,
            "train_loss_batch_mean": float(np.mean(batch_losses)),
            "train_accuracy": metrics.accuracy(y_train, (train_probabilities >= 0.5).astype(int)),
            "validation_accuracy": metrics.accuracy(
                y_validation, (validation_probabilities >= 0.5).astype(int)
            ),
            "validation_f1": metrics.f1_score(
                y_validation, (validation_probabilities >= 0.5).astype(int)
            ),
            "validation_roc_auc": metrics.roc_auc(y_validation, validation_probabilities),
            "learning_rate": training.learning_rate,
        }
        result.history.append(row)

        if validation_loss < result.best_val_loss - training.min_delta:
            result.best_val_loss = validation_loss
            result.best_epoch = epoch
            best_parameters = model.get_params().copy()
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= training.patience:
                result.stopped_epoch = epoch
                break

    if result.best_epoch == 0:  # never improved on the initial checkpoint
        result.best_epoch = 1
        result.best_val_loss = result.history[0]["validation_loss"]

    model.set_params(best_parameters)
    result.best_parameters = best_parameters
    result.seconds = time.perf_counter() - started
    return result


def summarise_curve(result: TrainingResult, baseline_loss: Optional[float] = None) -> Dict[str, float]:
    """Diagnostic summary: is the model underfitting, overfitting or fine?

    ``baseline_loss`` is the cross-entropy of always predicting the training
    positive rate.  It is the only fair reference for "is this loss high?" -
    an absolute cut-off would call a perfectly good model on a noisy, 31%
    positive task underfitting.
    """
    if not result.history:
        raise ValueError("empty training history")
    last = result.history[-1]
    best = result.history[result.best_epoch - 1]
    gap = float(last["validation_loss"] - last["train_loss"])
    summary = {
        "best_epoch": float(result.best_epoch),
        "epochs_run": float(len(result.history)),
        "best_validation_loss": float(result.best_val_loss),
        "final_train_loss": float(last["train_loss"]),
        "final_validation_loss": float(last["validation_loss"]),
        "final_gap_validation_minus_train": gap,
        "final_train_accuracy": float(last["train_accuracy"]),
        "final_validation_accuracy": float(last["validation_accuracy"]),
        "accuracy_gap": float(last["train_accuracy"] - last["validation_accuracy"]),
        "validation_auc_at_best_epoch": float(best["validation_roc_auc"]),
        "converged": float(1.0 if result.stopped_epoch == 0 else 0.0),
        "early_stopped": float(1.0 if result.stopped_epoch > 0 else 0.0),
    }
    if baseline_loss is not None:
        summary["baseline_loss"] = float(baseline_loss)
        summary["relative_loss_reduction"] = float(
            1.0 - summary["final_train_loss"] / baseline_loss
        )
    return summary


def diagnose_curve(summary: Dict[str, float]) -> Tuple[str, str]:
    """Name the failure mode from the curve and return an explanation."""
    train_loss = summary["final_train_loss"]
    validation_loss = summary["final_validation_loss"]
    accuracy_gap = summary["accuracy_gap"]
    gap = summary["final_gap_validation_minus_train"]
    baseline = summary.get("baseline_loss")

    if baseline is not None and train_loss > 0.98 * baseline:
        verdict = "underfitting"
        reason = (
            f"training loss {train_loss:.3f} is no better than the constant-predictor "
            f"loss {baseline:.3f}, so the network has not extracted the available signal - "
            "more capacity, longer training or better features would help"
        )
    elif gap > 0.10 and accuracy_gap > 0.05:
        verdict = "overfitting"
        reason = (
            f"validation loss is {gap:+.3f} above training loss while training accuracy "
            f"leads by {accuracy_gap:+.3f}, so the network is memorising the training rows - "
            "regularisation, early stopping or more data would help"
        )
    else:
        verdict = "healthy_generalisation"
        reason = (
            f"training and validation loss stay within {abs(gap):.3f} of each other "
            f"(train {train_loss:.3f}, validation {validation_loss:.3f})"
            + (f" and both beat the constant-predictor loss {baseline:.3f}" if baseline is not None else "")
            + ", so the model is neither starving nor memorising"
        )
    return verdict, reason
