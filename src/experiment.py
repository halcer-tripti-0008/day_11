"""End-to-end experiment: split -> fit preprocessing -> train ANN -> evaluate.

This module is the single source of truth for the reported numbers.  The CLI in
``train.py`` and the tests both call :func:`run_experiment`, so the numbers in
``results/`` cannot drift from the numbers the tests assert.
"""

from __future__ import annotations

import csv
import json
import platform
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from . import config, data, metrics, training
from .nn import MLP


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def build_model(n_features: int, seed: int = config.SEED) -> MLP:
    layer_sizes = [n_features] + list(config.HIDDEN_UNITS) + [1]
    return MLP(
        layer_sizes,
        hidden_activation=config.HIDDEN_ACTIVATION,
        output_activation=config.OUTPUT_ACTIVATION,
        seed=seed,
        initialisation=config.INITIALISATION,
    )


def _git_commit() -> Optional[str]:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=str(config.ROOT),
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
        )
    except Exception:  # git missing, not a repo, or no commit yet
        return None


def _split_summary(rows: Sequence[Dict[str, str]], splits: Dict[str, List[int]]) -> Dict[str, Dict[str, float]]:
    y = data.labels(rows)
    return {
        name: data.stratified_counts(y, indices) | {"fraction": len(indices) / len(rows)}
        for name, indices in splits.items()
    }


# ---------------------------------------------------------------------------
# Experiment
# ---------------------------------------------------------------------------
def run_experiment(
    data_path: Path = config.DATA_PATH,
    results_dir: Path = config.RESULTS_DIR,
    seed: int = config.SEED,
    training_config: Optional[training.TrainingConfig] = None,
    save: bool = True,
    rows_override: Optional[Sequence[Dict[str, str]]] = None,
) -> Dict[str, object]:
    """Run the whole pipeline and (optionally) write every artifact.

    ``rows_override`` lets a test substitute the dataset rows (for leakage
    experiments) while keeping the same file metadata.
    """
    started = time.perf_counter()
    results_dir = Path(results_dir)
    if training_config is None:
        training_config = training.TrainingConfig(seed=seed)
    elif training_config.seed != seed:
        # ``seed`` is the single knob documented on the CLI; keep the loop in
        # step with it instead of silently shuffling batches with another seed.
        training_config = replace(training_config, seed=seed)

    # -- 1. data ------------------------------------------------------------
    rows = list(rows_override) if rows_override is not None else data.ensure_dataset(data_path)
    y = data.labels(rows)
    if not np.all(np.isin(y, (0, 1))):
        raise ValueError("target column must be binary 0/1")

    # -- 2. leakage-aware split, before anything is fitted ------------------
    splits = data.stratified_split_indices(
        y, seed=seed, test_fraction=config.TEST_FRACTION, validation_fraction=config.VALIDATION_FRACTION
    )
    train_rows = data.subset(rows, splits["train"])
    validation_rows = data.subset(rows, splits["validation"])
    test_rows = data.subset(rows, splits["test"])

    # -- 3. preprocessing fitted on the training split only -----------------
    preprocessor = data.Preprocessor().fit(train_rows)
    X_train = preprocessor.transform(train_rows)
    X_validation = preprocessor.transform(validation_rows)
    X_test = preprocessor.transform(test_rows)
    y_train = data.labels(train_rows)
    y_validation = data.labels(validation_rows)
    y_test = data.labels(test_rows)

    for name, matrix in (
        ("train", X_train),
        ("validation", X_validation),
        ("test", X_test),
    ):
        if matrix.shape[1] != preprocessor.n_features:
            raise AssertionError(f"{name} matrix width {matrix.shape[1]} != {preprocessor.n_features}")

    # -- 4. model -----------------------------------------------------------
    model = build_model(preprocessor.n_features, seed=seed)
    if model.layer_sizes[0] != X_train.shape[1]:
        raise AssertionError("model input width does not match the encoded features")

    # -- 5. training loop ---------------------------------------------------
    fit = training.train_mlp(model, X_train, y_train, X_validation, y_validation, training_config)
    positive_rate = float(np.mean(y_train))
    baseline_loss = float(
        -(positive_rate * np.log(positive_rate) + (1.0 - positive_rate) * np.log(1.0 - positive_rate))
    )
    curve_summary = training.summarise_curve(fit, baseline_loss=baseline_loss)
    verdict, verdict_reason = training.diagnose_curve(curve_summary)

    # -- 6. decision threshold from validation data only --------------------
    validation_probabilities = model.predict_proba(X_validation)
    if config.TUNE_THRESHOLD:
        threshold, sweep = metrics.choose_threshold(y_validation, validation_probabilities)
    else:
        threshold, sweep = 0.5, metrics.threshold_sweep(y_validation, validation_probabilities)

    # -- 7. metrics on every split at that threshold ------------------------
    split_metrics = {
        "train": metrics.classification_metrics(y_train, model.predict_proba(X_train), threshold),
        "validation": metrics.classification_metrics(y_validation, validation_probabilities, threshold),
        "test": metrics.classification_metrics(y_test, model.predict_proba(X_test), threshold),
    }

    results: Dict[str, object] = {
        "seed": seed,
        "task": {
            "type": "binary_classification",
            "positive_class": config.TARGET_COLUMN,
            "loss": config.LOSS,
            "output_activation": config.OUTPUT_ACTIVATION,
            "metric_primary": "validation_roc_auc",
            "metric_decision": "validation_f1 at tuned threshold",
        },
        "dataset": {
            "path": str(Path(data_path).name),
            "rows": len(rows),
            "positives": int(y.sum()),
            "positive_rate": float(y.mean()),
            "fingerprint": data.file_fingerprint(data_path),
            "leakage_columns_dropped": sorted(config.LEAKAGE_COLUMNS),
        },
        "splits": splits,
        "split_summary": _split_summary(rows, splits),
        "features": preprocessor.feature_names,
        "preprocessor": preprocessor,
        "model": model,
        "architecture": {
            "layer_sizes": model.layer_sizes,
            "hidden_activation": config.HIDDEN_ACTIVATION,
            "output_activation": config.OUTPUT_ACTIVATION,
            "initialisation": config.INITIALISATION,
            "n_parameters": model.n_parameters,
            "shapes": model.shape_trace(batch_size=min(training_config.batch_size, X_train.shape[0])),
        },
        "training_config": training_config.to_dict(),
        "history": fit.history,
        "training": curve_summary
        | {
            "best_epoch": fit.best_epoch,
            "stopped_epoch": fit.stopped_epoch,
            "seconds": round(fit.seconds, 3),
            "n_batches_per_epoch": fit.n_batches_per_epoch,
            "verdict": verdict,
            "verdict_reason": verdict_reason,
        },
        "threshold": threshold,
        "threshold_sweep": sweep,
        "metrics": split_metrics,
        "matrices": {
            "X_train": X_train,
            "X_validation": X_validation,
            "X_test": X_test,
            "y_train": y_train,
            "y_validation": y_validation,
            "y_test": y_test,
        },
        "rows": {"train": train_rows, "validation": validation_rows, "test": test_rows},
        "seconds": round(time.perf_counter() - started, 3),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "git_commit": _git_commit(),
            "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
    }

    if save:
        save_artifacts(results, results_dir)
    return results


# ---------------------------------------------------------------------------
# Artifacts
# ---------------------------------------------------------------------------
def save_artifacts(results: Dict[str, object], results_dir: Path) -> None:
    results_dir = Path(results_dir)
    model_dir = results_dir / "model"
    model_dir.mkdir(parents=True, exist_ok=True)

    # -- history ------------------------------------------------------------
    history: List[Dict[str, float]] = results["history"]  # type: ignore[assignment]
    fieldnames = [
        "epoch",
        "train_loss",
        "validation_loss",
        "train_loss_batch_mean",
        "train_accuracy",
        "validation_accuracy",
        "validation_f1",
        "validation_roc_auc",
        "learning_rate",
    ]
    with (results_dir / "history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in history:
            writer.writerow({key: f"{row[key]:.6f}" if isinstance(row[key], float) else row[key] for key in fieldnames})

    # -- threshold sweep ----------------------------------------------------
    with (results_dir / "threshold_sweep.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["threshold", "precision", "recall", "f1", "accuracy"])
        writer.writeheader()
        for row in results["threshold_sweep"]:  # type: ignore[assignment]
            writer.writerow({key: (f"{row[key]:.6f}" if isinstance(row[key], float) else row[key]) for key in row})

    # -- splits -------------------------------------------------------------
    (results_dir / "splits.json").write_text(
        json.dumps(
            {
                "seed": results["seed"],
                "summary": results["split_summary"],
                "indices": results["splits"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # -- metrics ------------------------------------------------------------
    metrics_payload = {
        "task": results["task"],
        "dataset": results["dataset"],
        "seed": results["seed"],
        "environment": results["environment"],
        "split_summary": results["split_summary"],
        "architecture": {k: v for k, v in results["architecture"].items() if k != "shapes"},  # type: ignore[union-attr]
        "shapes": results["architecture"]["shapes"],  # type: ignore[index]
        "feature_names": results["features"],
        "training_config": results["training_config"],
        "training": results["training"],
        "threshold": results["threshold"],
        "metrics": results["metrics"],
        "seconds": results["seconds"],
    }
    (results_dir / "metrics.json").write_text(json.dumps(metrics_payload, indent=2) + "\n", encoding="utf-8")

    # -- shapes markdown ----------------------------------------------------
    write_shapes_markdown(results, results_dir / "shapes.md")

    # -- model + preprocessing ---------------------------------------------
    model: MLP = results["model"]  # type: ignore[assignment]
    model.save(model_dir / "mlp.npz")
    preprocessor: data.Preprocessor = results["preprocessor"]  # type: ignore[assignment]
    (model_dir / "preprocessor.json").write_text(json.dumps(preprocessor.to_dict(), indent=2) + "\n", encoding="utf-8")
    (model_dir / "model_config.json").write_text(
        json.dumps(
            {
                "layer_sizes": model.layer_sizes,
                "hidden_activation": model.hidden_activation,
                "output_activation": model.output_activation,
                "initialisation": model.initialisation,
                "seed": model.seed,
                "threshold": results["threshold"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def write_shapes_markdown(results: Dict[str, object], path: Path) -> Path:
    """Document the dimension trace through every layer."""
    architecture = results["architecture"]  # type: ignore[assignment]
    shapes = architecture["shapes"]
    rows = [
        "# Tensor shapes through the forward pass",
        "",
        "Generated by `train.py`; every row is the shape observed on a real batch,",
        "not a hand-written claim.",
        "",
        f"Input width: **{architecture['layer_sizes'][0]}** features "
        f"({len(results['features'])} encoded columns: 7 numeric + one-hot categoricals).",  # type: ignore[arg-type]
        "",
        "| layer | activation | input shape | weight shape | bias shape | output shape | params |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in shapes:
        rows.append(
            "| {name} | {activation} | {input_shape} | {weight_shape} | {bias_shape} | "
            "{output_shape} | {parameters} |".format(**row)
        )
    rows += [
        "",
        f"**Total parameters:** {architecture['n_parameters']}",
        "",
        "Shape rules applied:",
        "",
        "- `X (batch, n_in) @ W (n_in, n_out) + b (n_out,) -> Z (batch, n_out)`",
        "- backprop reverses the same rule: `dX (batch, n_in) = dZ (batch, n_out) @ W.T`",
        "- `dW = A_prev.T (n_in, batch) @ dZ (batch, n_out)`, `db = dZ.sum(axis=0)`",
        "- the output layer has one logit, so the loss sees shape `(batch, 1)`",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(rows), encoding="utf-8")
    return path
