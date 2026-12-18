"""Diagnosis: learning curves, error inspection and the leakage ablation.

Three questions are answered here, all from artifacts of the trained model:

1. *How did it learn?* - loss and validation curves over epochs.
2. *Where is it wrong?* - at least five concrete errors, each explained by the
   features that pushed the logit.
3. *Why are those post-outcome columns banned?* - the same network, same split,
   re-trained with the leaky columns included.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import config, data, metrics, svgplot, training
from .experiment import build_model
from .nn import MLP


# ---------------------------------------------------------------------------
# Learning curves
# ---------------------------------------------------------------------------
def plot_learning_curves(results: Dict[str, object], results_dir: Path) -> Dict[str, Path]:
    results_dir = Path(results_dir)
    history: List[Dict[str, float]] = results["history"]  # type: ignore[assignment]
    epochs = [row["epoch"] for row in history]
    best_epoch = float(results["training"]["best_epoch"])  # type: ignore[index]
    best = history[int(best_epoch) - 1]

    loss_path = svgplot.line_chart(
        results_dir / "learning_curves.svg",
        [
            {"name": "train loss", "points": list(zip(epochs, [r["train_loss"] for r in history])), "color": "#1f4e79"},
            {
                "name": "validation loss",
                "points": list(zip(epochs, [r["validation_loss"] for r in history])),
                "color": "#c00000",
            },
        ],
        title="Learning curves - binary cross-entropy per epoch",
        x_label="epoch",
        y_label="loss",
        annotations=[(best_epoch, best["validation_loss"], f"best epoch {int(best_epoch)}")],
    )

    score_path = svgplot.line_chart(
        results_dir / "learning_curves_scores.svg",
        [
            {
                "name": "validation F1",
                "points": list(zip(epochs, [r["validation_f1"] for r in history])),
                "color": "#2e7d32",
            },
            {
                "name": "validation ROC-AUC",
                "points": list(zip(epochs, [r["validation_roc_auc"] for r in history])),
                "color": "#6a1b9a",
            },
            {
                "name": "train accuracy",
                "points": list(zip(epochs, [r["train_accuracy"] for r in history])),
                "color": "#1f4e79",
                "dashed": True,
            },
        ],
        title="Validation quality per epoch (accuracy is on the same 0-1 scale)",
        x_label="epoch",
        y_label="score",
        y_bounds=(0.4, 1.0),
        annotations=[(best_epoch, best["validation_f1"], f"best epoch {int(best_epoch)}")],
    )
    return {"loss": loss_path, "scores": score_path}


# ---------------------------------------------------------------------------
# Error inspection
# ---------------------------------------------------------------------------
def _contributions(
    model: MLP,
    X: np.ndarray,
    feature_names: Sequence[str],
    row_index: int,
    top_k: int = 3,
    min_abs: float = 0.01,
) -> Tuple[List[Tuple[str, float]], List[Tuple[str, float]], float]:
    """Input x gradient attribution for one row, split by sign.

    Returns the strongest features pushing the logit up, the strongest pushing
    it down, and the total absolute attribution (used to express shares).
    """
    gradient = model.input_gradient_wrt_logits(X[[row_index]])[0]
    contribution = gradient * X[row_index]
    total = float(np.sum(np.abs(contribution)))
    order = np.argsort(-np.abs(contribution))
    towards_churn: List[Tuple[str, float]] = []
    towards_retain: List[Tuple[str, float]] = []
    for position in order:
        value = float(contribution[position])
        if abs(value) < min_abs:
            continue
        name = feature_names[position]
        if value > 0 and len(towards_churn) < top_k:
            towards_churn.append((name, value))
        elif value < 0 and len(towards_retain) < top_k:
            towards_retain.append((name, value))
        if len(towards_churn) >= top_k and len(towards_retain) >= top_k:
            break

    def keep(pairs: List[Tuple[str, float]]) -> List[Tuple[str, float]]:
        """Drop features contributing under 2% of the total (display noise)."""
        if total <= 0:
            return pairs
        kept = [(name, value) for name, value in pairs if abs(value) / total >= 0.02]
        return kept or pairs[:1]

    return keep(towards_churn), keep(towards_retain), total


def _select_error_indices(
    y_true: np.ndarray, probabilities: np.ndarray, predictions: np.ndarray, threshold: float, n_errors: int
) -> List[int]:
    """Pick errors that cover both error types and both ends of confidence.

    A list of six near-identical false positives teaches nothing, so the first
    four picks are fixed: most confident FP, most confident FN, and the FP and
    FN closest to the decision boundary.  The rest are the most confident of
    whatever is left.
    """
    wrong = [index for index in range(len(y_true)) if predictions[index] != y_true[index]]
    if not wrong:
        return []

    false_positive = [index for index in wrong if predictions[index] == 1]
    false_negative = [index for index in wrong if predictions[index] == 0]
    pools = [
        sorted(false_positive, key=lambda index: -(probabilities[index] - threshold)),
        sorted(false_negative, key=lambda index: -(threshold - probabilities[index])),
        sorted(false_positive, key=lambda index: probabilities[index] - threshold),
        sorted(false_negative, key=lambda index: threshold - probabilities[index]),
    ]

    chosen: List[int] = []
    for pool in pools:
        for index in pool:
            if index not in chosen:
                chosen.append(index)
                break

    for index in sorted(wrong, key=lambda index: -abs(probabilities[index] - threshold)):
        if len(chosen) >= n_errors:
            break
        if index not in chosen:
            chosen.append(index)
    return chosen[:n_errors]


def inspect_errors(
    results: Dict[str, object],
    n_errors: int = config.N_ERROR_EXAMPLES,
    n_correct: int = config.N_CORRECT_EXAMPLES,
) -> List[Dict[str, object]]:
    """Return a spread of wrong rows plus a few representative hits."""
    model: MLP = results["model"]  # type: ignore[assignment]
    matrices = results["matrices"]  # type: ignore[assignment]
    test_rows = results["rows"]["test"]  # type: ignore[index]
    X_test = matrices["X_test"]
    y_test = matrices["y_test"]
    threshold = float(results["threshold"])
    feature_names: Sequence[str] = results["features"]  # type: ignore[assignment]

    probabilities = model.predict_proba(X_test)
    predictions = (probabilities >= threshold).astype(int)

    wrong = _select_error_indices(y_test, probabilities, predictions, threshold, n_errors)
    # Guarantee at least five inspected rows even if the model is unusually good.
    n_correct = max(n_correct, 5 - len(wrong))
    right = [index for index in range(len(y_test)) if predictions[index] == y_test[index]]
    # representative correct cases: the confident ones plus the closest to the boundary
    confident = sorted(right, key=lambda index: -abs(float(probabilities[index]) - 0.5))[: max(1, n_correct - 1)]
    borderline = sorted(right, key=lambda index: abs(float(probabilities[index]) - threshold))[:1]
    correct = sorted(set(confident) | set(borderline))[:n_correct]

    records: List[Dict[str, object]] = []
    for kind, indices in (("error", wrong), ("representative_correct", correct)):
        for index in indices:
            towards_churn, towards_retain, total = _contributions(model, X_test, feature_names, index)
            actual = int(y_test[index])
            predicted = int(predictions[index])
            if kind == "error":
                label = "false_negative" if actual == 1 else "false_positive"
            else:
                label = "true_positive" if actual == 1 else "true_negative"

            def _share(value: float) -> str:
                return f"{100.0 * abs(value) / total:.0f}%" if total > 0 else "n/a"

            churn_text = (
                ", ".join(f"{name} {value:+.3f} ({_share(value)})" for name, value in towards_churn) or "none"
            )
            retain_text = (
                ", ".join(f"{name} {value:+.3f} ({_share(value)})" for name, value in towards_retain) or "none"
            )
            explanation = (
                f"p(churn)={probabilities[index]:.3f} vs threshold {threshold:.2f}; "
                f"toward churn: {churn_text}; toward retention: {retain_text}"
            )
            records.append(
                {
                    "kind": kind,
                    "label": label,
                    "customer_id": test_rows[index][config.ID_COLUMN],
                    "actual": actual,
                    "predicted": predicted,
                    "probability": float(probabilities[index]),
                    "threshold": threshold,
                    "margin": float(probabilities[index] - threshold),
                    "towards_churn": "; ".join(f"{name} {value:+.3f}" for name, value in towards_churn),
                    "towards_retain": "; ".join(f"{name} {value:+.3f}" for name, value in towards_retain),
                    "explanation": explanation,
                }
            )
    return records


def save_errors(records: Sequence[Dict[str, object]], path: Path) -> Path:
    fieldnames = [
        "kind",
        "label",
        "customer_id",
        "actual",
        "predicted",
        "probability",
        "threshold",
        "margin",
        "towards_churn",
        "towards_retain",
        "explanation",
    ]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    key: (f"{record[key]:.6f}" if isinstance(record[key], float) else record[key])
                    for key in fieldnames
                }
            )
    return path


# ---------------------------------------------------------------------------
# Leakage ablation
# ---------------------------------------------------------------------------
def run_leak_ablation(
    results: Dict[str, object],
    seed: Optional[int] = None,
    training_config: Optional[training.TrainingConfig] = None,
    results_dir: Optional[Path] = None,
) -> Dict[str, object]:
    """Re-train with the post-outcome columns, then compare against the clean run.

    Nothing else changes: same rows, same split, same seed, same architecture
    and epochs.  The only difference is that two columns which are *caused by*
    the label are handed to the model, which is exactly the mistake the split
    discipline exists to prevent.
    """
    seed = int(results["seed"] if seed is None else seed)
    rows = results["rows"]  # type: ignore[assignment]
    stored = results["training_config"]  # type: ignore[assignment]
    if training_config is None:
        training_config = training.TrainingConfig(
            epochs=int(stored["epochs"]),
            batch_size=int(stored["batch_size"]),
            learning_rate=float(stored["learning_rate"]),
            beta1=float(stored["adam_beta1"]),
            beta2=float(stored["adam_beta2"]),
            epsilon=float(stored["adam_epsilon"]),
            l2=float(stored["l2_penalty"]),
            patience=int(stored["early_stopping_patience"]),
            min_delta=float(stored["early_stopping_min_delta"]),
            seed=seed,
        )
    training_config.seed = seed

    leaky_numeric = list(config.NUMERIC_FEATURES) + sorted(config.LEAKAGE_COLUMNS)
    leaky_preprocessor = data.Preprocessor(numeric_features=leaky_numeric).fit(rows["train"])  # type: ignore[index]

    X_train = leaky_preprocessor.transform(rows["train"])  # type: ignore[index]
    X_validation = leaky_preprocessor.transform(rows["validation"])  # type: ignore[index]
    X_test = leaky_preprocessor.transform(rows["test"])  # type: ignore[index]
    y_train = data.labels(rows["train"])  # type: ignore[index]
    y_validation = data.labels(rows["validation"])  # type: ignore[index]
    y_test = data.labels(rows["test"])  # type: ignore[index]

    model = build_model(X_train.shape[1], seed=seed)
    fit = training.train_mlp(model, X_train, y_train, X_validation, y_validation, training_config)

    threshold, _ = metrics.choose_threshold(y_validation, model.predict_proba(X_validation))
    leaky_validation = metrics.classification_metrics(y_validation, model.predict_proba(X_validation), threshold)
    leaky_test = metrics.classification_metrics(y_test, model.predict_proba(X_test), threshold)

    clean_validation = results["metrics"]["validation"]  # type: ignore[index]
    clean_test = results["metrics"]["test"]  # type: ignore[index]

    comparison = {
        "clean": {
            "variant": "clean (leakage columns dropped)",
            "n_features": len(results["features"]),  # type: ignore[arg-type]
            "validation_roc_auc": clean_validation["roc_auc"],
            "validation_f1": clean_validation["f1"],
            "test_roc_auc": clean_test["roc_auc"],
            "test_f1": clean_test["f1"],
            "test_accuracy": clean_test["accuracy"],
            "test_brier": clean_test["brier"],
        },
        "leaky": {
            "variant": "leaky (churn_reason_code + retention_offer included)",
            "n_features": leaky_preprocessor.n_features,
            "validation_roc_auc": leaky_validation["roc_auc"],
            "validation_f1": leaky_validation["f1"],
            "test_roc_auc": leaky_test["roc_auc"],
            "test_f1": leaky_test["f1"],
            "test_accuracy": leaky_test["accuracy"],
            "test_brier": leaky_test["brier"],
        },
        "delta": {
            "validation_roc_auc": leaky_validation["roc_auc"] - clean_validation["roc_auc"],
            "test_roc_auc": leaky_test["roc_auc"] - clean_test["roc_auc"],
            "test_f1": leaky_test["f1"] - clean_test["f1"],
        },
        "leaky_feature_names": leaky_preprocessor.feature_names,
        "leaky_threshold": threshold,
        "leaky_model": model,
        "leaky_history": fit.history,
    }

    if results_dir is not None:
        results_dir = Path(results_dir)
        with (results_dir / "leak_ablation.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "variant",
                    "n_features",
                    "validation_roc_auc",
                    "validation_f1",
                    "test_roc_auc",
                    "test_f1",
                    "test_accuracy",
                    "test_brier",
                ],
            )
            writer.writeheader()
            for key in ("clean", "leaky"):
                payload = comparison[key]  # type: ignore[index]
                writer.writerow(
                    {
                        column: (f"{payload[column]:.6f}" if isinstance(payload[column], float) else payload[column])
                        for column in writer.fieldnames
                    }
                )

        svgplot.bar_chart(
            results_dir / "leak_ablation.svg",
            categories=["val ROC-AUC", "test ROC-AUC", "test F1"],
            series=[
                {
                    "name": "clean",
                    "values": [
                        comparison["clean"]["validation_roc_auc"],  # type: ignore[index]
                        comparison["clean"]["test_roc_auc"],  # type: ignore[index]
                        comparison["clean"]["test_f1"],  # type: ignore[index]
                    ],
                    "color": "#1f4e79",
                },
                {
                    "name": "with leaky columns",
                    "values": [
                        comparison["leaky"]["validation_roc_auc"],  # type: ignore[index]
                        comparison["leaky"]["test_roc_auc"],  # type: ignore[index]
                        comparison["leaky"]["test_f1"],  # type: ignore[index]
                    ],
                    "color": "#c00000",
                },
            ],
            title="Leakage ablation: same split, same seed, two post-outcome columns added",
            y_label="score",
            y_max=1.05,
        )

    return comparison


# ---------------------------------------------------------------------------
# Assemble the diagnosis bundle
# ---------------------------------------------------------------------------
def run_diagnosis(
    results: Dict[str, object],
    results_dir: Path = config.RESULTS_DIR,
    seed: Optional[int] = None,
    with_ablation: bool = True,
) -> Dict[str, object]:
    results_dir = Path(results_dir)
    plots = plot_learning_curves(results, results_dir)
    records = inspect_errors(results)
    save_errors(records, results_dir / "error_analysis.csv")

    diagnosis: Dict[str, object] = {
        "plots": {name: str(path.name) for name, path in plots.items()},
        "records": records,
        "n_errors_in_test": int(
            results["metrics"]["test"]["false_positive"] + results["metrics"]["test"]["false_negative"]  # type: ignore[index]
        ),
        "verdict": results["training"]["verdict"],  # type: ignore[index]
        "verdict_reason": results["training"]["verdict_reason"],  # type: ignore[index]
    }

    if with_ablation:
        diagnosis["ablation"] = run_leak_ablation(results, seed=seed, results_dir=results_dir)
    else:
        diagnosis["ablation"] = "not run"

    (results_dir / "diagnosis.json").write_text(
        json.dumps(
            {
                "verdict": diagnosis["verdict"],
                "verdict_reason": diagnosis["verdict_reason"],
                "n_errors_in_test": diagnosis["n_errors_in_test"],
                "learning_curve_plots": diagnosis["plots"],
                "error_examples": "error_analysis.csv",
                "ablation": {
                    key: diagnosis["ablation"][key]  # type: ignore[index]
                    for key in ("clean", "leaky", "delta", "leaky_threshold")
                }
                if with_ablation
                else "not run",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return diagnosis


# ---------------------------------------------------------------------------
# Prediction from saved artifacts
# ---------------------------------------------------------------------------
def load_saved_model(model_dir: Path = config.MODEL_DIR) -> Tuple[MLP, data.Preprocessor, Dict[str, object]]:
    model_dir = Path(model_dir)
    model_config = json.loads((model_dir / "model_config.json").read_text(encoding="utf-8"))
    preprocessor = data.Preprocessor.from_dict(
        json.loads((model_dir / "preprocessor.json").read_text(encoding="utf-8"))
    )
    model = MLP.load(
        model_dir / "mlp.npz",
        layer_sizes=model_config["layer_sizes"],
        hidden_activation=model_config["hidden_activation"],
        output_activation=model_config["output_activation"],
        seed=int(model_config.get("seed", config.SEED)),
        initialisation=model_config["initialisation"],
    )
    return model, preprocessor, model_config
