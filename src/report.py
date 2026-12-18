"""Render the run into a human-readable report (console + results/summary.md)."""

from __future__ import annotations

from typing import Dict, List, Sequence

from . import config
from .nn import LOSS_SELECTION


def _table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def _metric_row(name: str, payload: Dict[str, float]) -> List[str]:
    return [
        name,
        payload["n"],
        f"{payload['positive_rate']:.3f}",
        f"{payload['accuracy']:.3f}",
        f"{payload['precision']:.3f}",
        f"{payload['recall']:.3f}",
        f"{payload['f1']:.3f}",
        f"{payload['roc_auc']:.3f}",
        f"{payload['log_loss']:.3f}",
        f"{payload['brier']:.3f}",
    ]


def render_report(results: Dict[str, object], diagnosis: Dict[str, object]) -> str:
    metrics = results["metrics"]  # type: ignore[assignment]
    training_summary = results["training"]  # type: ignore[assignment]
    architecture = results["architecture"]  # type: ignore[assignment]
    splits = results["split_summary"]  # type: ignore[assignment]

    lines: List[str] = []
    lines.append("# Day 11 run summary - churn ANN")
    lines.append("")
    lines.append(
        f"Seed **{results['seed']}** · dataset `{results['dataset']['path']}` "  # type: ignore[index]
        f"({results['dataset']['rows']} rows, {results['dataset']['positive_rate']:.3f} churn rate) · "  # type: ignore[index]
        f"total run time {results['seconds']} s"
    )
    lines.append("")
    lines.append(
        f"Task: **{results['task']['type']}** · loss `{results['task']['loss']}` · "  # type: ignore[index]
        f"output activation `{results['task']['output_activation']}` · "  # type: ignore[index]
        f"decision threshold **{results['threshold']:.2f}** (tuned on validation only)"
    )
    lines.append("")

    # -- data ---------------------------------------------------------------
    lines.append("## 1. Data and split")
    lines.append("")
    split_rows = []
    for name in ("train", "validation", "test"):
        payload = splits[name]
        split_rows.append(
            [name, payload["n"], payload["positives"], f"{payload['positive_rate']:.3f}", f"{payload['fraction']:.3f}"]
        )
    lines.append(_table(["split", "rows", "positives", "churn rate", "share"], split_rows))
    lines.append("")
    lines.append(
        "Split is stratified on the label and drawn before any preprocessing is fitted. "
        "`customer_id` is never a feature."
    )
    lines.append("")
    lines.append("Dropped as post-outcome (leakage):")
    lines.append("")
    for column, reason in config.LEAKAGE_COLUMNS.items():
        lines.append(f"- `{column}` - {reason}")
    lines.append("")

    # -- architecture -------------------------------------------------------
    lines.append("## 2. Architecture and shapes")
    lines.append("")
    lines.append(
        f"`{architecture['layer_sizes']}` · hidden `{architecture['hidden_activation']}` · "
        f"output `{architecture['output_activation']}` · init `{architecture['initialisation']}` · "
        f"{architecture['n_parameters']} parameters"
    )
    lines.append("")
    lines.append(
        _table(
            ["layer", "activation", "input", "weights", "bias", "output", "params"],
            [
                [
                    row["name"],
                    row["activation"],
                    row["input_shape"],
                    row["weight_shape"],
                    row["bias_shape"],
                    row["output_shape"],
                    row["parameters"],
                ]
                for row in architecture["shapes"]
            ],
        )
    )
    lines.append("")
    lines.append("Loss/task pairing (why binary cross-entropy):")
    lines.append("")
    lines.append(
        _table(
            ["task", "output activation", "loss", "targets"],
            [
                [task, spec["output_activation"], spec["loss"], spec["targets"]]
                for task, spec in LOSS_SELECTION.items()
            ],
        )
    )
    lines.append("")

    # -- training -----------------------------------------------------------
    lines.append("## 3. Training")
    lines.append("")
    lines.append(
        f"- epochs run: **{int(training_summary['epochs_run'])}** of {results['training_config']['epochs']} "  # type: ignore[index]
        f"(early stopping: {'yes' if training_summary['early_stopped'] else 'no'})"
    )
    lines.append(
        f"- best epoch by validation loss: **{int(training_summary['best_epoch'])}** "
        f"(validation loss {training_summary['best_validation_loss']:.4f})"
    )
    lines.append(
        f"- final train loss {training_summary['final_train_loss']:.4f} vs validation loss "
        f"{training_summary['final_validation_loss']:.4f} "
        f"(gap {training_summary['final_gap_validation_minus_train']:+.4f})"
    )
    if "baseline_loss" in training_summary:
        lines.append(
            f"- constant-predictor reference loss {training_summary['baseline_loss']:.4f} "
            f"-> the network reduces training loss by "
            f"{100 * training_summary['relative_loss_reduction']:.1f}%"
        )
    lines.append(
        f"- final train accuracy {training_summary['final_train_accuracy']:.3f} vs validation accuracy "
        f"{training_summary['final_validation_accuracy']:.3f}"
    )
    lines.append(f"- fit time {training_summary['seconds']} s")
    lines.append(
        f"- diagnosis: **{training_summary['verdict']}** - {training_summary['verdict_reason']}."
    )
    lines.append("")

    # -- metrics ------------------------------------------------------------
    lines.append("## 4. Metrics")
    lines.append("")
    lines.append(
        _table(
            ["split", "n", "churn rate", "accuracy", "precision", "recall", "F1", "ROC-AUC", "log loss", "Brier"],
            [_metric_row(name, metrics[name]) for name in ("train", "validation", "test")],
        )
    )
    lines.append("")
    test = metrics["test"]
    lines.append(
        f"Test confusion matrix (actual rows / predicted columns): "
        f"TN {test['true_negative']}, FP {test['false_positive']}, "
        f"FN {test['false_negative']}, TP {test['true_positive']}."
    )
    lines.append("")

    # -- errors -------------------------------------------------------------
    records = diagnosis["records"]
    errors = [record for record in records if record["kind"] == "error"]
    correct = [record for record in records if record["kind"] != "error"]
    lines.append(f"## 5. Error inspection ({len(errors)} errors + {len(correct)} representative hits)")
    lines.append("")
    lines.append(
        _table(
            ["#", "customer", "actual", "predicted", "p(churn)", "explanation"],
            [
                [
                    index + 1,
                    record["customer_id"],
                    record["actual"],
                    record["predicted"],
                    f"{record['probability']:.3f}",
                    record["explanation"],
                ]
                for index, record in enumerate(errors)
            ],
        )
    )
    lines.append("")
    if correct:
        lines.append("Representative correct predictions:")
        lines.append("")
        lines.append(
            _table(
                ["customer", "actual", "predicted", "p(churn)"],
                [
                    [record["customer_id"], record["actual"], record["predicted"], f"{record['probability']:.3f}"]
                    for record in correct
                ],
            )
        )
        lines.append("")

    # -- ablation -----------------------------------------------------------
    ablation = diagnosis.get("ablation")
    if isinstance(ablation, dict):
        lines.append("## 6. Leakage ablation")
        lines.append("")
        lines.append(
            "Same rows, same split, same seed and architecture. The only change is that "
            "`churn_reason_code` and `retention_offer` - recorded after the outcome - are "
            "handed to the model."
        )
        lines.append("")
        lines.append(
            _table(
                ["variant", "features", "val ROC-AUC", "val F1", "test ROC-AUC", "test F1", "test accuracy"],
                [
                    [
                        ablation[key]["variant"],
                        ablation[key]["n_features"],
                        f"{ablation[key]['validation_roc_auc']:.3f}",
                        f"{ablation[key]['validation_f1']:.3f}",
                        f"{ablation[key]['test_roc_auc']:.3f}",
                        f"{ablation[key]['test_f1']:.3f}",
                        f"{ablation[key]['test_accuracy']:.3f}",
                    ]
                    for key in ("clean", "leaky")
                ],
            )
        )
        lines.append("")
        lines.append(
            f"The leaky model gains **{ablation['delta']['test_roc_auc']:+.3f} test ROC-AUC** and "
            f"**{ablation['delta']['test_f1']:+.3f} test F1** over the honest one. That gain is not "
            "skill: those columns exist only because the customer already cancelled, so in production "
            "they are unknown at scoring time and the model would collapse."
        )
        lines.append("")

    lines.append("## 7. Artifacts")
    lines.append("")
    for artifact in (
        "results/metrics.json",
        "results/history.csv",
        "results/shapes.md",
        "results/learning_curves.svg",
        "results/learning_curves_scores.svg",
        "results/threshold_sweep.csv",
        "results/error_analysis.csv",
        "results/leak_ablation.csv",
        "results/leak_ablation.svg",
        "results/diagnosis.json",
        "results/model/mlp.npz",
        "results/model/preprocessor.json",
    ):
        lines.append(f"- `{artifact}`")
    lines.append("")
    return "\n".join(lines)


def console_summary(results: Dict[str, object], diagnosis: Dict[str, object]) -> str:
    """Short stdout summary printed by the CLI (full report goes to summary.md)."""
    metrics = results["metrics"]  # type: ignore[assignment]
    training_summary = results["training"]  # type: ignore[assignment]
    lines = [
        f"seed {results['seed']} | rows {results['dataset']['rows']} | "  # type: ignore[index]
        f"features {len(results['features'])} | parameters {results['architecture']['n_parameters']}",  # type: ignore[index]
        f"trained {int(training_summary['epochs_run'])} epochs, best epoch {int(training_summary['best_epoch'])}, "
        f"threshold {results['threshold']:.2f} (from validation)",
        f"train      acc {metrics['train']['accuracy']:.3f}  F1 {metrics['train']['f1']:.3f}  "
        f"AUC {metrics['train']['roc_auc']:.3f}",
        f"validation acc {metrics['validation']['accuracy']:.3f}  F1 {metrics['validation']['f1']:.3f}  "
        f"AUC {metrics['validation']['roc_auc']:.3f}",
        f"test       acc {metrics['test']['accuracy']:.3f}  F1 {metrics['test']['f1']:.3f}  "
        f"AUC {metrics['test']['roc_auc']:.3f}",
        f"diagnosis: {training_summary['verdict']} ({training_summary['verdict_reason']})",
    ]
    if isinstance(diagnosis.get("ablation"), dict):
        delta = diagnosis["ablation"]["delta"]  # type: ignore[index]
        lines.append(
            f"leakage ablation: test ROC-AUC {delta['test_roc_auc']:+.3f} if post-outcome columns are used"
        )
    return "\n".join(lines)
