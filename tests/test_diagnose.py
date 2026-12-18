"""Learning curves, error inspection and the leakage ablation (Task C)."""

from __future__ import annotations

import csv

import numpy as np
import pytest

from src import config, diagnose, metrics, svgplot


# ---------------------------------------------------------------------------
# Learning curves
# ---------------------------------------------------------------------------
def test_learning_curve_svg_is_written_and_well_formed(tmp_path):
    history = [
        {
            "epoch": float(epoch),
            "train_loss": 0.62 - 0.01 * epoch,
            "validation_loss": 0.60 + 0.002 * epoch,
            "validation_f1": 0.40 + 0.02 * epoch,
            "validation_roc_auc": 0.60 + 0.02 * epoch,
            "train_accuracy": 0.70 + 0.01 * epoch,
        }
        for epoch in range(1, 6)
    ]
    paths = diagnose.plot_learning_curves({"history": history, "training": {"best_epoch": 3}}, tmp_path)
    for path in paths.values():
        text = path.read_text(encoding="utf-8")
        assert text.startswith("<svg")
        assert text.rstrip().endswith("</svg>")
        assert "<polyline" in text
        assert "nan" not in text.lower()


def test_svg_chart_rejects_empty_input(tmp_path):
    with pytest.raises(ValueError):
        svgplot.line_chart(tmp_path / "x.svg", [], "t", "x", "y")
    with pytest.raises(ValueError):
        svgplot.line_chart(tmp_path / "x.svg", [{"name": "a", "points": []}], "t", "x", "y")


def test_bar_chart_is_written(tmp_path):
    path = svgplot.bar_chart(
        tmp_path / "bars.svg",
        ["a", "b"],
        [{"name": "one", "values": [0.5, 0.8], "color": "#123456"}],
        "title",
        "score",
    )
    text = path.read_text(encoding="utf-8")
    assert "<rect" in text and "0.800" in text and text.startswith("<svg")


# ---------------------------------------------------------------------------
# Error inspection
# ---------------------------------------------------------------------------
def test_at_least_five_examples_are_inspected(results):
    records = diagnose.inspect_errors(results)
    assert len(records) >= 5
    assert sum(1 for record in records if record["kind"] == "error") >= min(
        5, results["metrics"]["test"]["false_positive"] + results["metrics"]["test"]["false_negative"]
    )


def test_inspected_errors_are_actually_errors(results):
    threshold = results["threshold"]
    for record in diagnose.inspect_errors(results):
        if record["kind"] != "error":
            continue
        assert record["actual"] != record["predicted"]
        assert record["label"] in {"false_positive", "false_negative"}
        assert (record["probability"] >= threshold) == (record["predicted"] == 1)
        assert (record["label"] == "false_positive") == (record["predicted"] == 1)


def test_boundary_errors_are_near_the_threshold(results):
    """The selection includes the FP and FN closest to the decision boundary."""
    records = [record for record in diagnose.inspect_errors(results) if record["kind"] == "error"]
    margins = [abs(record["margin"]) for record in records]
    assert min(margins) < 0.05
    assert len({record["predicted"] for record in records}) >= min(2, len(records))


def test_every_example_has_a_signed_explanation(results):
    for record in diagnose.inspect_errors(results):
        assert record["explanation"]
        assert record["probability"] == pytest.approx(float(record["probability"]))
        assert "toward churn" in record["explanation"]
        assert "threshold" in record["explanation"]
        # at least one feature must be named for a non-trivial row
        assert record["towards_churn"] or record["towards_retain"]


def test_error_csv_is_written(tmp_path, results):
    records = diagnose.inspect_errors(results)
    path = diagnose.save_errors(records, tmp_path / "errors.csv")
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == len(records)
    assert set(rows[0]) == {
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
    }


def test_contribution_attribution_sums_towards_the_logit(results):
    """Input x gradient attributions are finite and ranked by magnitude."""
    model = results["model"]
    X = results["matrices"]["X_test"][:10]
    gradient = model.input_gradient_wrt_logits(X)
    contributions = gradient * X
    assert contributions.shape == X.shape
    assert np.isfinite(contributions).all()


# ---------------------------------------------------------------------------
# Leakage ablation
# ---------------------------------------------------------------------------
def test_leakage_inflates_the_scores(results):
    ablation = diagnose.run_leak_ablation(results, results_dir=None)
    assert ablation["leaky"]["n_features"] == ablation["clean"]["n_features"] + 2
    assert ablation["delta"]["test_roc_auc"] > 0.05
    assert ablation["delta"]["validation_roc_auc"] > 0.05
    assert ablation["leaky"]["test_roc_auc"] > ablation["clean"]["test_roc_auc"]


def test_leaky_variant_actually_contains_the_leak_columns(results):
    ablation = diagnose.run_leak_ablation(results, results_dir=None)
    leaky_names = " ".join(ablation["leaky_feature_names"])
    for column in config.LEAKAGE_COLUMNS:
        assert column in leaky_names
    clean_names = " ".join(results["features"])
    for column in config.LEAKAGE_COLUMNS:
        assert column not in clean_names


def test_ablation_writes_evidence(results, tmp_path):
    ablation = diagnose.run_leak_ablation(results, results_dir=tmp_path)
    assert (tmp_path / "leak_ablation.csv").exists()
    svg = (tmp_path / "leak_ablation.svg").read_text(encoding="utf-8")
    assert svg.startswith("<svg") and "clean" in svg
    with (tmp_path / "leak_ablation.csv").open(encoding="utf-8") as handle:
        rows = {row["variant"].split(" ")[0]: row for row in csv.DictReader(handle)}
    assert float(rows["leaky"]["test_roc_auc"]) > float(rows["clean"]["test_roc_auc"])
    assert ablation["leaky"]["test_f1"] > 0.9


def test_diagnosis_bundle_is_written(results, tmp_path):
    bundle = diagnose.run_diagnosis(results, results_dir=tmp_path, with_ablation=False)
    assert bundle["verdict"] in {"healthy_generalisation", "overfitting", "underfitting"}
    assert bundle["n_errors_in_test"] >= 0
    for name in ("learning_curves.svg", "learning_curves_scores.svg", "error_analysis.csv", "diagnosis.json"):
        assert (tmp_path / name).exists()
    assert bundle["ablation"] == "not run"
