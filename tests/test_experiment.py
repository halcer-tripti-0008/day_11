"""End-to-end experiment: artifacts, metric reporting and test-set isolation."""

from __future__ import annotations

import json

import numpy as np
import pytest

from src import config, experiment, training

REQUIRED_METRIC_KEYS = {
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "log_loss",
    "brier",
    "balanced_accuracy",
    "specificity",
    "true_positive",
    "true_negative",
    "false_positive",
    "false_negative",
    "threshold",
}


def test_results_report_training_and_validation_metrics(results):
    for split in ("train", "validation", "test"):
        payload = results["metrics"][split]
        assert REQUIRED_METRIC_KEYS <= set(payload)
        for key in REQUIRED_METRIC_KEYS - {"n", "positives"}:
            assert np.isfinite(payload[key])
        assert 0.0 <= payload["accuracy"] <= 1.0
        assert 0.0 <= payload["roc_auc"] <= 1.0
        assert payload["threshold"] == pytest.approx(results["threshold"])


def test_split_sizes_reach_the_report(results):
    assert results["split_summary"]["train"]["n"] == 960
    assert results["split_summary"]["validation"]["n"] == 320
    assert results["split_summary"]["test"]["n"] == 320
    assert sum(results["split_summary"][name]["n"] for name in ("train", "validation", "test")) == 1600


def test_threshold_comes_from_validation_not_test(results):
    validation = results["metrics"]["validation"]
    sweep = results["threshold_sweep"]
    best = max(row["f1"] for row in sweep)
    assert validation["f1"] == pytest.approx(best)
    assert results["threshold"] in [row["threshold"] for row in sweep]


def test_model_is_loaded_with_the_best_checkpoint(results, encoded):
    model = results["model"]
    validation_loss = training.evaluate_loss(model, encoded["X_validation"], encoded["y_validation"])
    assert validation_loss == pytest.approx(results["training"]["best_validation_loss"], abs=1e-9)


def test_architecture_matches_the_configuration(results):
    architecture = results["architecture"]
    assert architecture["layer_sizes"] == [14] + config.HIDDEN_UNITS + [1]
    assert architecture["n_parameters"] == 385
    assert len(architecture["shapes"]) == 3


def test_no_leakage_column_reaches_the_model(results):
    for column in config.LEAKAGE_COLUMNS:
        assert column not in " ".join(results["features"])
    assert results["dataset"]["leakage_columns_dropped"] == sorted(config.LEAKAGE_COLUMNS)


def test_preprocessing_and_training_ignore_test_rows(rows, splits, fast_training_config):
    """Corrupt every test row: the fit, the curves and the threshold must not move."""
    corrupted = [dict(row) for row in rows]
    for index in splits["test"]:
        corrupted[index]["monthly_charges"] = "9999.00"
        corrupted[index]["tenure_months"] = "-500"
        corrupted[index]["contract"] = "lifetime_deal"

    baseline = experiment.run_experiment(
        data_path=config.DATA_PATH, results_dir=config.RESULTS_DIR, seed=42,
        training_config=fast_training_config, save=False,
    )
    changed = experiment.run_experiment(
        data_path=config.DATA_PATH, results_dir=config.RESULTS_DIR, seed=42,
        training_config=fast_training_config, save=False, rows_override=corrupted,
    )

    assert changed["preprocessor"].stats_ == baseline["preprocessor"].stats_
    assert changed["preprocessor"].feature_names == baseline["preprocessor"].feature_names
    assert changed["threshold"] == pytest.approx(baseline["threshold"])
    assert changed["training"]["best_epoch"] == baseline["training"]["best_epoch"]
    assert changed["training"]["best_validation_loss"] == pytest.approx(
        baseline["training"]["best_validation_loss"], abs=1e-12
    )
    for before, after in zip(baseline["history"], changed["history"]):
        assert before == pytest.approx(after, abs=1e-12)
    np.testing.assert_array_equal(changed["model"].get_params(), baseline["model"].get_params())
    # only the test metrics are allowed to move
    assert changed["metrics"]["test"]["roc_auc"] != pytest.approx(baseline["metrics"]["test"]["roc_auc"])
    assert changed["metrics"]["train"] == pytest.approx(baseline["metrics"]["train"], abs=1e-12)


def test_artifacts_are_written_and_readable(tmp_path, fast_training_config):
    results = experiment.run_experiment(
        data_path=config.DATA_PATH,
        results_dir=tmp_path,
        seed=config.SEED,
        training_config=fast_training_config,
        save=True,
    )
    for name in (
        "metrics.json",
        "history.csv",
        "splits.json",
        "shapes.md",
        "threshold_sweep.csv",
        "model/mlp.npz",
        "model/preprocessor.json",
        "model/model_config.json",
    ):
        assert (tmp_path / name).exists(), f"missing artifact {name}"

    payload = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert payload["seed"] == config.SEED
    assert payload["task"]["loss"] == config.LOSS
    assert payload["metrics"]["validation"] == results["metrics"]["validation"]
    assert payload["environment"]["numpy"]
    assert payload["dataset"]["rows"] == 1600
    assert len(payload["feature_names"]) == 14
    assert payload["training"]["verdict"] in {"healthy_generalisation", "overfitting", "underfitting"}


def test_saved_model_reproduces_the_reported_predictions(tmp_path, results):
    from src import diagnose

    experiment.save_artifacts(results, tmp_path)
    model, preprocessor, model_config = diagnose.load_saved_model(tmp_path / "model")
    X = preprocessor.transform(results["rows"]["test"][:50])
    np.testing.assert_allclose(model.predict_proba(X), results["model"].predict_proba(
        results["matrices"]["X_test"][:50]
    ))
    assert model_config["threshold"] == pytest.approx(results["threshold"])


def test_history_csv_has_one_row_per_epoch(tmp_path, results):
    import csv

    experiment.save_artifacts(results, tmp_path)
    with (tmp_path / "history.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == len(results["history"])
    assert rows[0]["epoch"] == "1.000000"
    assert all(float(row["validation_loss"]) > 0 for row in rows)
