"""Reproducibility: the same seed must reproduce every reported number."""

from __future__ import annotations

import json

import numpy as np

from src import config, experiment


def _comparable(payload):
    """Strip timings and timestamps, which are allowed to differ."""
    return {
        "metrics": payload["metrics"],
        "threshold": payload["threshold"],
        "training": {
            key: value for key, value in payload["training"].items() if key != "seconds"
        },
        "history": payload["history"],
        "features": payload["features"],
        "architecture": payload["architecture"],
    }


def test_two_runs_with_the_same_seed_are_identical(fast_training_config):
    first = experiment.run_experiment(
        results_dir=config.RESULTS_DIR, seed=42, training_config=fast_training_config, save=False
    )
    second = experiment.run_experiment(
        results_dir=config.RESULTS_DIR, seed=42, training_config=fast_training_config, save=False
    )
    assert _comparable(first) == _comparable(second)
    np.testing.assert_array_equal(first["model"].get_params(), second["model"].get_params())


def test_a_different_seed_changes_the_split_and_the_model(fast_training_config):
    first = experiment.run_experiment(
        results_dir=config.RESULTS_DIR, seed=42, training_config=fast_training_config, save=False
    )
    other = experiment.run_experiment(
        results_dir=config.RESULTS_DIR, seed=43, training_config=fast_training_config, save=False
    )
    assert first["splits"] != other["splits"]
    assert first["seed"] == 42 and other["seed"] == 43
    assert not np.array_equal(first["model"].get_params(), other["model"].get_params())


def test_seed_and_environment_are_recorded(tmp_path, fast_training_config):
    experiment.run_experiment(
        results_dir=tmp_path, seed=7, training_config=fast_training_config, save=True
    )
    payload = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert payload["seed"] == 7
    assert payload["training_config"]["shuffle_seed"] == 7
    assert payload["environment"]["python"]
    assert payload["environment"]["platform"]
    assert payload["environment"]["numpy"] == np.__version__
    assert payload["environment"]["generated_utc"].endswith("Z")
    assert payload["dataset"]["fingerprint"]


def test_seed_sweep_reports_a_stable_spread(tmp_path):
    from src import robustness

    summary = robustness.seed_sweep([40, 41], results_dir=tmp_path)
    assert len(summary["rows"]) == 2
    assert 0.7 < summary["validation_roc_auc_mean"] <= 1.0
    assert summary["validation_roc_auc_stdev"] >= 0.0
    assert (tmp_path / "seed_sweep.csv").exists()
    header = (tmp_path / "seed_sweep.csv").read_text(encoding="utf-8").splitlines()[0]
    assert header.startswith("seed,best_epoch,epochs_run,threshold")


def test_no_module_reaches_for_global_random_state():
    """A grep-style guard: nothing may call np.random or module-level random."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "src"
    offenders = []
    for path in root.glob("*.py"):
        text = path.read_text(encoding="utf-8")
        if "np.random" in text:
            offenders.append(f"{path.name}: np.random")
        if "import random" in text and path.name != "rng.py":
            offenders.append(f"{path.name}: import random")
    assert offenders == []
