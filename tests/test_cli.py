"""The command-line entry points must work as documented."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run(args, cwd=ROOT):
    return subprocess.run(
        [sys.executable, *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=300,
    )


def test_train_cli_writes_a_full_artifact_set(tmp_path):
    result = _run(
        [
            "train.py",
            "--results",
            str(tmp_path / "results"),
            "--data",
            str(tmp_path / "churn.csv"),
            "--epochs",
            "8",
            "--patience",
            "3",
            "--no-ablation",
            "--quiet",
        ]
    )
    assert result.returncode == 0, result.stderr
    results_dir = tmp_path / "results"
    assert (results_dir / "metrics.json").exists()
    assert (results_dir / "summary.md").exists()
    assert (results_dir / "run_output.txt").exists()
    assert (results_dir / "learning_curves.svg").exists()
    assert (results_dir / "model" / "mlp.npz").exists()

    payload = json.loads((results_dir / "metrics.json").read_text(encoding="utf-8"))
    assert payload["training_config"]["epochs"] == 8
    assert payload["metrics"]["validation"]["n"] == 320


def test_predict_cli_scores_the_example_customer(tmp_path):
    training = _run(
        [
            "train.py",
            "--results",
            str(tmp_path / "results"),
            "--data",
            str(tmp_path / "churn.csv"),
            "--epochs",
            "6",
            "--patience",
            "3",
            "--no-ablation",
            "--quiet",
        ]
    )
    assert training.returncode == 0, training.stderr

    prediction = _run(["predict.py", "--model-dir", str(tmp_path / "results" / "model")])
    assert prediction.returncode == 0, prediction.stderr
    assert "p(churn)" in prediction.stdout
    assert "decision" in prediction.stdout


def test_predict_cli_emits_json(tmp_path):
    training = _run(
        [
            "train.py",
            "--results",
            str(tmp_path / "results"),
            "--data",
            str(tmp_path / "churn.csv"),
            "--epochs",
            "6",
            "--patience",
            "3",
            "--no-ablation",
            "--quiet",
        ]
    )
    assert training.returncode == 0, training.stderr

    prediction = _run(
        [
            "predict.py",
            "--model-dir",
            str(tmp_path / "results" / "model"),
            "--row",
            "tenure_months=2",
            "monthly_charges=120",
            "late_payments_12m=3",
            "contract=month-to-month",
            "--json",
        ]
    )
    assert prediction.returncode == 0, prediction.stderr
    payload = json.loads(prediction.stdout)
    assert set(payload) == {"customer_id", "probability_churn", "threshold", "decision"}
    assert 0.0 <= payload["probability_churn"] <= 1.0
    assert payload["decision"] in {"churn", "retain"}


def test_predict_cli_rejects_an_unknown_field(tmp_path):
    prediction = _run(["predict.py", "--row", "not_a_field=1"])
    assert prediction.returncode != 0
    assert "unknown field" in prediction.stdout + prediction.stderr


def test_train_cli_rejects_a_bad_argument():
    result = _run(["train.py", "--epochs", "not-a-number"])
    assert result.returncode != 0
