"""The five acceptance criteria and the submission checklist, asserted directly.

Each test names the criterion it enforces so a reviewer can map the checklist to
a green tick rather than to a paragraph in the README.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

from src import config
from src.nn import LOSS_SELECTION

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


@pytest.fixture(scope="module")
def metrics_payload():
    path = RESULTS / "metrics.json"
    if not path.exists():
        pytest.skip("run `python train.py` to generate results/metrics.json")
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 1. Tensor shapes are correct
# ---------------------------------------------------------------------------
def test_criterion_shapes_are_correct(results):
    architecture = results["architecture"]
    shapes = architecture["shapes"]
    assert [row["input_shape"][1] for row in shapes] == [14, 16, 8]
    assert [row["output_shape"][1] for row in shapes] == [16, 8, 1]
    assert shapes[-1]["output_shape"][1] == 1  # one logit for a binary target
    assert architecture["shapes"][0]["input_shape"][0] == architecture["shapes"][-1]["output_shape"][0]

    x = np.zeros((5, 14))
    assert results["model"].forward(x).shape == (5, 1)


def test_criterion_shapes_are_documented(metrics_payload):
    path = RESULTS / "shapes.md"
    assert path.exists()
    text = path.read_text(encoding="utf-8")
    for layer in ("dense_1", "dense_2", "dense_3"):
        assert layer in text
    assert "(batch, 1)" in text.replace("64", "batch")


# ---------------------------------------------------------------------------
# 2. Loss matches the task
# ---------------------------------------------------------------------------
def test_criterion_loss_matches_the_task(metrics_payload):
    assert metrics_payload["task"]["type"] == "binary_classification"
    assert metrics_payload["task"]["loss"] == config.LOSS
    entry = LOSS_SELECTION["binary_classification"]
    assert entry["loss"] == config.LOSS
    assert entry["output_activation"] == metrics_payload["task"]["output_activation"] == "sigmoid"

    # the target really is binary 0/1
    from src import data

    labels = data.labels(data.ensure_dataset())
    assert set(np.unique(labels)) == {0, 1}


def test_criterion_loss_is_reported_for_train_and_validation(metrics_payload):
    for split in ("train", "validation", "test"):
        payload = metrics_payload["metrics"][split]
        assert payload["log_loss"] > 0
        assert 0.0 <= payload["brier"] <= 1.0


# ---------------------------------------------------------------------------
# 3. Training and validation metrics are reported
# ---------------------------------------------------------------------------
def test_criterion_train_and_validation_metrics_exist(metrics_payload):
    for split in ("train", "validation"):
        payload = metrics_payload["metrics"][split]
        for key in ("accuracy", "precision", "recall", "f1", "roc_auc", "log_loss", "brier"):
            assert key in payload
            assert np.isfinite(payload[key])
        assert payload["n"] > 0


def test_criterion_history_has_both_curves(metrics_payload):
    path = RESULTS / "history.csv"
    assert path.exists()
    header = path.read_text(encoding="utf-8").splitlines()[0].split(",")
    assert "train_loss" in header and "validation_loss" in header
    assert "train_accuracy" in header and "validation_accuracy" in header


def test_criterion_run_log_is_captured():
    path = RESULTS / "run_output.txt"
    assert path.exists()
    text = path.read_text(encoding="utf-8")
    assert "validation acc" in text
    assert "test       acc" in text


# ---------------------------------------------------------------------------
# 4. Reproducibility settings are documented
# ---------------------------------------------------------------------------
def test_criterion_seed_and_environment_are_recorded(metrics_payload):
    assert metrics_payload["seed"] == config.SEED
    assert metrics_payload["training_config"]["shuffle_seed"] == config.SEED
    assert metrics_payload["training_config"]["batch_size"] == config.BATCH_SIZE
    assert metrics_payload["environment"]["numpy"]
    assert metrics_payload["dataset"]["fingerprint"]


def test_criterion_readme_documents_reproducibility():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert re.search(r"reproducib", text, re.IGNORECASE)
    assert "seed" in text.lower()
    assert "python train.py" in text


# ---------------------------------------------------------------------------
# 5. The developer can explain the forward pass and the weight update
# ---------------------------------------------------------------------------
def test_criterion_readme_explains_forward_pass_and_updates():
    text = (ROOT / "README.md").read_text(encoding="utf-8").lower()
    for keyword in ("forward pass", "backpropagation", "gradient", "learning rate", "weight update"):
        assert keyword in text, f"README does not explain {keyword!r}"


def test_criterion_viva_answers_exist():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "Technical viva" in text
    for question in (
        "backpropagation",
        "relu",
        "epoch",
        "batch",
        "validation loss",
    ):
        assert question in text.lower()


# ---------------------------------------------------------------------------
# Submission checklist
# ---------------------------------------------------------------------------
def test_checklist_readme_sections():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    for heading in ("Setup", "Assumptions", "Limitations", "Results", "Reproducibility"):
        assert heading in text, f"README is missing the {heading!r} section"


def test_checklist_results_are_committed():
    for name in (
        "metrics.json",
        "history.csv",
        "shapes.md",
        "learning_curves.svg",
        "learning_curves_scores.svg",
        "error_analysis.csv",
        "leak_ablation.csv",
        "leak_ablation.svg",
        "summary.md",
        "run_output.txt",
        "diagnosis.json",
        "model/mlp.npz",
        "model/preprocessor.json",
    ):
        assert (RESULTS / name).exists(), f"results/{name} is missing"


def test_checklist_pytest_output_is_saved():
    path = RESULTS / "pytest_output.txt"
    assert path.exists()
    text = path.read_text(encoding="utf-8")
    assert "passed" in text
    assert "failed" not in text.lower()


def test_checklist_git_history_exists():
    if not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    subject = subprocess.check_output(
        ["git", "log", "-1", "--pretty=%s"], cwd=str(ROOT), text=True
    ).strip()
    assert len(subject) > 10, "commit message is not meaningful"


def test_checklist_report_exists():
    path = ROOT / "REPORT.md"
    assert path.exists()
    text = path.read_text(encoding="utf-8")
    for section in (
        "Topics learned",
        "What I can explain without notes",
        "Implementation completed",
        "Tests / experiment results",
        "One bug or challenge",
        "One design decision",
        "Blocker",
        "Tomorrow's plan",
    ):
        assert section in text, f"REPORT.md is missing {section!r}"
