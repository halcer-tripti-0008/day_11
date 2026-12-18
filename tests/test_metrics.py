"""Metrics are checked against hand-computed values."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src import metrics

Y_TRUE = [0, 0, 1, 1, 1, 0, 1, 0]
Y_PRED = [0, 1, 1, 1, 0, 0, 1, 0]
# TN=3 (rows 0,5,7), FP=1 (row 1), FN=1 (row 4), TP=3 (rows 2,3,6)


def test_confusion_matrix_layout():
    matrix = metrics.confusion_matrix(Y_TRUE, Y_PRED)
    assert matrix.shape == (2, 2)
    assert matrix.tolist() == [[3, 1], [1, 3]]  # rows = actual, columns = predicted


def test_accuracy_precision_recall_f1():
    assert metrics.accuracy(Y_TRUE, Y_PRED) == pytest.approx(6 / 8)
    assert metrics.precision(Y_TRUE, Y_PRED) == pytest.approx(3 / 4)
    assert metrics.recall(Y_TRUE, Y_PRED) == pytest.approx(3 / 4)
    assert metrics.f1_score(Y_TRUE, Y_PRED) == pytest.approx(0.75)
    assert metrics.specificity(Y_TRUE, Y_PRED) == pytest.approx(3 / 4)
    assert metrics.balanced_accuracy(Y_TRUE, Y_PRED) == pytest.approx(0.75)


def test_metrics_handle_degenerate_predictions():
    assert metrics.precision([0, 1], [0, 0]) == 0.0
    assert metrics.recall([0, 0], [0, 0]) == 0.0
    assert metrics.f1_score([0, 0], [0, 0]) == 0.0


def test_confusion_matrix_counts_are_complete():
    matrix = metrics.confusion_matrix(Y_TRUE, Y_PRED)
    assert int(matrix.sum()) == len(Y_TRUE)
    assert int(matrix[0].sum()) == Y_TRUE.count(0)
    assert int(matrix[1].sum()) == Y_TRUE.count(1)


def test_roc_auc_matches_hand_computed_values():
    assert metrics.roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    assert metrics.roc_auc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == pytest.approx(0.0)
    # fully overlapping scores: every pair is a tie -> 0.5
    assert metrics.roc_auc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == pytest.approx(0.5)


def test_roc_auc_handles_ties_correctly():
    # positives score 0.4/0.6, negatives 0.4/0.2:
    # pairs: (0.4,0.4) tie .5, (0.4,0.2) win, (0.6,0.4) win, (0.6,0.2) win -> 3.5/4
    assert metrics.roc_auc([1, 0, 1, 0], [0.4, 0.4, 0.6, 0.2]) == pytest.approx(3.5 / 4)


def test_rank_is_threshold_free():
    labels = [0, 1, 1, 0]
    scores = [0.05, 0.15, 0.95, 0.35]
    # a monotone transformation must not change a ranking metric
    assert metrics.roc_auc(labels, scores) == pytest.approx(
        metrics.roc_auc(labels, [value**3 for value in scores])
    )


def test_roc_auc_rejects_single_class():
    assert math.isnan(metrics.roc_auc([1, 1, 1], [0.2, 0.5, 0.9]))


def test_log_loss_and_brier():
    # confident and correct -> small log loss; 0.5 forecasts -> log(2)
    assert metrics.log_loss([1, 0], [0.99, 0.01]) < 0.02
    assert metrics.log_loss([1, 0], [0.5, 0.5]) == pytest.approx(math.log(2))
    assert metrics.brier_score([1, 0], [1.0, 0.0]) == pytest.approx(0.0)
    assert metrics.brier_score([1, 0], [0.0, 1.0]) == pytest.approx(1.0)


def test_classification_metrics_bundle_is_self_consistent():
    probabilities = [0.1, 0.7, 0.9, 0.75, 0.2, 0.05, 0.8, 0.3]
    bundle = metrics.classification_metrics(Y_TRUE, probabilities, threshold=0.5)
    matrix = metrics.confusion_matrix(Y_TRUE, (np.array(probabilities) >= 0.5).astype(int))
    assert bundle["true_negative"] == matrix[0, 0]
    assert bundle["false_positive"] == matrix[0, 1]
    assert bundle["false_negative"] == matrix[1, 0]
    assert bundle["true_positive"] == matrix[1, 1]
    assert bundle["true_positive"] + bundle["true_negative"] == round(bundle["accuracy"] * bundle["n"])
    for key in ("accuracy", "precision", "recall", "f1", "roc_auc", "log_loss", "brier"):
        assert 0.0 <= bundle[key] <= 1.0


def test_threshold_changes_predictions():
    probabilities = [0.2, 0.4, 0.55, 0.9]
    labels = [0, 0, 1, 1]
    low = metrics.classification_metrics(labels, probabilities, 0.3)
    high = metrics.classification_metrics(labels, probabilities, 0.6)
    assert low["recall"] >= high["recall"]
    assert low["precision"] <= high["precision"]


def test_choose_threshold_maximises_f1_on_the_supplied_split():
    probabilities = [0.05, 0.2, 0.35, 0.45, 0.55, 0.6, 0.75, 0.9]
    labels = [0, 0, 0, 1, 0, 1, 1, 1]
    threshold, sweep = metrics.choose_threshold(labels, probabilities)
    best_f1 = max(row["f1"] for row in sweep)
    chosen = [row for row in sweep if row["threshold"] == threshold][0]
    assert chosen["f1"] == pytest.approx(best_f1)
    assert 0.0 < threshold < 1.0


def test_metrics_reject_mismatched_lengths():
    with pytest.raises(ValueError):
        metrics.accuracy([0, 1], [0])
    with pytest.raises(ValueError):
        metrics.roc_auc([0, 1], [0.1])


def test_metrics_reject_non_binary_labels():
    with pytest.raises(ValueError):
        metrics.roc_auc([0, 2], [0.1, 0.9])
