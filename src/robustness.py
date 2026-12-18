"""Seed sweep: is the reported score a property of the data or of one lucky seed?

Five seeds change the split *and* the initialisation, which is a harsher test
than re-running the same split with different weights.  The answer is written to
``results/seed_sweep.csv`` and summarised (mean / spread) on stdout.
"""

from __future__ import annotations

import csv
import statistics
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from . import config, experiment

DEFAULT_SEEDS = [40, 41, 42, 43, 44]


def seed_sweep(
    seeds: Sequence[int] = DEFAULT_SEEDS,
    results_dir: Optional[Path] = None,
) -> Dict[str, object]:
    rows: List[Dict[str, float]] = []
    for seed in seeds:
        results = experiment.run_experiment(
            results_dir=Path(results_dir or config.RESULTS_DIR),
            seed=seed,
            save=False,
        )
        rows.append(
            {
                "seed": float(seed),
                "best_epoch": results["training"]["best_epoch"],  # type: ignore[index]
                "epochs_run": results["training"]["epochs_run"],  # type: ignore[index]
                "threshold": results["threshold"],  # type: ignore[dict-item]
                "train_roc_auc": results["metrics"]["train"]["roc_auc"],  # type: ignore[index]
                "validation_roc_auc": results["metrics"]["validation"]["roc_auc"],  # type: ignore[index]
                "validation_f1": results["metrics"]["validation"]["f1"],  # type: ignore[index]
                "test_roc_auc": results["metrics"]["test"]["roc_auc"],  # type: ignore[index]
                "test_f1": results["metrics"]["test"]["f1"],  # type: ignore[index]
                "test_accuracy": results["metrics"]["test"]["accuracy"],  # type: ignore[index]
            }
        )

    summary = {
        "seeds": list(seeds),
        "validation_roc_auc_mean": statistics.fmean(row["validation_roc_auc"] for row in rows),
        "validation_roc_auc_stdev": statistics.pstdev(row["validation_roc_auc"] for row in rows),
        "test_roc_auc_mean": statistics.fmean(row["test_roc_auc"] for row in rows),
        "test_roc_auc_stdev": statistics.pstdev(row["test_roc_auc"] for row in rows),
        "test_f1_mean": statistics.fmean(row["test_f1"] for row in rows),
        "rows": rows,
    }

    if results_dir is not None:
        path = Path(results_dir) / "seed_sweep.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            for row in rows:
                writer.writerow({key: f"{value:.6f}" for key, value in row.items()})
        summary["path"] = str(path)
    return summary
