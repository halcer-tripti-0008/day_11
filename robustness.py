"""CLI: rerun the experiment across several seeds and report the spread.

    python robustness.py
    python robustness.py --seeds 40 41 42 43 44
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src import config, robustness


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(robustness.DEFAULT_SEEDS))
    parser.add_argument("--results", type=Path, default=config.RESULTS_DIR)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    summary = robustness.seed_sweep(args.seeds, results_dir=args.results)

    print(f"{'seed':>6} {'best':>5} {'epochs':>7} {'thr':>5} {'val AUC':>8} {'val F1':>7} {'test AUC':>9} {'test F1':>8}")
    for row in summary["rows"]:
        print(
            f"{int(row['seed']):>6} {int(row['best_epoch']):>5} {int(row['epochs_run']):>7} "
            f"{row['threshold']:>5.2f} {row['validation_roc_auc']:>8.3f} {row['validation_f1']:>7.3f} "
            f"{row['test_roc_auc']:>9.3f} {row['test_f1']:>8.3f}"
        )
    print(
        f"\nvalidation ROC-AUC {summary['validation_roc_auc_mean']:.3f} "
        f"+/- {summary['validation_roc_auc_stdev']:.3f} | "
        f"test ROC-AUC {summary['test_roc_auc_mean']:.3f} +/- {summary['test_roc_auc_stdev']:.3f} | "
        f"test F1 {summary['test_f1_mean']:.3f}"
    )
    print(f"wrote {args.results / 'seed_sweep.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
