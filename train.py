"""CLI: train the churn ANN, diagnose it and write every artifact.

    python train.py                       # full run, seed 42
    python train.py --seed 7 --epochs 40  # different seed / shorter run
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src import config, data, diagnose, experiment, report, training


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=config.DATA_PATH, help="dataset CSV (generated if missing)")
    parser.add_argument("--results", type=Path, default=config.RESULTS_DIR, help="artifact directory")
    parser.add_argument("--seed", type=int, default=config.SEED, help="seed for split, init and shuffling")
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    parser.add_argument("--patience", type=int, default=config.EARLY_STOPPING_PATIENCE)
    parser.add_argument("--no-ablation", action="store_true", help="skip the leakage ablation (faster)")
    parser.add_argument("--quiet", action="store_true", help="do not print the summary")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    data.ensure_dataset(args.data)
    results = experiment.run_experiment(
        data_path=args.data,
        results_dir=args.results,
        seed=args.seed,
        training_config=training.TrainingConfig(
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            patience=args.patience,
            seed=args.seed,
        ),
    )
    diagnosis = diagnose.run_diagnosis(
        results, results_dir=args.results, seed=args.seed, with_ablation=not args.no_ablation
    )

    summary_markdown = report.render_report(results, diagnosis)
    console = report.console_summary(results, diagnosis)

    args.results.mkdir(parents=True, exist_ok=True)
    (args.results / "summary.md").write_text(summary_markdown, encoding="utf-8")
    (args.results / "run_output.txt").write_text(console + "\n\n" + summary_markdown, encoding="utf-8")
    (args.results / "run_config.json").write_text(
        json.dumps(
            {
                "data": str(args.data),
                "results": str(args.results),
                "seed": args.seed,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "learning_rate": args.lr,
                "patience": args.patience,
                "ablation": not args.no_ablation,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    if not args.quiet:
        print(console)
        print(f"\nwrote artifacts to {args.results}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
