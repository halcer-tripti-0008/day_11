"""Shared fixtures.

The expensive fixtures (a trained model, a diagnosis bundle) are module scoped:
the pipeline is deterministic, so one run can serve every test that reads it.
"""

from __future__ import annotations

import pytest

from src import config, data, diagnose, experiment, training


@pytest.fixture(scope="session")
def rows():
    return data.generate_dataset()


@pytest.fixture(scope="session")
def labels(rows):
    return data.labels(rows)


@pytest.fixture(scope="session")
def splits(labels):
    return data.stratified_split_indices(labels, seed=config.SEED)


@pytest.fixture(scope="session")
def encoded(rows, splits):
    preprocessor = data.Preprocessor().fit(data.subset(rows, splits["train"]))
    return {
        "preprocessor": preprocessor,
        "X_train": preprocessor.transform(data.subset(rows, splits["train"])),
        "X_validation": preprocessor.transform(data.subset(rows, splits["validation"])),
        "X_test": preprocessor.transform(data.subset(rows, splits["test"])),
        "y_train": data.labels(data.subset(rows, splits["train"])),
        "y_validation": data.labels(data.subset(rows, splits["validation"])),
        "y_test": data.labels(data.subset(rows, splits["test"])),
    }


@pytest.fixture(scope="session")
def fast_training_config():
    """Small but representative: 60 epochs with early stopping."""
    return training.TrainingConfig(
        epochs=60,
        batch_size=64,
        learning_rate=0.005,
        l2=config.L2_PENALTY,
        patience=8,
        seed=config.SEED,
    )


@pytest.fixture(scope="session")
def results(rows, splits, fast_training_config):
    return experiment.run_experiment(
        data_path=config.DATA_PATH,
        results_dir=config.RESULTS_DIR,
        seed=config.SEED,
        training_config=fast_training_config,
        save=False,
    )


@pytest.fixture(scope="session")
def diagnosis(results, tmp_path_factory):
    # Diagnosis writes plots and CSVs, so it gets a scratch directory: the
    # committed results/ artifacts must come from the real `train.py` run.
    scratch = tmp_path_factory.mktemp("diagnosis")
    return diagnose.run_diagnosis(results, results_dir=scratch, with_ablation=True)
