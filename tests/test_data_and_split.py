"""Dataset integrity, the leakage-aware split and train-only preprocessing."""

from __future__ import annotations

import csv

import numpy as np
import pytest

from src import config, data


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
def test_generation_is_deterministic(rows):
    assert rows == data.generate_dataset()
    assert rows != data.generate_dataset(seed=config.DATASET_SEED + 1)


def test_generation_shape_and_balance(rows, labels):
    assert len(rows) == config.DATASET_ROWS == 1600
    assert 0.25 < labels.mean() < 0.40
    assert set(np.unique(labels)) == {0, 1}


def test_every_row_has_every_column(rows):
    for row in rows:
        assert set(row) == set(config.CSV_COLUMNS)
    assert len({row["customer_id"] for row in rows}) == len(rows)


def test_missing_values_exist_only_in_total_charges(rows):
    missing = {column: 0 for column in config.CSV_COLUMNS}
    for row in rows:
        for column, value in row.items():
            if value == "":
                missing[column] += 1
    assert missing["total_charges"] > 40
    assert sum(count for column, count in missing.items() if column != "total_charges") == 0


def test_leak_columns_are_outcome_dependent(rows):
    """The leak is real: post-outcome columns encode the label."""
    for row in rows:
        churned = int(row["churned"])
        reason = int(row["churn_reason_code"])
        offer = int(row["retention_offer"])
        if churned == 0:
            assert reason == 0 and offer == 0
        else:
            assert reason in (1, 2, 3, 4)
    assert sum(int(row["retention_offer"]) for row in rows) > 0


def test_csv_round_trip(tmp_path, rows):
    path = data.write_csv(rows, tmp_path / "churn.csv")
    loaded = data.read_csv(path)
    assert loaded == rows
    assert path.read_text(encoding="utf-8").splitlines()[0].split(",") == config.CSV_COLUMNS


def test_read_csv_rejects_a_missing_column(tmp_path, rows):
    path = tmp_path / "broken.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[c for c in config.CSV_COLUMNS if c != "churned"])
        writer.writeheader()
        writer.writerow({c: rows[0][c] for c in config.CSV_COLUMNS if c != "churned"})
    with pytest.raises(ValueError, match="missing columns"):
        data.read_csv(path)


def test_ensure_dataset_creates_the_file(tmp_path):
    path = tmp_path / "generated.csv"
    assert not path.exists()
    loaded = data.ensure_dataset(path, rows=50)
    assert path.exists() and len(loaded) == 50


def test_fingerprint_is_stable_and_content_dependent(tmp_path, rows):
    first = data.write_csv(rows, tmp_path / "a.csv")
    second = data.write_csv(rows, tmp_path / "b.csv")
    assert data.file_fingerprint(first) == data.file_fingerprint(second)
    changed = [dict(row) for row in rows]
    changed[0]["monthly_charges"] = "999.99"
    third = data.write_csv(changed, tmp_path / "c.csv")
    assert data.file_fingerprint(third) != data.file_fingerprint(first)


# ---------------------------------------------------------------------------
# Split
# ---------------------------------------------------------------------------
def test_split_is_disjoint_and_complete(labels, splits):
    train, validation, test = (set(splits[name]) for name in ("train", "validation", "test"))
    assert not (train & validation) and not (train & test) and not (validation & test)
    assert train | validation | test == set(range(labels.size))


def test_split_sizes_are_sixty_twenty_twenty(splits):
    assert len(splits["train"]) == 960
    assert len(splits["validation"]) == 320
    assert len(splits["test"]) == 320


def test_split_is_stratified(labels, splits):
    overall = labels.mean()
    for name in ("train", "validation", "test"):
        rate = labels[splits[name]].mean()
        assert abs(rate - overall) < 0.01, f"{name} churn rate {rate} drifted from {overall}"


def test_split_is_seeded(labels):
    first = data.stratified_split_indices(labels, seed=42)
    same = data.stratified_split_indices(labels, seed=42)
    other = data.stratified_split_indices(labels, seed=43)
    assert first == same
    assert first["test"] != other["test"]


def test_split_rejects_impossible_fractions(labels):
    with pytest.raises(ValueError):
        data.stratified_split_indices(labels, test_fraction=0.0)
    with pytest.raises(ValueError):
        data.stratified_split_indices(labels, test_fraction=0.6, validation_fraction=0.5)


def test_customer_ids_do_not_overlap_between_splits(rows, splits):
    ids = {name: {rows[index]["customer_id"] for index in indices} for name, indices in splits.items()}
    assert not (ids["train"] & ids["test"])
    assert not (ids["train"] & ids["validation"])
    assert not (ids["validation"] & ids["test"])


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------
def test_preprocessor_width_and_names(encoded):
    preprocessor = encoded["preprocessor"]
    assert preprocessor.n_features == 14
    assert encoded["X_train"].shape == (960, 14)
    assert encoded["X_validation"].shape[1] == encoded["X_test"].shape[1] == 14
    assert preprocessor.feature_names[:7] == config.NUMERIC_FEATURES
    assert preprocessor.feature_names[7] == "contract=month-to-month"


def test_no_leak_column_survives_preprocessing(encoded):
    names = " ".join(encoded["preprocessor"].feature_names)
    for column in config.LEAKAGE_COLUMNS:
        assert column not in names


def test_statistics_are_fitted_on_the_training_split_only(rows, splits):
    """A feature entirely determined by the validation/test rows must not move the stats."""
    training_rows = data.subset(rows, splits["train"])
    corrupted = [dict(row) for row in rows]
    for index in splits["validation"] + splits["test"]:
        corrupted[index]["monthly_charges"] = "9999.00"
        corrupted[index]["tenure_months"] = "-500"

    clean_fit = data.Preprocessor().fit(training_rows)
    corrupted_fit = data.Preprocessor().fit(data.subset(corrupted, splits["train"]))
    assert clean_fit.stats_ == corrupted_fit.stats_

    full_data_mean = np.mean([float(row["monthly_charges"]) for row in rows])
    assert abs(clean_fit.stats_["monthly_charges"]["mean"] - full_data_mean) > 1e-9


def test_missing_total_charges_is_imputed_with_the_training_median(encoded, rows, splits):
    preprocessor = encoded["preprocessor"]
    median = preprocessor.stats_["total_charges"]["median"]
    training_rows = data.subset(rows, splits["train"])
    observed = [float(row["total_charges"]) for row in training_rows if row["total_charges"] != ""]
    assert median == pytest.approx(float(np.median(observed)))

    row = dict(training_rows[0], total_charges="")
    encoded_row = preprocessor.transform([row])[0]
    index = preprocessor.feature_names.index("total_charges")
    stats = preprocessor.stats_["total_charges"]
    assert encoded_row[index] == pytest.approx((median - stats["mean"]) / stats["std"])


def test_numeric_features_are_standardised(encoded):
    matrix = encoded["X_train"][:, :7]
    np.testing.assert_allclose(matrix.mean(axis=0), 0.0, atol=1e-9)
    np.testing.assert_allclose(matrix.std(axis=0), 1.0, atol=1e-9)


def test_one_hot_blocks_have_exactly_one_active_column(encoded):
    preprocessor = encoded["preprocessor"]
    matrix = encoded["X_train"]
    names = preprocessor.feature_names
    for group, size in (("contract", 3), ("payment_method", 4)):
        columns = [index for index, name in enumerate(names) if name.startswith(f"{group}=")]
        assert len(columns) == size
        assert np.all(matrix[:, columns].sum(axis=1) == 1)


def test_unseen_category_becomes_an_all_zero_block(encoded, rows, splits):
    preprocessor = encoded["preprocessor"]
    row = dict(data.subset(rows, splits["test"])[0], contract="lifetime_deal")
    encoded_row = preprocessor.transform([row])
    columns = [index for index, name in enumerate(preprocessor.feature_names) if name.startswith("contract=")]
    assert encoded_row[0, columns].sum() == 0.0
    assert np.isfinite(encoded_row).all()


def test_transform_requires_fit():
    with pytest.raises(RuntimeError, match="fit must be called"):
        data.Preprocessor().transform([{"monthly_charges": "1"}])


def test_fit_requires_rows():
    with pytest.raises(ValueError):
        data.Preprocessor().fit([])


def test_preprocessor_serialisation_round_trip(encoded, rows, splits):
    preprocessor = encoded["preprocessor"]
    restored = data.Preprocessor.from_dict(preprocessor.to_dict())
    sample = data.subset(rows, splits["test"])[:25]
    np.testing.assert_allclose(restored.transform(sample), preprocessor.transform(sample))
    assert restored.feature_names == preprocessor.feature_names
