"""Dataset generation, leakage-aware splitting and train-only preprocessing.

The task is **customer churn** for a subscription business: from account and
usage data, predict whether a customer will cancel (``churned = 1``).

Two deliberate properties make the day's lessons testable:

1. ``total_charges`` contains missing values, so imputation is a real step.
2. ``churn_reason_code`` and ``retention_offer`` are recorded *after* a
   customer has cancelled.  They are shipped in the CSV so the invalid model
   can be reproduced, but :data:`src.config.LEAKAGE_COLUMNS` documents why the
   default pipeline refuses to use them.
"""

from __future__ import annotations

import csv
import hashlib
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import numpy as np

from . import config
from .rng import Rng

Row = Dict[str, str]


# ---------------------------------------------------------------------------
# Dataset generation
# ---------------------------------------------------------------------------
_CHURN_REASONS = ["price", "moved", "service_quality", "competitor"]


def generate_dataset(n_rows: int = config.DATASET_ROWS, seed: int = config.DATASET_SEED) -> List[Row]:
    """Create the churn dataset from an explicit, seeded latent model.

    The latent logit is a hand-written linear combination of the observed
    drivers, so the data has a real (nonlinear-in-probability but linear in
    log-odds) signal for the network to learn and a known ceiling.  Nothing
    about the label is random beyond the Bernoulli draw.
    """
    rng = Rng(seed)
    rows: List[Row] = []

    for index in range(n_rows):
        contract = str(rng.choice(["month-to-month", "one_year", "two_year"], [0.58, 0.24, 0.18]))
        payment = str(rng.choice(["electronic_check", "mailed_check", "bank_transfer", "credit_card"], [0.34, 0.22, 0.22, 0.22]))

        tenure_mean = {"month-to-month": 14.0, "one_year": 30.0, "two_year": 44.0}[contract]
        tenure = int(np.clip(rng.gamma(2.0, tenure_mean / 2.0), 1, 72))

        monthly_mean = {"month-to-month": 72.0, "one_year": 64.0, "two_year": 58.0}[contract]
        monthly = float(np.clip(rng.normal(monthly_mean, 16.0), 18.0, 130.0))

        services = int(rng.randint(1, 6))
        usage = float(max(0.0, rng.normal(28.0 + 6.0 * services, 12.0)))
        tickets = int(rng.poisson(0.9 + 0.08 * services))
        late = int(rng.poisson(0.7))

        total = tenure * monthly + float(rng.normal(0.0, 30.0))
        if rng.random() < 0.06:  # the billing export loses the running total
            total_value = ""
        else:
            total_value = f"{total:.2f}"

        logit = (
            -2.55
            + 0.036 * (monthly - 65.0)
            + 0.60 * (payment == "electronic_check")
            + 0.24 * late
            + 0.40 * tickets
            - 0.042 * (tenure - 28.0)
            + {"month-to-month": 1.05, "one_year": 0.0, "two_year": -0.95}[contract]
            - 0.015 * (usage - 30.0)
            + 0.08 * (services - 3.5)
        )
        probability = 1.0 / (1.0 + math.exp(-logit))
        churned = int(rng.random() < probability)

        # -- post-outcome fields (the leak) ---------------------------------
        reason_code = 0
        offer = 0
        if churned:
            reason_code = _CHURN_REASONS.index(str(rng.choice(_CHURN_REASONS))) + 1
            offer = int(rng.random() < 0.88)

        rows.append(
            {
                "customer_id": f"C{100000 + index}",
                "tenure_months": str(tenure),
                "monthly_charges": f"{monthly:.2f}",
                "total_charges": total_value,
                "num_services": str(services),
                "avg_monthly_usage_gb": f"{usage:.2f}",
                "support_tickets_90d": str(tickets),
                "late_payments_12m": str(late),
                "contract": contract,
                "payment_method": payment,
                "churn_reason_code": str(reason_code),
                "retention_offer": str(offer),
                "churned": str(churned),
            }
        )
    return rows


# ---------------------------------------------------------------------------
# CSV input/output
# ---------------------------------------------------------------------------
def write_csv(rows: Iterable[Row], path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=config.CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row[column] for column in config.CSV_COLUMNS})
    return path


def read_csv(path: Path) -> List[Row]:
    path = Path(path)
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        rows = [dict(row) for row in reader]
    if not rows:
        raise ValueError(f"{path} is empty")
    missing = [column for column in config.CSV_COLUMNS if column not in rows[0]]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    return rows


def ensure_dataset(path: Path = config.DATA_PATH, rows: int = config.DATASET_ROWS) -> List[Row]:
    """Load the committed CSV, generating it deterministically if absent."""
    path = Path(path)
    if not path.exists():
        write_csv(generate_dataset(rows), path)
    return read_csv(path)


def labels(rows: Sequence[Row]) -> np.ndarray:
    return np.array([int(row[config.TARGET_COLUMN]) for row in rows], dtype=np.int64)


def file_fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()[:16]


# ---------------------------------------------------------------------------
# Split
# ---------------------------------------------------------------------------
def stratified_split_indices(
    y: np.ndarray,
    seed: int = config.SEED,
    test_fraction: float = config.TEST_FRACTION,
    validation_fraction: float = config.VALIDATION_FRACTION,
) -> Dict[str, List[int]]:
    """Split index lists per class so every split keeps the churn rate.

    Splitting happens **before** any preprocessing is fitted: nothing computed
    from the validation or test rows can reach the training pipeline.
    """
    y = np.asarray(y)
    if not 0.0 < test_fraction < 1.0 or not 0.0 < validation_fraction < 1.0:
        raise ValueError("fractions must be inside (0, 1)")
    if test_fraction + validation_fraction >= 1.0:
        raise ValueError("test + validation fractions must leave a training set")

    rng = Rng(seed)
    splits: Dict[str, List[int]] = {"train": [], "validation": [], "test": []}

    for label in np.unique(y):
        class_indices = np.flatnonzero(y == label).tolist()
        rng.shuffle(class_indices)  # seeded, in place
        n = len(class_indices)
        n_test = max(1, int(round(n * test_fraction)))
        n_validation = max(1, int(round(n * validation_fraction)))
        if n_test + n_validation >= n:
            n_validation = max(1, n - n_test - 1)

        splits["test"].extend(class_indices[:n_test])
        splits["validation"].extend(class_indices[n_test : n_test + n_validation])
        splits["train"].extend(class_indices[n_test + n_validation :])

    for name in splits:
        splits[name] = sorted(splits[name])

    _assert_disjoint(splits)
    return splits


def _assert_disjoint(splits: Dict[str, Sequence[int]]) -> None:
    train = set(splits["train"])
    validation = set(splits["validation"])
    test = set(splits["test"])
    if train & validation or train & test or validation & test:
        raise AssertionError("split indices overlap")
    total = len(train) + len(validation) + len(test)
    if total != len(train | validation | test):
        raise AssertionError("split sizes do not add up")


def subset(rows: Sequence[Row], indices: Sequence[int]) -> List[Row]:
    return [rows[i] for i in indices]


def stratified_counts(y: np.ndarray, indices: Sequence[int]) -> Dict[str, float]:
    y_subset = np.asarray(y)[list(indices)]
    return {
        "n": int(y_subset.size),
        "positives": int(y_subset.sum()),
        "positive_rate": float(y_subset.mean()) if y_subset.size else 0.0,
    }


# ---------------------------------------------------------------------------
# Preprocessing (fitted on the training split only)
# ---------------------------------------------------------------------------
def _to_float(value: str) -> float:
    value = (value or "").strip()
    if value == "":
        return float("nan")
    return float(value)


@dataclass
class Preprocessor:
    """Median-impute -> standardise numerics, one-hot encode categoricals.

    ``fit`` stores only what it saw in the training rows: the median/mean/std
    of each numeric column and the category vocabulary of each categorical
    column.  A category that never appears in training becomes an all-zero
    one-hot block at transform time instead of silently shifting the input
    width.
    """

    numeric_features: Sequence[str] = tuple(config.NUMERIC_FEATURES)
    categorical_features: Sequence[str] = tuple(config.CATEGORICAL_FEATURES)
    stats_: Dict[str, Dict[str, float]] = field(default_factory=dict)
    categories_: Dict[str, List[str]] = field(default_factory=dict)
    missing_counts_: Dict[str, int] = field(default_factory=dict)

    # -- fitting ------------------------------------------------------------
    def fit(self, rows: Sequence[Row]) -> "Preprocessor":
        if not rows:
            raise ValueError("cannot fit preprocessing on zero rows")
        self.stats_ = {}
        self.categories_ = {}
        self.missing_counts_ = {}

        for column in self.numeric_features:
            raw = np.array([_to_float(row[column]) for row in rows], dtype=np.float64)
            observed = raw[~np.isnan(raw)]
            if observed.size == 0:
                raise ValueError(f"column {column!r} has no observed values in the training split")
            median = float(np.median(observed))
            filled = np.where(np.isnan(raw), median, raw)
            self.missing_counts_[column] = int(np.isnan(raw).sum())
            self.stats_[column] = {
                "median": median,
                "mean": float(filled.mean()),
                "std": float(filled.std()) if filled.std() > 0 else 1.0,
                "observed": int(observed.size),
            }

        for column in self.categorical_features:
            values = sorted({(row[column] or "").strip() for row in rows})
            if "" in values:
                values = [value for value in values if value]
            self.categories_[column] = values

        self._check_width()
        return self

    def _check_width(self) -> None:
        expected = len(self.numeric_features) + sum(
            len(values) for values in self.categories_.values()
        )
        if len(self.feature_names) != expected:
            raise AssertionError("feature name list does not match the encoded width")

    # -- transformation -----------------------------------------------------
    @property
    def feature_names(self) -> List[str]:
        names = list(self.numeric_features)
        for column in self.categorical_features:
            for value in self.categories_.get(column, []):
                names.append(f"{column}={value}")
        return names

    @property
    def n_features(self) -> int:
        return len(self.feature_names)

    def transform(self, rows: Sequence[Row]) -> np.ndarray:
        if not self.stats_:
            raise RuntimeError("fit must be called before transform")
        encoded = np.zeros((len(rows), self.n_features), dtype=np.float64)
        column = 0
        for name in self.numeric_features:
            stats = self.stats_[name]
            for row_index, row in enumerate(rows):
                value = _to_float(row[name])
                if np.isnan(value):
                    value = stats["median"]
                encoded[row_index, column] = (value - stats["mean"]) / stats["std"]
            column += 1

        for name in self.categorical_features:
            vocabulary = self.categories_[name]
            index_of = {value: position for position, value in enumerate(vocabulary)}
            for row_index, row in enumerate(rows):
                value = (row[name] or "").strip()
                position = index_of.get(value)
                if position is not None:
                    encoded[row_index, column + position] = 1.0
            column += len(vocabulary)

        if column != encoded.shape[1]:
            raise AssertionError("encoded column count drifted from the feature list")
        return encoded

    def fit_transform(self, rows: Sequence[Row]) -> np.ndarray:
        return self.fit(rows).transform(rows)

    # -- persistence --------------------------------------------------------
    def to_dict(self) -> Dict[str, object]:
        return {
            "numeric_features": list(self.numeric_features),
            "categorical_features": list(self.categorical_features),
            "stats": self.stats_,
            "categories": self.categories_,
            "missing_counts": self.missing_counts_,
            "feature_names": self.feature_names,
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, object]) -> "Preprocessor":
        preprocessor = cls(
            numeric_features=tuple(payload["numeric_features"]),
            categorical_features=tuple(payload["categorical_features"]),
        )
        preprocessor.stats_ = {k: dict(v) for k, v in dict(payload["stats"]).items()}
        preprocessor.categories_ = {k: list(v) for k, v in dict(payload["categories"]).items()}
        preprocessor.missing_counts_ = dict(payload.get("missing_counts", {}))
        return preprocessor
