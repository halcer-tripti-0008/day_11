"""Configuration for the Day 11 ANN experiment.

Everything that can change a number in the results lives here: the seed, the
split, the feature specification, the network architecture and the optimizer
settings.  No module touches NumPy's global random state, so overriding
``seed`` here (or with ``--seed`` on the CLI) reproduces a run exactly.
"""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DATA_PATH = DATA_DIR / "churn.csv"
RESULTS_DIR = ROOT / "results"
MODEL_DIR = RESULTS_DIR / "model"

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEED = 42

# ---------------------------------------------------------------------------
# Dataset specification
# ---------------------------------------------------------------------------
ID_COLUMN = "customer_id"
TARGET_COLUMN = "churned"

#: Numeric model inputs.  ``total_charges`` ships with missing values on
#: purpose so the preprocessing pipeline has a real imputation step.
NUMERIC_FEATURES = [
    "tenure_months",
    "monthly_charges",
    "total_charges",
    "num_services",
    "avg_monthly_usage_gb",
    "support_tickets_90d",
    "late_payments_12m",
]

#: Categorical inputs, one-hot encoded after the split.
CATEGORICAL_FEATURES = [
    "contract",
    "payment_method",
]

#: Columns that describe the *outcome* of churn and therefore may only be
#: known after the label is.  They are present in the raw CSV to make the
#: leakage failure mode reproducible, and are dropped by the default pipeline.
LEAKAGE_COLUMNS = {
    "churn_reason_code": (
        "Recorded in the cancellation flow: 0 for retained customers, 1-4 for "
        "the cancelling reason. Only exists once the customer has already left."
    ),
    "retention_offer": (
        "Retention offer flag set by the save-desk after a cancellation call. "
        "Only churned customers were ever offered one."
    ),
}

#: Column order of the committed CSV.  The category vocabulary is *not* listed
#: here: it is learned from the training split so the encoding cannot depend on
#: a category that only appears in validation or test data.
CSV_COLUMNS = (
    [ID_COLUMN]
    + NUMERIC_FEATURES
    + CATEGORICAL_FEATURES
    + list(LEAKAGE_COLUMNS)
    + [TARGET_COLUMN]
)

#: Generated dataset size.  Small enough to train in seconds, big enough that
#: a 60/20/20 split leaves 320 rows for the untouched test set.
DATASET_ROWS = 1600
DATASET_SEED = 2026

# ---------------------------------------------------------------------------
# Split
# ---------------------------------------------------------------------------
TEST_FRACTION = 0.20
VALIDATION_FRACTION = 0.20
#: Fractions are taken relative to the remaining data, so the split is
#: 60% train / 20% validation / 20% test, stratified on the label.

# ---------------------------------------------------------------------------
# Architecture
# ---------------------------------------------------------------------------
#: Hidden layer widths; the input width is derived from the preprocessor and
#: the output layer is a single logit for binary classification.
HIDDEN_UNITS = [16, 8]
OUTPUT_ACTIVATION = "sigmoid"
HIDDEN_ACTIVATION = "relu"
INITIALISATION = "he_normal"

# ---------------------------------------------------------------------------
# Optimisation
# ---------------------------------------------------------------------------
EPOCHS = 300
BATCH_SIZE = 64
LEARNING_RATE = 0.005
ADAM_BETA1 = 0.9
ADAM_BETA2 = 0.999
ADAM_EPSILON = 1e-8
L2_PENALTY = 0.03
EARLY_STOPPING_PATIENCE = 30
EARLY_STOPPING_MIN_DELTA = 1e-4
#: Decision threshold is tuned on validation data only, never on test data.
TUNE_THRESHOLD = True

#: Loss for this task.  Binary target -> binary cross-entropy on logits.
LOSS = "binary_cross_entropy_with_logits"

# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
N_ERROR_EXAMPLES = 6
N_CORRECT_EXAMPLES = 3
