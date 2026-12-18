"""Score a single customer with the saved model.

    python predict.py
    python predict.py --row "tenure_months=2 monthly_charges=95 total_charges=190 num_services=2" \
                      "avg_monthly_usage_gb=12 support_tickets_90d=4 late_payments_12m=2" \
                      "contract=month-to-month payment_method=electronic_check"
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src import config, diagnose

DEFAULT_CUSTOMER = {
    "customer_id": "C-NEW",
    "tenure_months": "3",
    "monthly_charges": "92.40",
    "total_charges": "277.20",
    "num_services": "2",
    "avg_monthly_usage_gb": "14.5",
    "support_tickets_90d": "3",
    "late_payments_12m": "2",
    "contract": "month-to-month",
    "payment_method": "electronic_check",
    # post-outcome fields are accepted in the payload but never used as features
    "churn_reason_code": "0",
    "retention_offer": "0",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--row",
        nargs="*",
        default=[],
        metavar="KEY=VALUE",
        help="customer fields; missing fields fall back to the example customer",
    )
    parser.add_argument("--model-dir", type=Path, default=config.MODEL_DIR)
    parser.add_argument("--json", action="store_true", help="emit JSON instead of text")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    row = dict(DEFAULT_CUSTOMER)
    for item in args.row:
        if "=" not in item:
            raise SystemExit(f"expected KEY=VALUE, got {item!r}")
        key, value = item.split("=", 1)
        if key not in row:
            raise SystemExit(f"unknown field {key!r}")
        row[key] = value.strip()

    model, preprocessor, model_config = diagnose.load_saved_model(args.model_dir)
    X = preprocessor.transform([row])
    if X.shape[1] != model.layer_sizes[0]:
        raise SystemExit("saved model does not match the saved preprocessor")
    probability = float(model.predict_proba(X)[0])
    threshold = float(model_config["threshold"])
    decision = "churn" if probability >= threshold else "retain"

    payload = {
        "customer_id": row["customer_id"],
        "probability_churn": round(probability, 4),
        "threshold": threshold,
        "decision": decision,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"customer {payload['customer_id']}")
        print(f"  p(churn) = {probability:.4f}   threshold = {threshold:.2f}   decision = {decision.upper()}")
        print(f"  logit    = {float(model.predict_logits(X)[0, 0]):+.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
