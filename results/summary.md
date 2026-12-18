# Day 11 run summary - churn ANN

Seed **42** · dataset `churn.csv` (1600 rows, 0.312 churn rate) · total run time 0.453 s

Task: **binary_classification** · loss `binary_cross_entropy_with_logits` · output activation `sigmoid` · decision threshold **0.35** (tuned on validation only)

## 1. Data and split

| split | rows | positives | churn rate | share |
| --- | --- | --- | --- | --- |
| train | 960 | 299 | 0.311 | 0.600 |
| validation | 320 | 100 | 0.312 | 0.200 |
| test | 320 | 100 | 0.312 | 0.200 |

Split is stratified on the label and drawn before any preprocessing is fitted. `customer_id` is never a feature.

Dropped as post-outcome (leakage):

- `churn_reason_code` - Recorded in the cancellation flow: 0 for retained customers, 1-4 for the cancelling reason. Only exists once the customer has already left.
- `retention_offer` - Retention offer flag set by the save-desk after a cancellation call. Only churned customers were ever offered one.

## 2. Architecture and shapes

`[14, 16, 8, 1]` · hidden `relu` · output `sigmoid` · init `he_normal` · 385 parameters

| layer | activation | input | weights | bias | output | params |
| --- | --- | --- | --- | --- | --- | --- |
| dense_1 | relu | (64, 14) | (14, 16) | (16,) | (64, 16) | 240 |
| dense_2 | relu | (64, 16) | (16, 8) | (8,) | (64, 8) | 136 |
| dense_3 | sigmoid | (64, 8) | (8, 1) | (1,) | (64, 1) | 9 |

Loss/task pairing (why binary cross-entropy):

| task | output activation | loss | targets |
| --- | --- | --- | --- |
| binary_classification | sigmoid | binary_cross_entropy_with_logits | one 0/1 column |
| multi_class_classification | softmax | softmax_cross_entropy_with_logits | one integer class index per row |
| regression | linear | mean_squared_error | one real-valued column |

## 3. Training

- epochs run: **78** of 300 (early stopping: yes)
- best epoch by validation loss: **48** (validation loss 0.5073)
- final train loss 0.4743 vs validation loss 0.5108 (gap +0.0365)
- constant-predictor reference loss 0.6203 -> the network reduces training loss by 23.5%
- final train accuracy 0.746 vs validation accuracy 0.734
- fit time 0.366 s
- diagnosis: **healthy_generalisation** - training and validation loss stay within 0.037 of each other (train 0.474, validation 0.511) and both beat the constant-predictor loss 0.620, so the model is neither starving nor memorising.

## 4. Metrics

| split | n | churn rate | accuracy | precision | recall | F1 | ROC-AUC | log loss | Brier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 960 | 0.311 | 0.738 | 0.559 | 0.746 | 0.639 | 0.818 | 0.475 | 0.159 |
| validation | 320 | 0.312 | 0.713 | 0.529 | 0.730 | 0.613 | 0.785 | 0.507 | 0.171 |
| test | 320 | 0.312 | 0.731 | 0.551 | 0.760 | 0.639 | 0.819 | 0.478 | 0.158 |

Test confusion matrix (actual rows / predicted columns): TN 158, FP 62, FN 24, TP 76.

## 5. Error inspection (6 errors + 3 representative hits)

| # | customer | actual | predicted | p(churn) | explanation |
| --- | --- | --- | --- | --- | --- |
| 1 | C100419 | 0 | 1 | 0.680 | p(churn)=0.680 vs threshold 0.35; toward churn: monthly_charges +0.105 (49%), tenure_months +0.033 (15%), contract=month-to-month +0.033 (15%); toward retention: payment_method=bank_transfer -0.011 (5%) |
| 2 | C100263 | 1 | 0 | 0.026 | p(churn)=0.026 vs threshold 0.35; toward churn: support_tickets_90d +0.164 (7%); toward retention: tenure_months -0.954 (40%), total_charges -0.511 (22%), monthly_charges -0.336 (14%) |
| 3 | C100948 | 0 | 1 | 0.350 | p(churn)=0.350 vs threshold 0.35; toward churn: tenure_months +0.574 (19%), contract=month-to-month +0.406 (13%), total_charges +0.379 (13%); toward retention: monthly_charges -1.009 (33%), avg_monthly_usage_gb -0.100 (3%), payment_method=credit_card -0.080 (3%) |
| 4 | C101099 | 1 | 0 | 0.347 | p(churn)=0.347 vs threshold 0.35; toward churn: contract=month-to-month +0.406 (23%), tenure_months +0.328 (18%), total_charges +0.203 (11%); toward retention: avg_monthly_usage_gb -0.293 (16%), late_payments_12m -0.120 (7%), monthly_charges -0.091 (5%) |
| 5 | C100726 | 0 | 1 | 0.680 | p(churn)=0.680 vs threshold 0.35; toward churn: monthly_charges +0.143 (46%), contract=month-to-month +0.049 (16%), tenure_months +0.040 (13%); toward retention: support_tickets_90d -0.013 (4%) |
| 6 | C100874 | 0 | 1 | 0.673 | p(churn)=0.673 vs threshold 0.35; toward churn: monthly_charges +0.327 (53%), contract=month-to-month +0.098 (16%), tenure_months +0.085 (14%); toward retention: payment_method=credit_card -0.024 (4%), avg_monthly_usage_gb -0.017 (3%) |

Representative correct predictions:

| customer | actual | predicted | p(churn) |
| --- | --- | --- | --- |
| C101325 | 1 | 1 | 0.352 |
| C101388 | 0 | 0 | 0.011 |
| C101581 | 0 | 0 | 0.010 |

## 6. Leakage ablation

Same rows, same split, same seed and architecture. The only change is that `churn_reason_code` and `retention_offer` - recorded after the outcome - are handed to the model.

| variant | features | val ROC-AUC | val F1 | test ROC-AUC | test F1 | test accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| clean (leakage columns dropped) | 14 | 0.785 | 0.613 | 0.819 | 0.639 | 0.731 |
| leaky (churn_reason_code + retention_offer included) | 16 | 1.000 | 1.000 | 1.000 | 0.990 | 0.994 |

The leaky model gains **+0.181 test ROC-AUC** and **+0.351 test F1** over the honest one. That gain is not skill: those columns exist only because the customer already cancelled, so in production they are unknown at scoring time and the model would collapse.

## 7. Artifacts

- `results/metrics.json`
- `results/history.csv`
- `results/shapes.md`
- `results/learning_curves.svg`
- `results/learning_curves_scores.svg`
- `results/threshold_sweep.csv`
- `results/error_analysis.csv`
- `results/leak_ablation.csv`
- `results/leak_ablation.svg`
- `results/diagnosis.json`
- `results/model/mlp.npz`
- `results/model/preprocessor.json`
