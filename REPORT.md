# Day 11 — Daily Report

**Program:** 30-Day ML/DL Foundation to GenAI Engineering
**Topic:** Deep Learning Fundamentals & ANN — a churn network built and verified from first principles
**Date:** 2026-12-18
**Deliverable:** `day_11/` — NumPy ANN, 145 passing tests, committed results, this report

---

## Topics learned

- **The shape contract of a forward pass.** A dense layer is only ever
  `(batch, n_in) @ (n_in, n_out) + (n_out,)`, and backprop mirrors it exactly
  (`dX = dZ @ W.T`, `dW = A_prev.T @ dZ`). Writing the shapes into the docstring and asserting them
  in code caught two real bugs that "trained fine" while being wrong.
- **Loss is a modelling decision, not a default.** A 0/1 target is a Bernoulli draw, so the likelihood
  is `p^y(1-p)^(1-y)` and the loss is binary cross-entropy. MSE on a sigmoid is not a proper scoring
  rule here and its gradient vanishes when the model is confidently wrong. Multi-class and regression
  get softmax+CE and MSE respectively; `LOSS_SELECTION` records the mapping in code.
- **Logits versus probabilities.** Numerically stable BCE takes logits and differentiates through its
  own sigmoid. Applying the sigmoid in the layer *and* again in the loss is the double-squash mistake
  that produces probabilities trapped in (0.5, 0.73).
- **Backpropagation is not learning.** Backprop computes `∂L/∂w`; Adam turns that into a step.
  Momentum, second-moment scaling and bias correction each have a distinct job.
- **Batch vs epoch vs checkpoint.** 64-row batches → 15 updates per epoch; validation loss selects the
  epoch-48 checkpoint, not the last epoch; patience 30 stopped the run at 78/300.
- **Leakage as a measurable failure mode.** Two post-outcome columns take test ROC-AUC from 0.819 to
  1.000. Being able to *show* the inflated number is more convincing than asserting the rule.
- **Reproducibility is a set of constraints, not a seed.** Own the RNG (`src/rng.py`), give each
  stochastic step its own stream, never rely on set/dict ordering or global state, and prove it by
  comparing final weights across runs.
- **Metric choice changes the threshold.** AUC is threshold-free, F1 is not; the F1-optimal threshold
  on 320 validation rows moved between 0.30 and 0.40 across seeds and cost up to 0.13 test F1.

## What I can explain without notes

- **The dimension trace.** 14 encoded features → 16 ReLU units (240 parameters) → 8 ReLU units (136)
  → 1 logit (9). 385 parameters total; a 64-row batch is `(64,14) → (64,16) → (64,8) → (64,1)`.
- **The gradient of this specific loss.** With `z` the logit and `y` the label, `dL/dz = (σ(z) - y)/n`.
  Everything upstream is just `dZ` pushed through each layer's transpose.
- **Why ReLU helps gradient flow.** Its derivative is 1 on the positive side, so gradients do not
  shrink layer by layer the way repeated sigmoid derivatives (at most 0.25) do. The price is dead
  units and a kink at 0 — which is also why the ReLU finite-difference test needs units off the kink.
- **Why validation loss, not training loss.** Training loss is the quantity being optimised, so it
  always improves; validation loss is the only unbiased early warning for memorisation, and it is what
  chooses the checkpoint and the threshold.
- **Why the split precedes preprocessing.** A median or mean computed over all rows encodes information
  from validation/test into training. The corrupted-test-rows test proves the fit is untouched.
- **Why the leaky model is worthless even at 1.000 AUC.** `churn_reason_code` and `retention_offer` are
  produced by the cancellation event, so at scoring time they do not exist — and their absence is
  itself informative, which is why "just impute them" is not a fix either.
- **Why 0.819 is not the number to quote.** Five seeds with fresh splits and fresh initialisations
  give 0.800 ± 0.016 validation and 0.799 ± 0.011 test ROC-AUC. The point estimate is a draw from that
  distribution.

## Implementation completed

- `src/nn.py` — dependency-free network core: `Dense` (forward/backward with cache), ReLU / sigmoid /
  softmax / tanh (with output-based or pre-activation-based derivatives), numerically stable
  `binary_cross_entropy_with_logits`, `softmax_cross_entropy_with_logits`, `mean_squared_error`,
  `MLP` (shape trace, flat parameter view, save/load, input×gradient attribution), `Adam`, and a
  central-difference gradient checker.
- `src/training.py` — explicit batch/epoch loop with seeded shuffling, per-epoch train and validation
  losses and metrics, best-checkpoint restore, early stopping with `min_delta`, and a curve diagnostic
  that compares the loss against the constant-predictor entropy instead of an arbitrary cut-off.
- `src/data.py` — seeded latent-model dataset generator, CSV IO with fingerprinting, stratified split
  with disjointness assertions, and a `Preprocessor` (median impute → standardise → one-hot with a
  train-only vocabulary) that serialises to JSON.
- `src/metrics.py` — accuracy, precision, recall, specificity, balanced accuracy, F1, confusion matrix,
  rank-based ROC-AUC with tie handling, log loss, Brier, 19-point threshold sweep and F1-maximising
  threshold selection. All written from their definitions; each has a hand-computed test.
- `src/experiment.py` — one function that owns the reported numbers, plus artifact writing
  (`metrics.json`, `history.csv`, `splits.json`, `shapes.md`, threshold sweep, model checkpoint,
  preprocessor JSON).
- `src/diagnose.py` — learning-curve SVGs, error inspection with `input × gradient` attribution and a
  diversified selection (most-confident and boundary cases of *both* error types), saved error table,
  and the leak ablation (same split/seed/architecture, only the two banned columns added).
- `src/svgplot.py` — small SVG line/bar writer, because the plotting extension is unavailable here.
- `src/rng.py` — the single, documented source of randomness (Mersenne Twister wrapper with the
  distributions the generator needs: normal, gamma, Poisson, weighted choice, shuffle).
- `src/report.py`, `train.py`, `predict.py`, `robustness.py` — console + markdown reporting, the
  training CLI, single-customer scoring from saved artifacts, and the 5-seed sweep.
- `tests/` — 145 tests across 12 modules, including numerical gradient checks, leakage isolation,
  determinism, CLI smoke tests and an explicit acceptance-criteria module.

## Tests / experiment results

- **Tests:** `145 passed` in ~10 s (`results/pytest_output.txt`). Notably:
  - gradient check on the real 14-16-8-1 network: `max |analytic - numeric| = 1.0e-10`;
  - same seed twice → identical metrics *and* identical weight vectors;
  - test rows replaced with garbage → preprocessing stats, threshold, curve and weights unchanged;
  - leaky variant → test ROC-AUC 1.000 vs clean 0.819.
- **Run (seed 42, 0.44 s):** stopped at epoch 78/300 (best epoch 48, validation loss 0.507).

| split | accuracy | precision | recall | F1 | ROC-AUC | log loss | Brier |
|---|---|---|---|---|---|---|---|
| train | 0.738 | 0.559 | 0.746 | 0.639 | 0.818 | 0.475 | 0.159 |
| validation | 0.713 | 0.529 | 0.730 | 0.613 | 0.785 | 0.507 | 0.171 |
| test | 0.731 | 0.551 | 0.760 | 0.639 | 0.819 | 0.478 | 0.158 |

  Threshold 0.35 (validation F1 optimum). Test confusion: TN 158, FP 62, FN 24, TP 76.
  Constant-predictor loss 0.620 → the network reduces training loss by 23.5%.
- **Seed sweep (40-44):** validation ROC-AUC 0.800 ± 0.016, test ROC-AUC 0.799 ± 0.011, test F1 0.602.
- **Ablation:** +0.181 test ROC-AUC and +0.351 test F1 from two post-outcome columns — the size of the
  gain is the size of the lie.
- **Error review:** 4 false positives + 2 false negatives + 3 correct examples, each with an
  attribution. False positives cluster on price (monthly charges 46-53% of the attribution);
  false negatives are loyal-looking accounts (tenure -0.95) whose friction signals were outweighed.

## One bug or challenge and its root cause

**Bug: the network "could not learn" — accuracy was stuck at the positive rate (0.311), F1 0.475, and
every probability sat between 0.5 and 0.73.**

*Root cause, in two layers.* The output `Dense` layer had `activation="sigmoid"`, so `MLP.forward`
returned `σ(z)` — a probability. The loss function is `binary_cross_entropy_with_logits`, which
expects logits and applies its own sigmoid, so training was optimising BCE over `σ(σ(z))`. That
composition is bounded in (0.5, 0.73): every prediction was above the 0.5 threshold, the model
predicted "churn" for everybody, accuracy collapsed to the base rate, and the AUC looked healthy
because the *ranking* survived while the calibration was destroyed. A second, related defect hid in
the backward pass: `Dense.backward` applied the activation derivative to a gradient that already came
from the loss, so the output-layer gradient was multiplied by `p(1-p)` twice over.

*Fix.* `forward()` now returns logits — the output layer is stored as a linear unit and the model
keeps `output_activation` for `predict_proba` only; `Dense.backward` takes `from_logits=True` for the
last layer so the activation derivative is applied exactly once, by the loss that owns it.

*How it was caught and how it stays caught.* The symptom (constant predictions) looked like a learning
rate problem, which is what made it dangerous. The decisive evidence was the gradient check:
`max |analytic - numeric| = 0.126` on a three-layer stack, and a finite difference of 0.0406 where the
closed form said 0.1366 for a single-logit model. `tests/test_gradients.py` now checks
`< 1e-7` on the real architecture plus a softmax head, and `tests/test_shapes.py` asserts that
`predict_proba` is the only place the sigmoid appears (the output layer's activation must be linear).

A smaller but instructive one: the first curve-diagnosis rule used an absolute loss cut-off (0.45) and
declared a perfectly healthy 0.47/0.51 model "underfitting". The fix was to compare against the
entropy of the base rate (0.620), which is the only meaningful reference for "is this loss high?".

## One design decision and why

**Ship the leaky columns in the dataset instead of quietly removing them, and re-train a leaky model
as a documented ablation.**

The easy option is to never include `churn_reason_code` and `retention_offer`. That hides the lesson:
a reviewer cannot tell whether the pipeline is careful or the dataset was simply easy. Keeping them
means (a) the default pipeline has to *know why* it drops them, which is written down in
`config.LEAKAGE_COLUMNS`; (b) the ablation produces a number — 0.819 → 1.000 test ROC-AUC — that makes
the cost of leakage concrete; and (c) a regression test can assert both directions: the clean feature
list never contains them, and the leaky one always gains more than 0.05 AUC (so if the generator ever
stops leaking, the test fails and the documentation gets updated rather than going stale).

The same "make it measurable" principle drove two other choices: the threshold is tuned only on
validation (and the fact that it shifts 0.30-0.40 across seeds is reported, not hidden), and the
architecture/hyperparameters were fixed before looking at test data, with the small lr/L2 grid scored
on validation only.

## Blocker and what I tried

**Blocker: the machine's application-control policy blocks compiled extensions.** `pandas`,
`scikit-learn` and `matplotlib` all fail with `ImportError: DLL load failed ... blocked by an
Application Control policy`, and `numpy.random`'s extension is blocked too. A fresh virtualenv
reproduced it, so it is machine policy, not a broken install.

What I tried, in order: (1) importing each library to map exactly what was unavailable — NumPy's core
(array, matmul, linalg, savez) works, only its RNG and the other packages' extensions are blocked;
(2) building a clean venv and installing `scikit-learn` fresh — same failure, confirming the policy;
(3) checking whether matplotlib had a pure-Python backend — `Agg` needs a compiled `_backend_agg`, so
no.

Resolution: treat it as a constraint and write the missing pieces. `src/rng.py` replaces
`numpy.random`, `src/nn.py` replaces the framework, `src/metrics.py` replaces the metric library, and
`src/svgplot.py` emits charts as SVG. The upside is that every number in the report is traceable to
this repository; the cost is no GPU, no autograd, and no library cross-check of the metrics (mitigated
by hand-computed tests in `tests/test_metrics.py`).

Secondary blocker: none of the seed sweep, the ablation or the curves were worth anything until the
double-sigmoid bug was fixed — for about an hour the honest conclusion was "the network is fine and
the data has no signal", which was wrong. The gradient check is what broke the tie.

## Tomorrow's plan

- **Regularisation depth:** dropout (with the train/eval mask handled explicitly) and compare it
  against the current L2 on the same validation protocol; quantify how much of the train/validation
  gap it removes on 960 rows.
- **Calibration:** reliability diagram and temperature scaling on the validation split, so a predicted
  0.68 can be read as a probability rather than a ranking.
- **Threshold as a decision problem:** replace F1-maximisation with an explicit cost matrix
  (missed churner vs wasted offer) and report the expected cost curve instead of one point.
- **Time-aware validation:** build a dated version of the dataset and split by cutoff date, to show
  the random-split estimate breaking down.
- **Optimiser comparison:** SGD + momentum versus Adam at matched epochs, recording steps-to-target
  rather than only final loss, to make the "why Adam" answer evidence-based.
- **Backlog:** replace the hand-written SVG writer with a proper plotting library on a machine where
  the extension is allowed; add a `--config` YAML path so the architecture can be swept without code
  edits.
