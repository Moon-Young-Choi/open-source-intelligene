# Chronological evaluation protocol

## Fold construction

Every observation is placed on the observed-session axis by entry session and
label-end session. A fold has expanding train data, a validation window, a fixed
session embargo, and a sealed test window. Train labels must end strictly before
the validation start minus the purge. Validation labels must end before the test
start. The same correction family cannot occur across train/validation/test.

Correction families must come from an exact source-derived registry containing a
lineage artifact SHA-256 and derivation policy. The current DART index correction
marker is not lineage; unresolved receipts stop evaluation.

## Selection and calibration

All candidates use identical validation folds. The selection objective is a
predeclared weighted combination of Gaussian NLL, calibration error, and optional
log compute cost. The selector rejects train or test scores. It selects finite
`K_max` as a compute/capacity bound, not a semantic or fixed active-slot count.

After selection, horizon-wise conformal scale multipliers are fit from validation
standardized residuals. The fixed multipliers are then applied to sealed-test
forecasts. Reported metrics are marginal Gaussian NLL, Gaussian CRPS, central
interval coverage/error, direction accuracy, and rank information coefficient.

## Required ablations

The full model is compared on identical sealed-test folds and samples with:

1. document only;
2. market only;
3. document structure removed while retaining ordered text; and
4. train-only timing shuffle using a deterministic no-fixed-point permutation.

Every ablation is retrained. Test observations are never shuffled into training.

## Replay baseline

The initial replay is long-only because borrow availability and short-sale
constraints are not present in the source contract. Before sealed-test access,
the experiment fixes gross capital, maximum names, per-name fraction, turnover
participation, entry/exit fees, two-way slippage, and square-root impact. Only
positive-score, tradable observations enter. Positions are capped by both capital
and source turnover capacity; halt/untradable observations are explicit exclusions.

Replay PnL is downstream of predictive metrics and is never used to select the
model. A later short or portfolio optimiser requires a new execution contract.
