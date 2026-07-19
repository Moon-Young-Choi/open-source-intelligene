# Model card — dynamic disclosure-to-market baseline

**Status:** pre-execution prototype verified; production runtime not validated<br>
**Performance claim:** none

## Intended use

This baseline is a research instrument for testing whether latent representations
learned from point-in-time DART filings and pre-entry FSC market paths improve
calibrated 1/3/5-session return-path forecasts. It is not an investment adviser,
trading signal, production risk model, or evidence of profitability.

## Inputs and exclusions

- Document input: every normalized DART paragraph/table cell plus native entry,
  DOM path, table, row, and column structure.
- Market input: 60 availability-gated sessions of raw open/high/low/close,
  volume, turnover, market capitalisation, and listed shares, plus observed masks.
- Not model features: report category, correction marker, receipt date, source
  hashes, issuer identity provenance, manually labelled events/sentiment, ratios,
  technical indicators, label bars, or any post-entry value.

## Architecture

The pinned KoBigBird adapter packs all block tokens into 4,096-position chunks,
fails on an explicit chunk budget instead of truncating, and reduces token states
back to ordered source blocks. The pinned PatchTST adapter returns pre-head patch
states from the historical market window. Learned candidate slots attend to DART
blocks, receive per-observation sigmoid gates, attend to market patches, and feed
a correlated Gaussian decoder with a positive-definite Cholesky scale for horizons
1/3/5. Sparsity and diversity losses are diagnostics with validation-selected
coefficients; slots have no assigned economic meaning.

## Revisions and environment

- KoBigBird code: `0d46da938def21fb8120b9a39a1aa52685353c5c`
- KoBigBird weights: `8a37e13f8166f9c9ffbd32c4040ef0d919406b66`
- PatchTST code: `204c21efe0b39603ad6e2ca640ef5896646ab1a9`
- Model environment: NumPy 2.2.6, safetensors 0.8.0, PyTorch 2.7.0 CPU,
  Transformers 4.57.1
- Verified baseline executable-code lock:
  `48ddf287dfaadb8c008f612d6a81c44abb6caf216e671a7fe387c6a6b092f97c`
  across 78 package/config/dependency inputs. The file-level manifest is
  `configs/executable-code-lock.json`; verification fails if it drifts. Every
  real run must still bind and persist the exact lock current at preregistration.

Both code forks carry Apache-2.0 license bytes. The KoBigBird model repository
revision does not declare weight-license metadata or contain a license file; the
project does not claim a right to redistribute those weights.

## Training and evaluation safeguards

`train_one_fold` accepts only train and validation batches. `ModelTrainingBatch`
rejects a final-test partition. Candidate selection rejects any non-validation
score and requires identical fold sets. Calibration fits only validation residuals.
The selected experiment records `K_max`, gate threshold, coefficients, exact
folds, source/build hashes, code/weight revisions, and that final test was not
accessed during selection.

## Forecast evidence

Each forecast card stores the model run/checkpoint/calibration IDs, source lock,
dataset build spec, calendar fingerprint, entry cutoff, full gate profile,
active-slot summary, correlated distribution parameters, top DART block pointers,
and top FSC channel/patch/date pointers. It stores hashes of evidence text, not
provider text or market rows. Artifact writers reject byte drift or unexpected
files in an existing immutable report directory.

## Current evidence and limitations

The only completed real-source dataset is the one-observation pilot in
`PILOT_DATA_CARD.md`. It validates parsing, source linkage, availability, identity,
context/label separation, and deterministic reconstruction only. It cannot support
training, calibration, walk-forward metrics, ablations, or replay conclusions.

Correction family lineage is not available from the index API contract. The
official DART filing viewer does expose explicit `select#family` receipt links;
the project now snapshots and locks that evidence separately. The fixed pilot
has a verified registry, but no full research corpus registry exists yet. The
evaluation API fails on every missing receipt, and no heuristic report-name
grouping is accepted.
