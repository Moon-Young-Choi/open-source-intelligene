# Current project state

**Last updated:** 2026-07-19 13:15 KST<br>
**Authority:** mutable handoff snapshot. `PROJECT_CHARTER.md` governs the research,
`IMPLEMENTATION_GOAL.md` defines the strict G0–G12 gates, `DECISIONS.md` records
durable choices, and `WORKLOG.md` is the append-only history.

## Current phase

**G1 — master preregistration.** G0 is frozen by the local prototype-baseline
commit containing this snapshot. Do not push or publish it as a performance
result. The historical G1–G8 labels in older records name narrower implementation
phases and do not mean that the current strict G1–G8 research gates are complete.

The repository is a verified **pre-execution contract prototype**. It has not run
a meaningful real-corpus model fit, validation candidate selection, calibration,
final pre-test refit, or sealed-test opening. It makes no performance or
profitability claim.

## G0 reproducible baseline

- Parent commit before the baseline:
  `780d208eb0e674aa5cf1bc3e285ef1ea116cc430`.
- Exact runtime: Windows 11 x86-64, CPython 3.12.13, pip 25.0.1,
  setuptools 83.0.0, wheel 0.47.0, NumPy 2.2.6, PyTorch 2.7.0 CPU,
  Transformers 4.57.1, safetensors 0.8.0, pytest 9.1.1, Ruff 0.15.22.
- `requirements.lock` SHA-256:
  `c1c1cec6418c0a2abc0aeb34c0f394b857982cdd447c438cb42958dbc4913838`.
- `configs/executable-code-lock.json` binds 78 package/config/dependency inputs;
  tree SHA-256:
  `48ddf287dfaadb8c008f612d6a81c44abb6caf216e671a7fe387c6a6b092f97c`.
- A disposable short-path environment installed only hash-locked binary
  distributions, built the editable project without dependency resolution or
  build isolation, passed `pip check`, verified both pinned forks, passed Ruff,
  and passed all **162 tests**. The temporary drive mapping was removed.
- Local Git has `core.longpaths=true`. The host still has Windows long paths
  disabled, so `docs/REPRODUCIBILITY.md` remains the required short-path runbook.
- KoBigBird adjacent source is clean at
  `0d46da938def21fb8120b9a39a1aa52685353c5c`; PatchTST is clean at
  `204c21efe0b39603ad6e2ca640ef5896646ab1a9`. Both audited LICENSE files hash to
  `1eb85fc97224598dad1852b5d6483bbcf0aa8608790dcc657a5a2a761ae9c8c6`.
- The pinned KoBigBird model-repository revision is
  `8a37e13f8166f9c9ffbd32c4040ef0d919406b66`. Its exact tokenizer/weight file
  hashes and weight-use/redistribution terms remain unresolved. No weight is
  tracked or approved for redistribution.
- Credential-value, ignored-zone, raw/provider-data, large-file, and binary
  scans found no releasable secret/raw/weight artifact in the baseline candidate.
  `.env`, raw/bronze/silver data, checkpoints, weights, and sealed artifacts stay
  ignored.

## Preserved source and point-in-time prototype

- OpenDART corporation-code, index, original-document, normalization, immutable
  raw/silver linkage, and structural block contracts are implemented.
- FSC Stock Price Information is the only market-price provider. Pagination,
  complete KOSPI/KOSDAQ day evidence, same-row identity, nominal-price basis,
  availability timestamps, and strict pre-entry market context are implemented.
- Exact `SourceLockV1`/`CorpusSourceLockV1`, strict artifact restoration, and a
  credential-free deterministic dataset writer are implemented and synthetic
  regression tested.
- A one-observation real pilot proves mechanical source, availability, identity,
  correction-lineage, input/label separation, and byte-identical rebuild
  behavior only. It is ineligible for training, calibration, metrics, or claims.
- Result-independent `CorpusPlanV1`, request-before-dispatch budgeting, resumable
  collection, and exact failure accounting exist, but no concrete strict-G1
  execution plan or full research corpus has been frozen.
- Official DART viewer `select#family` receipt links are the only accepted
  correction-family source. One pilot lineage is locked; no complete real-corpus
  registry exists.

## Preserved model and evaluation prototype

- Lossless KoBigBird chunk planning, a PatchTST pre-head adapter, mask-aware raw
  channel normalization, input-conditioned gated slots, cross-modal fusion, and
  a correlated Gaussian 1/3/5-session decoder are synthetic-tested.
- Deterministic fold training constructs the model after seeding. Checkpoint
  manifests parse safetensors and bind the tensor manifest rather than accepting
  arbitrary bytes.
- Expanding chronological folds, purge/embargo, correction-family isolation,
  validation-only selection/calibration, marginal probabilistic metrics,
  ablation contracts, a simple constrained replay, evidence cards, and
  claim-scoped report writers exist as primitives.
- These primitives are not a production run. The strict dataset reader/gates,
  exact support digests, real weight runtime, orchestration/final refit, sealed
  label capability and open ledger, joint/path metrics, complete replay
  cash/holding lifecycle, end-to-end trace CLI, and public-safe result interface
  remain incomplete.

## Strict goal status

| Goal | Status | Required next evidence |
|---|---|---|
| G0 baseline | complete | preserve the local baseline commit and exact locks |
| G1 master preregistration | active | immutable `ExecutionPlanV1` plus plan-ID enforcement |
| G2 real corpus | partial | one frozen result-blind plan, bounded collection, zero-request resume |
| G3 persisted dataset/gates | partial | strict reader, split/support/leakage gates, full data card |
| G4 correction lineage | partial | complete registry and registry-ID propagation |
| G5 production runtime | partial | real file-hashed tokenizer/weights and persisted-batch round trip |
| G6 orchestration | missing | resumable inner folds, selection/calibration, final pre-test refit |
| G7 sealed test | missing | separate sealed labels/capability and one-time open ledger |
| G8–G10 evaluation/replay/trace | partial | preregistered real execution and exact evidence chain |
| G11 delivery | missing | safe static report/local demo with limitations |
| G12 final audit | missing | clean restore/resume/trace/leakage/rights/security proof |

## Exact next implementation action

1. Define canonical `ExecutionPlanV1` as the root hash of corpus, dataset/split,
   correction-lineage, runtime/weight, candidate/training, validation selection,
   calibration, final-refit, sealed-test, evaluation, replay/stress, trace,
   publication, and terminal policies.
2. Add immutable persistence/restoration and require its plan ID at every
   collection, dataset, lineage, training, evaluation, replay, trace, and report
   boundary. A mismatched or absent plan ID must fail closed.
3. Implement the strict persisted dataset reader/gates and physically/capability-
   separated sealed labels before choosing concrete dates or making provider
   calls.
4. Only then freeze one feasible real corpus/candidate/compute/replay policy.
   Never change it after observing source coverage, validation, or test results.

Do not make new DART/FSC requests, download model weights, train empirically, or
open test labels before the relevant G1 contracts are immutable and verified.

## Credentials and local artifacts

- DART and FSC credentials may exist only in ignored local `.env`; never print,
  copy, hash into public files, or commit their values.
- Existing provider artifacts under ignored `data/` are preserved. Do not delete
  raw source data or unrelated workspace content.
- Adjacent forks remain independent repositories; do not vendor or modify them
  for a main-repository task without separate scope.

## Handoff checklist

Work only in this repository. Read the local `AGENTS.md`, charter, this state,
decisions, and Worklog before changing code. After every material change, update
this mutable state and append a credential-free Worklog entry. Run the exact
project verifier before each local commit; never push without fresh authority.
