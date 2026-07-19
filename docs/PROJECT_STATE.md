# Current project state

**Last updated:** 2026-07-19 15:47 KST<br>
**Authority:** mutable handoff snapshot. `PROJECT_CHARTER.md` governs the research,
`IMPLEMENTATION_GOAL.md` defines the strict G0–G12 gates, `DECISIONS.md` records
durable choices, and `WORKLOG.md` is the append-only history.

## Current phase

**IRVS real execution — embedding preflight complete; frozen encoders are next.**
G0 remains frozen
at the local prototype-baseline commit. DEC-019 authorizes a narrow interview
vertical slice before the strict G1–G12 MVP resumes. IRVS completion will not
mean that the strict research gates or a market-wide performance claim are
complete.

The repository is a verified **pre-execution contract prototype**. It has not run
a meaningful real-corpus model fit, validation candidate selection, calibration,
final pre-test refit, or sealed-test opening. It makes no performance or
profitability claim.

The checked-in IRVS plan ID is
`a6d2007505dfab90146c4fb3ac8b1a1e4e0130570658a56fd33bc315dd366a33`.
It fixes at most 20 disjoint issuer slots and 100 selected documents, reuses the
exact existing FSC parent lock, adds only the missing 2023-09-04..22 market
dates, preserves 60-session context and 1/3/5-session labels, and separates the
entry partitions far enough for a strict label-boundary purge. The bounded real
collection, strict dataset build, and correction lineage are complete. The fixed
split retains 23 train, 7 validation, and 8 test examples with zero exclusion.
No weight download, embedding extraction, model fit, or test evaluation has yet
occurred under this plan.

The credential-free implementation now covers the bounded corpus selection and
FSC reuse path, strict persisted dataset restoration, retained-receipt DART
correction lineage, fixed chronological split, real frozen-encoder cache,
head-only CPU training, immutable checkpoint/prediction/evaluation artifacts,
two fixed baselines, deterministic SVGs, and one terminal report manifest.
Training APIs reject TEST; the only TEST path is a separately typed inference
stage that requires externally anchored lineage, cache, training-run, and
manifest IDs. The refreshed 97-input executable-code lock has tree SHA-256
`f6d21951da5e69dfa7658502dbd12b1dec3f1eadc523f793809a7f23d96aa8db`.
The complete verifier passes all 225 tests, Ruff, dependency/fork checks, and
Git diff integrity before the fixed real execution.

Sensitive IRVS CLIs fail closed unless provider/source data remains under
ignored `data/`, model/results remain under ignored `artifacts/`, and the
checked-in plan plus project-local `.env` are used. Interrupted deterministic
embedding staging is safely discarded on the next exact retry. The final TEST
command writes an upstream-bound stage lock before materializing TEST targets;
the same or different command cannot reopen TEST at that lock path.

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

1. Download the pinned local KoBigBird snapshot exactly as recorded in
   `docs/INTERVIEW_EMBEDDING_HANDOFF.md`.
2. Require preflight
   `4d04653fb333c21e96c3fa080e0065e01908b3e562c27e42444f8bd11040c197`,
   cache real embeddings, train once, and
   evaluate the fixed test once.
3. Produce honest metrics, baselines, plots, interview documents, security scan,
   clean-environment proof, and project-local commits without push.

Do not change corpus dates, sampling, split, `K_max`, optimizer, decoder,
baselines, or metrics after any IRVS validation/test result is observed.

The implementation boundary contains 97 executable inputs at tree
SHA-256 `f6d21951da5e69dfa7658502dbd12b1dec3f1eadc523f793809a7f23d96aa8db`.
The exact verifier passes dependency and adjacent-fork integrity, Ruff, Git
diff checks, the locked Windows CPython 3.12.13 CPU inventory, and all 225
tests. The bounded IRVS corpus run completed with 20 selected issuers, 38 of 38
documents, 93 FSC weekdays, 174 external requests, 13,901,849 raw bytes, and no
document failure. The strict dataset build contains all 38 selected examples at
manifest SHA-256
`54c48e727202392cefc3958d0a4707d627e61e415b091c38a3f10dffe3e221d0`.
Correction lineage is complete at lock ID
`0b1f8014e537e9b0b8b90e2776f767ceab539eb495f148550ed49de1989fd1e6`
and registry ID
`8266ce546559dd03fcce732c68296d5843b5bdfddda3bc6a257497c88fb2df56`
using six viewer requests and 312,912 admitted raw bytes. No model download,
training run, or TEST-stage open has occurred yet. DEC-020 is implemented:
provider `rcept_dt` is authoritative,
receipt numbers are opaque identifiers, and strict locked-index membership plus
source-coverage checks replace invented prefix-date equality.

The immutable embedding preflight binds all 38 label-free encoder inputs at
support SHA-256
`4c3e5ebad72c654fe30e3afa380a642e2e3222eade328b09b2b5d692f1b1892e`.
An exact second prepare invocation reproduced both IDs. No encoder asset or
embedding tensor exists yet; the next command is the pinned KoBigBird fetch.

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
