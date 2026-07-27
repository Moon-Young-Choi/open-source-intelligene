# Current project state

**Last updated:** 2026-07-21 KST<br>
**Authority:** mutable handoff snapshot. `PROJECT_CHARTER.md` governs the research,
`IMPLEMENTATION_GOAL.md` defines the strict G0–G12 gates, `DECISIONS.md` records
durable choices, and `WORKLOG.md` is the append-only history.

## Current phase

**IRVS real execution — Stage 6 interview delivery complete; bounded IRVS
complete.**

The public repository landing page was refreshed on 2026-07-21 to foreground
the point-in-time research question, the implemented evidence boundaries, and
the bounded negative performance result. This presentation-only change does
not alter the data, model, evaluation, frozen TEST result, or next action.
The GitHub repository was renamed from `open-source-intelligene` to
`open-source-intelligence` on 2026-07-21, and the local `origin` now uses the
corrected URL. The local workspace directory and internal historical names were
left unchanged to avoid an unrelated topology migration.
G0 remains frozen
at the local prototype-baseline commit. DEC-019 authorizes a narrow interview
vertical slice before the strict G1–G12 MVP resumes. IRVS completion will not
mean that the strict research gates or a market-wide performance claim are
complete.

The repository remains a strict-MVP **pre-execution contract prototype**, but
the narrow IRVS has now run one fixed real-corpus CPU head fit and validation
checkpoint selection and one terminal TEST evaluation. The fixed TEST is now
permanently locked. The bounded result does not support a market-wide
performance or profitability claim.

DEC-024 adds a post-IRVS, label-free Intel Arc XPU experiment without changing
the official CPU cache, trained head, or terminal TEST result. The implementation
fixes KoBigBird chunk batch size four, float32, seed 1729, deterministic
algorithms, one controller thread, one device worker, and one in-flight
observation. The 217 fixed chunks require 70 KoBigBird forwards instead of 217;
36 document and 36 market tasks plus one transfer task are followed by three
partition-stratified document/market re-encoding audits. XPU artifacts are
confined to `artifacts/interview-xpu-a6d200/`, and the original CPU cache
manifest is verified before and after every run.

The XPU implementation and isolated runtime are ready, but cache execution has
not started. The user updated the LG gram Intel Arc driver from
`31.0.101.5007` to `32.0.101.8132`, above the pinned PyTorch 2.7 XPU minimum
`32.0.101.6739`, and rebooted. The separate short-path runtime under
`%LOCALAPPDATA%/IRVS/xpu-a6d200/py312` passes `pip check` and the readiness
doctor with `torch 2.7.0+xpu`, one `Intel(R) Arc(TM) Graphics` device, and
`torch.xpu.is_available() == true`. The next action is
`scripts/run_interview_xpu_cache.ps1` while connected to external power. No XPU
cache, TEST target access, training, metric, or official-result change has
occurred.

A separate label-free speed probe selected exactly one 10-chunk observation and
used batch four, hence three KoBigBird forwards. Model transfer took 0.420488 s;
the cold/warm document passes took 23.616611/13.818160 s and the cold/warm IBM
PatchTST passes took 1.719898/0.023781 s. Cold and warm states and masks were
bitwise identical. This benchmark wrote only an ignored receipt, not an XPU
cache, and did not access a target.

The checked-in IRVS plan ID is
`a6d2007505dfab90146c4fb3ac8b1a1e4e0130570658a56fd33bc315dd366a33`.
It fixes at most 20 disjoint issuer slots and 100 selected documents, reuses the
exact existing FSC parent lock, adds only the missing 2023-09-04..22 market
dates, preserves 60-session context and 1/3/5-session labels, and separates the
entry partitions far enough for a strict label-boundary purge. The bounded real
collection, strict dataset build, and correction lineage are complete. The fixed
split retains 23 train, 7 validation, and 8 test examples with zero fixed-split
exclusion. DEC-022 applies a separate label-free 32-chunk encoder resource
ceiling. It excludes the 916-chunk VALIDATION and 186-chunk TRAIN observations
without truncation, so official encoder support is 22 train, 6 validation, and
8 test. One fixed 22-example TRAIN / six-example VALIDATION head fit and one
terminal eight-example TEST evaluation are complete. Post-TEST tuning and
rerunning are forbidden for this result.

The IBM audit is now an adopted technical model decision under parent-bound
amendment
`7b1f2c725e967c3a28e872bf7bbdcae8c9d400998f0011b16df5a2462bbda20a`.
Revision
`7fe295d8bc8fbac8041b60ab351882634165517f` loads exactly under the locked CPU
runtime. Every learned encoder parameter transfers to 60-session, eight- or
sixteen-channel inference; only a non-learned sinusoidal position table changes
length. The exact 38-example support has no missing raw market value, and the
adopted bounded adapter produces 48 market tokens of width 128 from eight raw
channels. The ETTh1 checkpoint is not finance-pretrained, its forecast head is
discarded, and transfer quality remains an empirical limitation. See
`docs/IBM_PATCHTST_COMPATIBILITY_AUDIT.md` and DEC-022.

The credential-free implementation now covers the bounded corpus selection and
FSC reuse path, strict persisted dataset restoration, retained-receipt DART
correction lineage, fixed chronological split, real frozen-encoder cache,
head-only CPU training, immutable checkpoint/prediction/evaluation artifacts,
two fixed baselines, deterministic SVGs, and one terminal report manifest.
Training APIs reject TEST; the only TEST path is a separately typed inference
stage that requires externally anchored lineage, cache, training-run, and
manifest IDs. The refreshed 102-input executable-code lock has tree SHA-256
`2c43518275a14d0139c838f69272e271b76e032fca0a413cf3f057d61d2be907`.
The complete verifier passes all 232 tests, Ruff, dependency/fork checks, and
Git diff integrity before the fixed real execution.

The official frozen embedding cache ID is
`c4cadb1f125d7cdc1361d084a0188eaafa88f955e8fd641b2f944ed8d8b9cd6d`.
It contains all 36 amended observations, 217 KoBigBird chunks, zero truncation,
document hidden width 768, and market shape `[48,128]`. Strict restoration,
three-partition bitwise re-encoding, metadata security audit, and a target-free
head-only forward smoke all pass.

Stage 4 training run
`3741d772d475950933688d64cf9cc07e801654bef8ef20d76e8dede3ac2baa09`
strictly restores at manifest SHA-256
`aa35cdd6a8167d43f6eef16fc2d2bcd15148c384e48d1ce3b714197e205c8edf`.
It selected epoch 15 at VALIDATION NLL `-3.264897584915161`, stopped early
after 22 recorded epochs, and produced a 14,528,080-byte head-only checkpoint
with SHA-256
`6c073c6c5fd5305b32393f6f3b0a356d7e2fa88a58b939b775bfb382dc6fc2b3`.
All 27 float32 tensors belong to slot allocation, fusion, or the Gaussian
decoder; zero encoder tensors are present. The exact Stage 5 command is recorded
in `docs/INTERVIEW_EMBEDDING_HANDOFF.md`.

Stage 5 report
`da6568f13d6b7d12dee962833251438cebed5b39b43c985115d9792b8fc3d28f`
binds TEST-stage lock
`aee554f7b441e1381e3137dc1bac5e3c75295e5053fcc82ed765157d55a0dc6f`,
prediction artifact
`d1c1fdd6d0ba5d68f8b972aa11d540f8e2a52daefeb9deff39b5a1b79594cb5c`,
and evaluation result
`28eab5ed28d8a892805d5bc7a673fa1cdc6a95b7a41a0552c83659999ba4da66`.
Strict restoration verifies the exact 22/6/8 rows, two evaluation files, final
report, stage lock, and 12 SVGs. A replay attempt is rejected before TEST can
reopen.

The model does not beat either fixed baseline on TEST NLL, CRPS, or MAE. Its
three-horizon averages are NLL `-0.9690`, CRPS `0.04285`, MAE `0.04839`,
direction accuracy `0.2917`, and 80%-interval coverage `1.0`. The zero-return
baseline averages NLL `-2.4312`, CRPS `0.01038`, MAE `0.01143`, and the same
direction accuracy; the train-mean baseline averages direction accuracy
`0.4583`. This is a bounded negative performance result and a positive
end-to-end/governance result, not evidence of predictive superiority.

Stage 6 packages the frozen result in `docs/INTERVIEW_PACKAGE_KO.md` and
`docs/INTERVIEW_RUNBOOK_KO.md`. The first contains 30-second/2-minute narratives,
the exact tensor algebra from raw `60×8` market input and variable `B_i×768`
document states through slots, fusion, and `3×3` Gaussian covariance, complete
parameter derivations, result interpretation, and expected questions. The
second contains a read-only quick start, exact verification and plot commands,
artifact map, TEST safety rules, backup guidance, troubleshooting, and isolated
new-experiment sequence. `scripts/show_interview_result.ps1` verifies fixed IDs
and prints the complete TEST comparison without retraining or reopening TEST.

DEC-023 adds decoder-independent cache compatibility receipt
`0d1e3047525471a67d98f87aa886beae8bd957d0e754c9c0c36aff407a2a9227`.
It locks the immutable cache and encoder/cache code boundary
`ee228d5b59a5f9f6012bd0b433076b21a9554dde4296e72f114fbb4944dcf55b`
while excluding trainable head code. The actual 36-observation cache passes
this receipt, strict tensor restoration, and the target-free head smoke under
the current code. Decoder-only revisions may now reuse the cache after
refreshing the global executable lock; encoder/cache drift remains rejected.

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

1. Preserve and back up the completed cache, training, prediction, evaluation,
   report, TEST-stage, model snapshot, and data artifacts. Do not rerun, retune,
   or replace the terminal result.
2. Rehearse the 30-second and 2-minute narratives and the read-only five-minute
   demo in the Korean interview package/runbook.
3. Resume the strict G1–G12 MVP only as a separately authorized scope with a
   new preregistration and new TEST boundary. Do not push without fresh authority.

Do not change corpus dates, sampling, split, `K_max`, optimizer, decoder,
baselines, or metrics after any IRVS validation/test result is observed.

The current implementation boundary contains 104 executable inputs at tree
SHA-256 `7bd64a3f971eaa028d7ed1b22f5a58233c93e7e712045f9bb79f13fbb3afb972`.
The exact verifier passes dependency and adjacent-fork integrity, Ruff, Git
diff checks, the locked Windows CPython 3.12.13 CPU inventory, and all 239
tests. The bounded IRVS corpus run completed with 20 selected issuers, 38 of 38
documents, 93 FSC weekdays, 174 external requests, 13,901,849 raw bytes, and no
document failure. The strict dataset build contains all 38 selected examples at
manifest SHA-256
`54c48e727202392cefc3958d0a4707d627e61e415b091c38a3f10dffe3e221d0`.
Correction lineage is complete at lock ID
`0b1f8014e537e9b0b8b90e2776f767ceab539eb495f148550ed49de1989fd1e6`
and registry ID
`8266ce546559dd03fcce732c68296d5843b5bdfddda3bc6a257497c88fb2df56`
using six viewer requests and 312,912 admitted raw bytes. Exact KoBigBird and
IBM PatchTST snapshots, the frozen embedding cache, Stage 4 head bundle, and
terminal Stage 5 result now exist only in ignored local artifacts. TEST was
opened exactly once and is bound to its write-once stage lock. DEC-020 is
implemented:
provider `rcept_dt` is authoritative,
receipt numbers are opaque identifiers, and strict locked-index membership plus
source-coverage checks replace invented prefix-date equality.

The immutable embedding preflight binds all 36 amended label-free encoder inputs
at support SHA-256
`347d27880bd28ffb1706f6c445a38ba05304e54277919b54072553aa20304b94`.
Preflight ID is
`30e8ce05ae50b8fcc9cc3f8ec1f59e1abf8960b8fb6b852ada2bd7beed77c780`.
The official cache, target-free head smoke, fixed Stage 4 training run, and
terminal Stage 5 evaluation, and Stage 6 interview delivery are complete. The
frozen identities and metric interpretation are recorded in
`docs/INTERVIEW_EMBEDDING_HANDOFF.md`; independent use starts with
`docs/INTERVIEW_RUNBOOK_KO.md`.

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
