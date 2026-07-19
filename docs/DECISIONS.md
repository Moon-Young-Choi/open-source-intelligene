# Architecture and research decisions

This is an append-only decision record. Add a new decision when changing a
durable contract; do not rewrite an old one to make history look cleaner.

## DEC-001 — Learned latent representation instead of hand-crafted event features

**Status:** accepted, 2026-07-18<br>
**Decision:** Do not feed human-defined disclosure categories, sentiment labels,
or hand-engineered financial ratios into the MVP model. Learn opaque latent
document variables from native disclosure structure and text.

**Why:** The project’s value is testing whether a representation can be learned
without prematurely deciding which economic variables matter.

## DEC-002 — Conservative daily point-in-time convention

**Status:** accepted, 2026-07-18<br>
**Decision:** For a receipt date `D`, market context ends at the latest observed
XKRX session strictly before `D`; the first eligible execution is the first
observed XKRX session strictly after `D` at open.

**Why:** The daily OpenDART index does not establish a usable intraday
availability timestamp. This rule is intentionally conservative and auditable.

## DEC-003 — Immutable raw ZIP -> bronze -> parser-versioned silver

**Status:** accepted, 2026-07-18<br>
**Decision:** Keep original source responses immutable and content-hashed in
`data/raw/`; store canonical API rows in `data/bronze/`; store document member
inventory and structure-preserving blocks in `data/silver/`. XBRL is inventoried
only in the MVP, not silently merged into text.

**Why:** Reproducible evidence requires an exact path from prediction evidence
to a raw source artifact.

## DEC-004 — Encoder/market candidates remain adjacent forks

**Status:** accepted, 2026-07-18<br>
**Decision:** Keep the editable KoBigBird and PatchTST forks adjacent to this
repository. Integrate via adapters, pinned revisions, and tests rather than
vendoring or merging their histories.

**Why:** It preserves upstream provenance and makes later upgrades/reverts
manageable.

## DEC-005 — Credential and raw-data isolation

**Status:** accepted, 2026-07-18<br>
**Decision:** API credentials reside only in ignored local configuration; raw
source data and model artifacts are ignored by Git. Logs record statuses and
hashes, never credentials or raw response bodies.

**Why:** This protects secrets and avoids accidental redistribution or commits
of licensed source data.

## DEC-006 — No LLM in the initial research baseline

**Status:** accepted, 2026-07-18<br>
**Decision:** The first learnable baseline uses a trainable Korean long-document
encoder/decoder architecture with latent slots and a causal market encoder;
LLM prompting or LLM-derived labels are outside MVP scope.

**Why:** This matches the desired black-box feature discovery while keeping the
experiment trainable, reproducible, and focused on the source contract.

## DEC-007 — Daily execution-label convention

**Status:** accepted, 2026-07-18<br>
**Decision:** Retain raw market bars beginning at the first eligible next-session
open. For horizon `h`, use the close of the `h`-th observed session as the
transparent gross target: `close_h / entry_open - 1`.

**Why:** It separates source labels from a later decoder parameterisation and
from execution costs. Missing opens or intermediate sessions cause exclusion,
not padding.

## DEC-008 — Local derived source data is ignored by Git

**Status:** accepted, 2026-07-18<br>
**Decision:** Ignore `data/raw/`, `data/bronze/`, and `data/silver/`, including
their artifact manifests, alongside later model outputs.

**Why:** Canonical source rows still contain provider data and provenance. They
must remain local unless a separate, explicit data-governance decision permits
versioning or redistribution.

## DEC-009 — Financial Services Commission is the sole market-price provider

**Status:** accepted, 2026-07-18<br>
**Decision:** Retire the previous direct-exchange API collection, credentials, endpoint mappings,
and CLI commands. The only market-price provider for the MVP is the Financial
Services Commission Stock Price Information Open API
(`getStockPriceInfo`) through the Public Data Portal. Its paginated daily rows
are the sole source of raw OHLCV and same-date ticker/ISIN identity
observations; there is no separate instrument-master dependency.

**Point-in-time amendment:** Keep the execution rule from DEC-002 — first
observed Korean-equity session strictly after receipt date `D` at open — but
admit a market bar only when both its `trade_date < D` and its FSC-declared
next-business-day 13:00 KST availability precedes that execution open. The
availability resolver must derive the relevant business/session date and
fail closed when it cannot do so. Future bars remain labels only.

**Why:** The FSC service is the user-approved, official, credentialed source
now available to the project. Its authentication, pagination, daily identity
fields, and delayed publication semantics differ materially from the retired
client. Persisting trade date separately from declared availability prevents a
source-access timing leak, including around weekends and holidays, without
hard-coding a blanket `D-2` rule.

## DEC-010 — Input-conditioned dynamic latent-slot allocation

**Status:** accepted, 2026-07-18<br>
**Decision:** Replace the planned fixed latent-slot count with a finite
candidate capacity `K_max` and per-observation, input-conditioned,
differentiable learned gates. The gates determine slot activation weights and
the active subset for each document. No semantic slot labels, event taxonomy,
or fixed active-slot count is prescribed.

`K_max` is a tensor-shape and compute bound only. Its value, gate
parameterisation, and sparsity/diversity regularisation are selected using
chronological training/validation data and the compute budget; they must never
be selected from final-test performance. The selected configuration and each
forecast's gate profile / active-slot summary become model provenance.

**Why:** The research should let the encoder discover opaque variables and the
number of actively useful slots per document, rather than force an arbitrary
human-chosen count. A finite capacity still preserves reproducible shapes,
bounded computation, and a testable experiment contract.

## DEC-011 — Evidence-backed conservative FSC availability policy

**Status:** accepted, 2026-07-18<br>
**Decision:** Implement FSC availability as policy
`next-complete-business-session-1300-kst/v1`. Until the project acquires and
versions an independently verified provider-business calendar, the next fully
evidenced Korean-equity session is the conservative proxy for the provider's
“next business day.” Its 13:00 KST timestamp must be strictly earlier than the
first execution timestamp; equality is unavailable.

An open session requires complete non-empty KOSPI and KOSDAQ evidence. A
weekend rule or complete dual-market zero-row response can verify a closure;
an unclassified date, partial market, or mixed empty/non-empty pair is unknown
and fails closed. Every accepted bar and its exact-cutoff same-date instrument
identity retain the policy ID and deterministic calendar fingerprint. A stale
identity is not forward-filled.

**Why:** The FSC description fixes the release time but does not itself give
this project a separately versioned provider-office calendar. Moving release
earlier on an assumed office day could leak data. The next complete market
session can delay admissibility but cannot make it earlier, so the error is
conservative. A later official calendar may replace this proxy only under a new
policy version and regression suite.

## DEC-012 — Exact source lock and deterministic offline dataset artifacts

**Status:** accepted, 2026-07-19<br>
**Decision:** Every offline dataset build must start from one explicit
`SourceLockV1` that names the exact manifest and content SHA-256 for all DART
and FSC inputs. Readers must use a fixed zone/provider/collection/suffix
registry and may not scan by date, mtime, or “latest” identity. Missing,
ambiguous, corrupt, schema-incompatible, or cross-artifact-inconsistent source
data is build-fatal; ordinary observation ineligibility is recorded separately
with a stable exclusion reason.

The processed build is timestamp-free and content-deterministic. It stores the
canonical source lock, build spec, model-ready examples, exclusions, quality
summary, and a final manifest under a `build_id` derived from the exact lock,
specification, calendar, and retained/excluded outcomes. Repeating the same
lock/spec must produce byte-identical files. The command must not load `.env`,
credentials, or ingestion clients.

**Why:** The local data root can contain multiple valid and legacy artifacts for
one date. An implicit latest-file choice would make results machine- and
time-dependent, while timestamps in processed outputs would defeat byte-level
reproducibility. Separating fatal source corruption from research exclusions
also prevents a broken dataset from appearing to be a valid low-coverage one.

## DEC-013 — One-issuer mechanical pilot before model implementation

**Status:** accepted, 2026-07-19<br>
**Decision:** Use the previously source-smoked issuer `corp_code=00146232` and
the single DART receipt date 2024-01-02 as the first real pipeline pilot. Lock
all required FSC KOSPI/KOSDAQ weekdays from 2023-09-25 through 2024-01-10 so
the example can contain the declared 60-session context and five-session label
path. Construct the lock only from artifacts returned by this bounded run and
require two byte-identical offline builds before encoder work begins.

This pilot is a mechanical source, parsing, identity, availability, label, and
traceability gate. It may not be used to claim population coverage, choose a
model configuration, estimate predictive performance, or tune on its future
return. Its single-issuer selection and recovered document parse must remain
visible in the data card.

**Why:** A one-issuer pilot bounds credentialed collection while still exercises
the full original document, universe-wide official price snapshots, a real
correction-marked filing, 60-session context, and multi-horizon labels. Reusing
an issuer selected during the earlier source smoke avoids selecting this pilot
from observed model performance, but it still carries explicit selection bias.

## DEC-014 — Lossless encoder adapters and isolated modern model environment

**Status:** accepted, 2026-07-19<br>
**Decision:** Pin KoBigBird code, KoBigBird weights, and PatchTST code to full
immutable revisions and integrate them only through main-repository adapters.
Do not install or invoke the forks' task-specific legacy environments. Keep the
model dependency set in a separate optional extra so ingestion and offline
dataset builds remain dependency-light and credential-free.

The document adapter must retain every normalized structural block and every
token. A finite chunk bound may fail an example explicitly but may not truncate
it. The market adapter receives only availability-gated pre-entry raw FSC
channels plus their observed masks, exposes pre-head PatchTST states, and never
receives future label bars or audit provenance. Pretrained weights whose model
card does not establish redistribution rights may be loaded locally at the
pinned revision but may not be redistributed by this project.

**Why:** The audited KoBigBird classification path silently truncates and both
forks pin obsolete training stacks. Narrow adapters preserve upstream/source
provenance while enforcing this project's full-document, point-in-time, and
feature-separation contracts. A distinct modern environment prevents model
packages from destabilising exact source and dataset reconstruction.

## DEC-015 — Validation-only selection, sealed test, and conservative replay

**Status:** accepted, 2026-07-19<br>
**Decision:** Build expanding walk-forward folds on observed entry/label session
indices. Purge overlapping train labels, place a fixed embargo after validation,
and keep correction families out of multiple partitions. Candidate selection and
scale calibration accept validation records only; any final-test score presented
to the selector is a contract error. The first decoder baseline is a correlated
Gaussian over raw 1/3/5-session returns with a learned Cholesky scale.

Require the full, document-only, market-only, structure-removed, and train-only
timing-shuffle variants on identical sealed-test folds/sample support. Use a
long-only replay baseline with predeclared capital, fee, slippage, participation,
square-root impact, halt, and tradability constraints. Replay results cannot feed
model selection.

The DART index's correction marker is not a family link. Evaluation therefore
requires a separately hashed, source-derived correction-family registry and fails
closed on any missing receipt rather than grouping by report-name heuristics.

**Why:** Chronological order alone does not prevent target overlap, selection
leakage, correction-version leakage, or optimistic execution assumptions. These
contracts keep capacity selection, calibration, final evaluation, and downstream
trading claims auditable and separate.

## DEC-016 — Result-independent corpus plan and resumable exact collection

**Status:** accepted, 2026-07-19<br>
**Decision:** Fix the chronological train, validation, and sealed-test dates;
market lookback/label coverage; Y/K disclosure universe; KOSPI/KOSDAQ calendar;
query batch size; minimum sample support; seed; and hard request/page/document/
weekday/raw-byte budgets in `CorpusPlanV1` before collection. Persist the plan,
DART query plan, FSC date plan, and their hashes as an immutable plan bundle.

Collect only those planned units. Before each external request, atomically
reserve its request budget in a credential-free, content-hashed ledger. Commit
only complete DART query batches, normalized document outcomes, and two-market
FSC dates. A resumed run must verify every exact artifact hash before skipping
the unit. Finalization requires all planned queries/dates, global receipt
uniqueness, exactly one document success/failure per disclosure, and one
`CorpusSourceLockV1`; empty OpenDART result `013` responses remain lockable raw
evidence rather than disappearing from coverage.

The result-independent DART batch ID is distinct from each page's wire-query
fingerprint because pagination changes `page_no`. Raw-byte budgets cover bytes
admitted to immutable local storage; an already-issued response that would
cross the cap is not persisted, while its pre-reserved request remains counted.

**Why:** Selecting dates or stopping collection after seeing model outcomes
would bias the research universe. Exact plan and ledger hashes make scope drift,
partial pagination, silent retries, budget overrun, and reuse of corrupt local
artifacts observable and fail closed without storing credentials or provider
rows in Git.

## DEC-017 — Official DART viewer receipt links are the correction-lineage source

**Status:** accepted, 2026-07-19<br>
**Decision:** The OpenDART index's correction marker remains insufficient for
family grouping, but the official DART filing-detail viewer exposes explicit
receipt links under `select#family`. Snapshot that page only for every
correction-marked corpus receipt, persist its exact raw HTML and receipt-only
normalized rows locally, and derive families solely from its
`rcpNo=<14 digits>` option values.

Require one exact selector, inclusion of the requested receipt, unique receipt
values, identical membership for overlapping snapshots, and exact raw/manifest/
normalized hashes. All corpus receipts linked by those snapshots share a family;
remaining unmarked/unlinked corpus receipts become source-lock-anchored
singletons. Every receipt must appear in `CorrectionFamilyRegistry`; visible
labels, report names, issuer, dates, and proximity are forbidden grouping inputs.

The viewer is public and needs no API credential, but its HTML shape is not an
OpenDART API schema. Any shape drift fails closed under a new parser/policy
version. The exact HTML remains Git-ignored and is never copied into a model
feature, evidence card, or public report.

**Why:** The official viewer provides the missing original/correction receipt
relationship directly, while heuristic text grouping can silently combine
unrelated filings or separate true revisions. Exact snapshots make the useful
official HTML evidence auditable despite its weaker schema stability.

## DEC-018 — Exact G0 runtime, dependency, fork, and executable-code boundary

**Status:** accepted, 2026-07-19<br>
**Decision:** The reproducible G0 baseline is the local prototype-baseline commit
created from the pre-G0 parent
`780d208eb0e674aa5cf1bc3e285ef1ea116cc430`. Its reference runtime is 64-bit
CPython 3.12.13 on Windows x86-64. Installation must use the exact hashed binary
distributions in `requirements.lock`, validate its metadata against
`pyproject.toml`, install the project editable without dependency resolution or
build isolation, and pass `pip check`.

Bind every Python file below `src/open_source_intelligene` plus the declared
dependency/runtime configuration inputs in the checked-in file-level
`configs/executable-code-lock.json`. Verification must reject any drift from its
tree hash. Audit KoBigBird and PatchTST as separate clean adjacent repositories
at their exact commits and LICENSE hashes; do not equate the adjacent KoBigBird
source audit with the current Transformers-backed runtime or with unresolved
model-weight rights/file hashes. Keep credentials, provider bytes, weights,
checkpoints, and sealed artifacts outside Git.

The `G1`–`G8` names in earlier documents and Worklog entries remain immutable
historical phase labels. They do not establish completion of the stricter
G0–G12 research gates introduced by `IMPLEMENTATION_GOAL.md`. G0 is a
pre-execution prototype baseline: no real-corpus fit, selection/calibration,
final refit, or sealed-test open occurred.

**Why:** An installable working directory is not a reproducibility boundary.
Exact interpreter, dependency bytes, executable inputs, fork state, and honest
goal semantics make later preregistration and sealed evaluation attributable to
one auditable baseline without overstating prototype completion.

## DEC-019 — A bounded interview vertical slice precedes the full research MVP

**Status:** accepted, 2026-07-19 14:17 KST<br>
**Decision:** Preserve the frozen G0 baseline and implement an explicitly smaller
Interview-Ready Research Vertical Slice (IRVS) before resuming the strict G1–G12
MVP. IRVS has one canonical plan, one fixed model configuration, chronological
entry-date partitions, one validation checkpoint choice, one test evaluation,
and only the zero-return and train-period historical-mean baselines. It does not
claim to implement `ExecutionPlanV1`, capability-sealed test infrastructure,
nested selection, full correction-lineage research, replay, or a public demo.

The result-independent corpus policy locks the full Y/K DART index from
2023-12-04 through 2024-01-03, then samples listed issuers without price, label,
text, or model-result inputs. Issuers are ranked by a plan/seed/policy-bound
SHA-256 in train, validation, test order; an issuer already assigned to an
earlier partition is ineligible later. The fixed issuer quotas are 12/4/4 and at
most five receipts per issuer/partition, so no more than 20 issuers and 100
documents are selected. Missing documents never trigger replacement or
backfill. Complete index evidence remains locked even when a receipt is outside
the selected document scope.

Reuse exact FSC snapshots from source lock
`4ec57a56ba4afb2c407bcc73f95bf9385ced0fa5f8a1822ded896cb02efbeed3`.
Extend market coverage only from 2023-09-04 through 2023-09-22, then reuse the
existing 2023-09-25 through 2024-01-10 evidence. The fixed receipt/entry windows
are train 2023-12-04..08 / 2023-12-05..11, validation 2023-12-18..19 /
2023-12-19..20, and test 2024-01-02..03 / 2024-01-03..04. These gaps permit the
five-session train labels to end before validation and validation labels to end
before test; a strict persisted split still purges any actual boundary overlap.

KoBigBird uses its pinned real pretrained weight revision locally and remains
frozen. The pinned PatchTST repository publishes no compatible checkpoint, so
IRVS uses it only as a seed-1729 deterministic, **untrained** random-feature
encoder whose exact initialized state is hashed and frozen. It must never be
described as pretrained or empirically adapted. Only cached embeddings feed the
trainable slot allocator, fusion module, and Gaussian decoder, so head
checkpoints cannot redistribute encoder weights.

**Why:** The interview deadline and CPU/API budget require a real but narrow
end-to-end execution, while the full MVP still needs substantially more
governance and infrastructure. Reusing G0 components demonstrates actual source
to metric integration without pretending the small convenience sample measures
the whole market. Separating overlapping five-session targets required moving
train and validation earlier; accepting origin-only splits would create an
avoidable leakage weakness. The PatchTST limitation is recorded rather than
misrepresenting random weights as pretrained.

## DEC-020 — Treat OpenDART `rcept_dt` as the event date and `rcept_no` as an identifier

**Status:** accepted, 2026-07-19 15:21 KST<br>
**Decision:** Use the normalized OpenDART `rcept_dt` field as a disclosure's
receipt date. Treat the 14-digit `rcept_no` as a stable opaque identifier; do
not infer or overwrite the event date from its first eight digits. Strict
dataset restoration instead requires every normalized receipt date to remain
inside the exact source-lock query coverage, while exact artifact hashes and
typed round trips preserve the provider value. Corpus-lock construction likewise
does not interpret a document number as a date; strict domain restoration binds
each document to a receipt actually present in the hashed DART index pages.

**Why:** The fixed real IRVS index contains 59 non-selected rows for which
`rcept_dt` follows the number prefix by one to four calendar days. All are
otherwise valid, source-locked missing-document exclusions. A prefix-equality
rule invented by the reader rejected real provider evidence; the coverage rule
retains fail-closed temporal validation without manufacturing dates.

## DEC-021 — Require a code-bound embedding preflight receipt

**Status:** accepted, 2026-07-19 15:41 KST<br>
**Decision:** Frozen embedding extraction may begin only after a canonical,
immutable preflight manifest binds the IRVS plan, corpus source lock, dataset
build and manifest, correction-lineage lock and registry, fixed split, exact
executable-code tree, partition observation support, and split-exclusion counts.
The preflight command must first convert every retained example to its label-free
encoder input boundary. It records hashes and opaque observation IDs, never raw
document/market values or target values.

The embedding-cache command requires the externally reported preflight ID and
manifest. It reconstructs the full runtime context and label-free input support
under the current code and rejects a missing, stale, drifted, or foreign receipt
before loading KoBigBird or PatchTST.

**Why:** A successful lineage/split console print is not a durable transition.
Binding the exact pre-model support before expensive encoder work prevents a
different dataset, correction registry, split, or code tree from silently
entering the cache and gives the interview run one auditable handoff point.

## DEC-022 — Adopt IBM PatchTST and exclude two label-free document-size outliers

**Status:** accepted, 2026-07-19 19:18 KST<br>
**Decision:** Preserve the DEC-019 parent plan, corpus, dataset, correction
lineage, and fixed split, but replace its untrained random market feature map
with the frozen pretrained encoder from
`ibm-granite/granite-timeseries-patchtst` at immutable revision
`7fe295d8bc8fbac8041b60ab351882634165517f`. Load all 70 base-model tensors,
discard the two-tensor ETTh1 forecast head, retain the fixed CLS/final-five
position-row policy, require the audited all-observed eight-channel support,
and emit 48 market tokens of width 128. Do not describe this ETTh1 checkpoint
as finance-pretrained or treat technical compatibility as transfer evidence.

Before any validation or TEST metric, apply a label-free KoBigBird resource
policy of at most 32 lossless 4,096-token chunks per observation. Exclude,
rather than truncate, the exact 916-chunk validation observation
`0d36c3907a3652923ecf7cd916cbed8d78e577686f10593995f053f41ed5dd0c`
and the exact 186-chunk train observation
`d1d797629587d0bef9f9c9fbccd64fbe784240fa41b7560b26ecd12392ac9770`.
Keep KoBigBird inference chunk batch size at one. The retained encoder support
is therefore 22 train, 6 validation, and 8 test observations, totaling 217
chunks with a maximum of 26; the upstream fixed split remains 23/7/8 and the
resource exclusions stay explicit in the parent-bound amendment.

**Why:** The 38-observation label-free size audit contained 1,319 chunks, of
which the two outliers alone accounted for 1,102 (83.5%). A power-of-two
32-chunk ceiling bounds the interview laptop run while retaining all remaining
inputs verbatim and avoiding performance- or label-conditioned selection. The
IBM adapter removes the misleading random market encoder without importing its
domain-specific forecast head. Both encoders remain frozen and local-only, so
the subsequent CPU stage trains only the slot, fusion, and Gaussian decoder.

## DEC-023 — Reuse immutable embeddings across decoder-only revisions

**Status:** accepted, 2026-07-19 19:48 KST<br>
**Decision:** Preserve the completed 36-observation embedding cache and its
legacy executable-code identity. Add one canonical compatibility receipt that
binds the exact cache ID and manifest, cache-build specification, amended
22/6/8 support, fixed upstream identities, both frozen encoder identities, and
the files that determine encoder inputs and persisted encoder outputs.

Cache restoration must compare the current encoder/cache file lock with this
receipt and continue to verify every existing cache file and tensor. Changes to
the slot allocator, fusion module, Gaussian decoder, training loop, or reporting
code do not invalidate the receipt. Any change to a selected encoder/cache file,
the receipt, the cache manifest, support, or encoder identity fails closed.

**Why:** The original cache correctly bound the entire executable tree at build
time, but that global identity also coupled expensive frozen embeddings to
unrelated trainable-head code. The narrower receipt retains exact provenance and
tamper detection while permitting the intended workflow: revise or enlarge the
CPU decoder, refresh the global executable lock, and retrain against the same
immutable encoder outputs without rerunning KoBigBird or IBM PatchTST.

## DEC-024 — Isolate the batch-four Intel XPU cache experiment

**Status:** accepted, implementation ready but device execution blocked,
2026-07-19 22:30 KST<br>
**Decision:** Preserve the completed CPU embedding cache and the terminal IRVS
training/TEST result as the official interview evidence. Add a separate,
label-free Intel Arc execution lane under `artifacts/interview-xpu-a6d200/`.
It must use PyTorch `2.7.0+xpu`, device `xpu:0`, float32, seed 1729,
deterministic algorithms, and KoBigBird chunk batch size four. It may not write
inside the CPU cache or reuse the CPU cache ID for XPU outputs.

Use exactly one controller thread and one device-owning XPU worker thread.
Permit one in-flight observation task and no multi-observation concurrency.
Within a document task, group at most four 4,096-token chunks for each
KoBigBird forward. Disable tokenizer parallelism and pin PyTorch intra-op and
inter-op host threads to one. Synchronize after every device task so recorded
timings include actual completion rather than asynchronous dispatch.

Before and after XPU execution, strictly restore the existing CPU cache and
require its manifest SHA-256 to remain
`4c2062f2d630a838550826e8f9b90acd6774864d4ee5809ed37b5adb853de261`.
After a new XPU cache is published, re-encode one TRAIN, one VALIDATION, and one
TEST input and require bitwise equality with that XPU cache. Never open target
values, predictions, or metrics in this accelerator experiment.

The driver readiness gate requires Intel Windows graphics driver
`32.0.101.6739` or newer. The observed driver `31.0.101.5007` fails this gate,
so environment installation and encoder execution stop before a new cache is
created. Updating a system driver and rebooting require separate user action.

**Why:** Batch four reduces fixed-support KoBigBird forward calls from 217 to
70 while retaining all 217 lossless chunks. A single worker avoids replicating
the 458MB model or accumulating multiple long-document activation sets in the
laptop's 16GB shared memory. A new cache boundary prevents backend-dependent
floating-point differences from corrupting or silently replacing the proven
CPU artifact. Driver gating avoids treating a CPU fallback as Intel GPU
acceleration.
