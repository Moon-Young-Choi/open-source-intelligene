# Work log

This file is append-only. Add new entries at the end in Korea Standard Time
(KST). Never record API keys, tokens, or raw response bodies.

## Historical setup — before 2026-07-18 (timestamp not retained)

- Chosen project name: `open-source-intelligene` (retain this spelling).
- Created the implementation repository inside an `open-source-intelligene-workspace`
  workspace and kept external source candidates as adjacent editable forks.
- Forked `Moon-Young-Choi/KoBigBird` from `monologg/KoBigBird` and
  `Moon-Young-Choi/PatchTST` from `yuqinie98/PatchTST`; both use
  `feature/open-source-intelligene-integration` for future integration work.
- Established the research direction: DART complete-document representation +
  pre-event market path, learned latent variables, conservative point-in-time
  evaluation, no hard-coded event taxonomy, and no initial LLM dependency.

## 2026-07-18 — Source and point-in-time foundations

- Added source adapters for OpenDART corporation codes, disclosure indexes,
  original document ZIPs, and KRX daily/instrument Open API endpoints.
- Added immutable raw/bronze storage with SHA-256 manifests, a whole-market
  session calendar, and point-in-time observation primitives.
- Documented DART/KRX credentials, source rights, identifier joins, and the
  daily no-leakage convention in `docs/data-sources.md`.
- Added source/client/PiT tests and a local editable Python environment.

## 2026-07-18 — Native DART document normalization

- Implemented `document/normalizer.py` and the `dart-document --normalize`
  pipeline. It reads ZIP members without extraction, validates archive safety,
  uses strict decoding, inventories XBRL, and emits parser-versioned
  paragraphs/headings/list items/table cells with DOM/table provenance.
- Added silver persistence that rejects a normalized bundle unless it is tied to
  the exact raw archive hash.
- Added `docs/document-contract.md`, normalizer configuration, and tests for
  ZIP safety, encoding/parsing recovery, table preservation, and persistence.
- Verification: Ruff passed; `pytest` passed 20 tests.

## 2026-07-18 — First credentialed OpenDART smoke collection

- Verified that a local DART credential was available without logging its value.
- Stored the corporation-code archive: raw SHA-256
  `d83d78e985b9de69e1a76a6558f455d2c6e2e40a180a3448da6849e873f98c69`.
- Collected the 2024-01-02 whole-market (`Y`) index: 132 disclosure rows across
  two pages. Raw hash prefixes: `e8d4d455c6c915c0b434` and
  `00c69259c6541bd152b0`.
- Fetched and normalized receipt `20240102800001`: raw ZIP SHA-256
  `2125a026ba15c97e0dbf578086e7709c2ea81daf315332299e050e443af1c5e4`;
  one member inventory entry and 61 structural blocks. Silver artifact hashes:
  entries `745eba622df3f06696fedaec3fa68709445c83af0b8cf1b34b81dfc8adf09e4c`,
  blocks `72c76ccafc17044029fd15097e144e8b6053dd661acea1601103b7c7db013c35`.
- Real DART data contained `stock_code=0068Y0`; updated ticker validation from
  digits-only to the documented six-character uppercase alphanumeric form.
- Verification after that correction: Ruff passed; `pytest` passed 20 tests.

## 2026-07-18 15:11 KST — Cross-account continuity baseline

- Added `AGENTS.md`, `PROJECT_CHARTER.md`, `PROJECT_STATE.md`, this work log,
  and `DECISIONS.md` so a new account or AI model can resume from repository
  state rather than chat history.
- Recorded the current next step: wait for `KRX_AUTH_KEY`, run one-day KOSPI and
  KOSDAQ smoke requests, validate their response schema, then build the
  snapshot-to-observation dataset layer.
- Planned a parent-folder rename and the required post-move recreation of
  Windows virtual environments and Git safe-directory entries. The actual move
  and verification must be appended as a later entry.

## 2026-07-18 15:21 KST — Point-in-time labelled-example boundary

- Added `pit/dataset.py` with `DailyDatasetExampleBuilder`. It binds one exact
  `DocumentBundleRef` to an existing pre-receipt market context and only then
  retains the raw future bars starting at the next eligible session open.
- Defined 1/3/5-session targets as the horizon close divided by the execution
  session open minus one. The future bars are labels only, never encoder input.
- Added hard rejections for mismatched DART receipt numbers, missing future
  bars, missing entry opens, non-positive labelled closes, invalid horizons,
  and duplicate future bars. Added a same-as-of-date instrument-master conflict
  guard in the existing point-in-time observation builder.
- Added deterministic synthetic tests; verification: Ruff passed and `pytest`
  passed **25 tests**.
- Updated the Git ignore policy to keep raw, bronze, and silver source artifacts
  local rather than accidentally committing them.

## 2026-07-18 15:21 KST — Folder rename audit and safe pause

- Updated the one auxiliary PDF-rendering script that had a hard-coded parent
  path so it derives its workspace root from its own file location.
- Confirmed that the requested new parent name already exists as an empty,
  non-Git folder. A verified rename attempt did not move content: Windows
  reported both the empty target and current source folder as in use.
- Did not force deletion, copy, or partial migration while active tools may hold
  the folders. A future handoff must close/reopen the relevant workspace or
  otherwise release the lock, then rename from the `Documents` parent and
  recreate the Windows virtual environments.

## 2026-07-18 15:25 KST - Folder rename retry remains blocked

- Retried the user-authorized safe rename after helper work finished, again
  verifying that the target folder was empty before touching it.
- Windows still reported the empty target and source parent folder as in use.
  No files or folders were moved, copied, or deleted. The folder rename now
  requires the process holding the paths to be closed or the user to explicitly
  authorize a verified copy-and-switch migration instead.

## 2026-07-18 15:25 KST - Workspace-level continuity entry point

- Added parent-level `AGENTS.md` and `AI_HANDOFF.md` pointers so an AI account
  opened at the portfolio workspace level is directed to this repository's
  durable handoff protocol before making project changes.

## 2026-07-18 16:04 KST - Comprehensive project overview

- Added `docs/PROJECT_OVERVIEW.md` as the Korean Markdown entry point covering
  the research objective, PiT/data contracts, repository topology, implemented
  code and test evidence, real DART smoke results, known blockers, all planned
  external components, non-goals, and phased MVP-to-research roadmap.
- Linked the overview from `AGENTS.md`, `README.md`, and `PROJECT_STATE.md` so
  a future account or AI can discover it before modifying the project.

## 2026-07-18 16:08 KST - Overview audit supplement

- Added explicit cross-phase design questions to the overview: KRX session
  composition, partial-document eligibility, chunking, latent/fusion choice,
  decoder distribution, comparators, correction grouping, replay rule, and
  cross-machine raw-data reproducibility.
- Clarified that the current five-session purge is an initial configuration that
  must be reviewed if the horizon or correction-grouping contract changes.

## 2026-07-18 16:08 KST - Workspace handoff link updated

- Added the complete project overview to the parent workspace `AI_HANDOFF.md`
  reading list so an account that starts above the implementation repository can
  discover the full Markdown specification first.

## 2026-07-18 17:04 KST - Initial public repository publication

- Created the public GitHub repository
  `Moon-Young-Choi/open-source-intelligene` and connected it as local `origin`.
- Committed the initial project foundation on `main` as `e1b6577`
  (`Initial open-source-intelligene foundation`) and pushed it to `origin/main`.
- Re-ran validation before publication: Ruff passed and `pytest` passed 25
  tests. No `.env` value or raw/bronze/silver provider artifact was committed.

## 2026-07-18 18:28 KST - Financial Services Commission price-source adoption

- The user confirmed that a Public Data Portal credential for the Financial
  Services Commission Stock Price Information API has been acquired. Its value
  was not inspected, printed, or written to a document.
- Retired the previous direct-exchange source contract. The Financial Services
  Commission `getStockPriceInfo` API is now the only planned market-price
  provider; direct-exchange credentials, approvals, endpoint mappings, and
  collection commands are outside the active project plan.
- Rewrote the source contract, current state, charter, overview, README,
  environment example, and base configuration around FSC query-key
  authentication, paginated daily rows, and same-row ticker/ISIN identity
  observations. No raw price data was collected.
- Added DEC-009. Because FSC publishes trade-date `T` data after 13:00 KST on
  the next business day, market context now requires both `trade_date < D` and
  provider-declared availability before the first post-`D` execution open. The
  future implementation must use an availability resolver rather than a fixed
  `D-1` or `D-2` shortcut.
- The pre-existing legacy price client and tests were deliberately not executed
  or renamed. The exact next code task is an atomic FSC paginated-client
  replacement followed by a one-date local schema smoke test and redacted
  fixture; see `PROJECT_STATE.md` and `data-sources.md`.

## 2026-07-18 18:35 KST - FSC documentation migration verification

- Re-ran the repository test suite without external source calls: `pytest -q`
  passed **25 tests**.
- Ran `ruff check src tests`; all checks passed.
- Searched Markdown, text, environment-example, and YAML configuration files.
  No active direct-exchange credential, endpoint, or collection-command
  reference remains. Earlier direct-exchange wording remains only in the
  append-only historical Worklog and superseded DEC-002 record.

## 2026-07-18 18:59 KST - Dynamic-slot plan and FSC local-key status

- The user reported that the FSC Public Data Portal key is now stored in the
  ignored local `.env`. Its value was not read, printed, copied, or used in an
  API request; this entry records only the reported configuration status.
- Replaced the planning contract's fixed slot count with a finite compute bound
  `K_max` plus document-conditioned differentiable learned gates. Active slot
  subsets and weights are now planned to vary by observation without
  human-assigned slot meanings or a target active-slot count.
- Recorded the selection rule: `K_max`, gate parameterisation, and
  sparsity/diversity regularisation will be selected with chronological
  train/validation data and a compute budget, never with final-test
  performance. Gate profiles and active-slot summaries are planned forecast
  provenance.
- Updated the base configuration, architecture boundary, README, charter,
  overview, mutable state, environment example, and DEC-010. No model code,
  FSC client, source data collection, or external request was implemented or
  executed in this change.

## 2026-07-18 19:00 KST - Dynamic-slot plan verification

- Re-ran the local repository checks after the plan/configuration update:
  `pytest -q` passed **25 tests** and `ruff check src tests` passed.
- Re-scanned active documentation and configuration: no fixed numeric
  `latent_slots` setting remains; historical DEC-006 and prior Worklog entries
  were preserved as required by the append-only record.
- No FSC credential value, raw provider response, or external API call was
  accessed during verification.

## 2026-07-18 19:46 KST - FSC paginated source-client replacement

- Replaced the retired direct-exchange client with
  `FscStockPriceClient` for the FSC Public Data Portal
  `getStockPriceInfo` operation. The client uses query `serviceKey`
  authentication, requests JSON, follows
  `pageNo`/`numOfRows`/`totalCount`, and fails closed on HTTP/API errors,
  inconsistent pagination, date/market mismatch, duplicate tickers, and
  missing OHLC fields.
- Each accepted FSC row now produces both a source-neutral `MarketBar` and a
  same-date `InstrumentSnapshot` containing ticker/ISIN/name/market identity.
  No separate instrument-master API is called or assumed.
- Replaced the two legacy collection commands with one
  `fsc-stock-prices --date ... --market KOSPI|KOSDAQ` command. Removed the
  legacy client module and client tests; source-neutralised the remaining PiT
  model wording without changing its cutoff behavior.
- Added page-level raw persistence under `provider=fsc`. Complete bronze
  market-bar and instrument-observation artifacts carry all raw-page SHA-256
  values, and their identity includes a digest of that page set. URL and
  manifest tests confirm that query credentials are redacted.
- Cross-checked the endpoint, JSON/XML option, pagination parameters, market
  filter, and next-business-day 13:00 KST update note against the official
  Public Data Portal documentation, last modified there on 2026-01-02.
- Verification: `pytest -q` passed **35 tests**, `ruff check src tests`
  passed, and CLI help exposes only the DART commands plus
  `fsc-stock-prices`.
- The local FSC credential value was not inspected or printed, and no real FSC
  API request or provider row was accessed. The next action is the one-date,
  two-market credentialed schema smoke test.

## 2026-07-18 20:08 KST - G1/G2 FSC real-response and source-contract completion

- Used the ignored local credential for a bounded 2024-01-02 contract smoke.
  KOSPI completed in one page with 953 rows; KOSDAQ completed in two pages with
  1,704 rows. The credential and provider row values were not printed, copied,
  committed, or written to this log.
- Preserved the immutable raw page hashes
  `1897eae566c34f7c58904ac1fea7db895794a3c9fcf86920c1a47189b60734e0`,
  `fcfd4a1bc30b4e95db50be7fe128df0d4018faab0991bb6c891884eac8ca18f9`,
  and `4654a1185968342255086c45bcc91fd5a708d635a243d6c811d7b3bac5348a81`.
  Derived KOSPI bar/instrument hashes are
  `0ca591ee62fbab24ee0eee14bd86daf5dd6ac8e13ea0732193bd1ba6efe91954`
  and `d30f0d380ba42de8e61ce00f3f25e439bd6deab9bc3f3110f90d1d6c73211a88`;
  KOSDAQ hashes are
  `9a8aaf138cdb8630a0d1ef6d99617aae3f4db3b225b94f8b12cec46aeb9375a2`
  and `3b3cdd314d9f92d76467c42db41e96f4ee231dad2f05762efd3a967f0aec6b9e`.
- Verified the real envelope and field names without logging row values. Fixed
  source schema `1.0`, added a fully synthetic/anonymised schema fixture, and
  covered empty, single-item, multiple-item, pagination-metadata, and complete
  KOSPI/KOSDAQ market-day cases.
- Compared a known 5:1 stock-split boundary using booleans only. Both reported
  close and listed-share counts moved by approximately the split factor, so
  schema `1.0` records `price_basis` as
  `provider_reported_unadjusted_nominal_ohlc`.
- Added schema version and price basis to configuration, snapshot validation,
  and manifest metadata. New immutable manifest identities include
  `schema-v1.0`, preventing an older first-write manifest from being reused as
  the current contract. The versioned KOSPI/KOSDAQ manifests contain neither a
  `serviceKey` field nor its value.
- Focused verification after the identity change passed **16 tests** and Ruff.
  G1 and G2 are complete. G3 availability-aware point-in-time enforcement is
  now the active goal; no model implementation has started.

## 2026-07-18 20:25 KST - G3 availability-aware PiT completion

- Added source-neutral `CompleteSnapshotRef`, `MarketDayEvidence`,
  `CompleteMarketSession`, typed calendar errors, contiguous civil-date
  coverage, and deterministic calendar fingerprints. An open session requires
  every configured market; an unknown date cannot be inferred as a holiday.
- Added availability policy `next-complete-business-session-1300-kst/v1` with
  timezone-aware `AvailabilityStamp` provenance and strict
  `available_at < first_execution_at`. The next fully evidenced market session
  is the conservative proxy for the provider's next business day; unresolved
  successors and equality fail closed.
- Added the FSC evidence adapter. Complete non-empty KOSPI and KOSDAQ artifacts
  create an open day; a complete dual-zero-row pair verifies a closure; a
  one-sided or mixed empty/non-empty pair is rejected. Persisted raw-page hashes
  are checked against the in-memory source bytes before evidence is created.
- Reworked `DailyObservationBuilder` and `DailyDatasetExampleBuilder` to require
  the resolver. Every context bar and the exact-cutoff same-date instrument
  identity carry matching availability policy/calendar provenance. Weekend and
  continuous-closure cases skip still-unpublished recent bars, stale identity
  forward-fill is rejected, and future labels remain disjoint from inputs.
- Kept date-only calendar helpers only for legacy fixture callers. An
  evidence-backed calendar now rejects that fallback, so the active path cannot
  bypass timestamped availability.
- Added DEC-011 and updated README, source contract, overview, and mutable state.
  Verification: `pytest` passed **61 tests** and `ruff check src tests` passed.
  No credential, provider row, external API call, model implementation, commit,
  or push was involved in G3.
- Read-only G4 audit found both older unversioned and schema `1.0` FSC artifacts
  for the same 2024-01-02 markets. Therefore G4 begins with an exact
  manifest/content-hash `SourceLockV1`; filesystem mtime or “latest” selection
  is forbidden.

## 2026-07-19 09:01 KST - G4 exact source lock and offline dataset completion

- Preserved the existing dirty worktree and completed `ArtifactRef`,
  `SourceLockV1`, the strict persisted-artifact reader, and the locked DART/FSC
  domain loader. Exact manifest/content hashes, suffix/collection registry,
  redaction, byte count, schema/price basis, raw/silver linkage, pagination,
  and same-row identity mismatches fail closed.
- Scoped `.gitignore`'s runtime `/artifacts/` rule to the repository root so
  `src/open_source_intelligene/artifacts/` is no longer silently ignored. Added
  `data/test-tmp/` to the ignored test-scratch zones; no provider data was
  deleted or moved.
- Added deterministic dataset output schema v1 and `osi-dataset build` /
  `python -m open_source_intelligene.dataset build`. The command requires an
  explicit source-lock path and does not load `.env`, credentials, or ingestion
  clients.
- Each processed build emits canonical `source-lock.json`, `build-spec.json`,
  `examples.jsonl`, `exclusions.jsonl`, `quality-summary.json`, and
  `build-manifest.json`. Re-running the same lock/spec reuses the exact
  `build_id` and byte-identical files; unexpected files or existing-content
  drift are fatal.
- Added retained-example serialization, decimal/date/provenance, immutable
  output drift, and end-to-end credential-free CLI tests. Added DEC-012 and
  updated README, overview, and mutable state.
- Initial default Windows temp tests failed because the user temp directory was
  inaccessible; a long workspace-local basetemp then exposed the Windows path
  limit. Verification with a short ignored workspace-local basetemp passed:
  `pytest -q -p no:cacheprovider --basetemp data/test-tmp/g4v4` reported
  **111 passed**, and `ruff check src tests` passed.
- No credential value, provider row, external API request, model code, commit,
  or push was involved. G5 small complete pilot is now the active phase.

## 2026-07-19 09:17 KST - G5 real pilot and data-quality gate completion

- Added a bounded `PilotCollector` and CLI that construct a lock only from the
  exact artifacts returned by the run. The collector reports count-only
  progress, records typed document failures without provider bodies, and
  validates the completed lock through the strict offline loader.
- Used the configured local DART and FSC credentials without inspecting,
  printing, or recording either value. The fixed pilot queried issuer
  `corp_code=00146232`, DART date 2024-01-02, and every weekday from 2023-09-25
  through 2024-01-10 for both FSC markets.
- The bounded external run completed one DART page, one disclosure, one original
  ZIP/silver document bundle, 78 classified weekdays, 70 complete open dates,
  8 dual-market zero-row closures, and 156 FSC snapshots. No document collection
  or normalization failure occurred.
- Created source lock
  `4ec57a56ba4afb2c407bcc73f95bf9385ced0fa5f8a1822ded896cb02efbeed3`.
  All exact manifests and provider data remain in Git-ignored local `data/`.
- Ran the credential-free 60-session, 1/3/5-horizon dataset build twice. Both
  runs returned build ID
  `b4d4c697dbb3c34925c2cac20a0b6e36660b73c9409d089fc469e63cacb168a3`
  and build-manifest SHA-256
  `481f0d2d045504f549b7d0338d1fc35c57fc209fb4cf2e48862d944efe36d700`.
  The result retained one example and excluded none.
- Added a credential-free aggregate pilot report. The example has exactly 60
  context and 5 label sessions; document-hash traceability, strict pre-receipt
  context, strict pre-entry availability, next-session entry, context/label
  disjointness, and one-ISIN continuity all pass.
- Added `docs/PILOT_DATA_CARD.md` and DEC-013. The card records the one-issuer
  selection limitation, correction marker, one recovered HTML member with 61
  structural blocks, nominal-unadjusted price basis, source revision limits,
  and the absence of any model/performance claim.
- Verification after the pilot/report code: `pytest -q -p no:cacheprovider
  --basetemp data/test-tmp/g5v3` passed **112 tests**, Ruff passed, and
  `git diff --check` found no whitespace errors. No commit or push was made.
- G1 through G5 are closed. Encoder/model work may now start from the locked
  pilot contract; final-test data remains forbidden for `K_max` or gate tuning.

## 2026-07-19 09:43 KST - G6 encoder adapters and trainable core completion

- Audited clean adjacent KoBigBird and PatchTST worktrees at exact commits
  `0d46da938def21fb8120b9a39a1aa52685353c5c` and
  `204c21efe0b39603ad6e2ca640ef5896646ab1a9`. Both license files are Apache-2.0
  bytes with SHA-256
  `1eb85fc97224598dad1852b5d6483bbcf0aa8608790dcc657a5a2a761ae9c8c6`.
- Locked KoBigBird weights to model-repository revision
  `8a37e13f8166f9c9ffbd32c4040ef0d919406b66`. The model card declares no
  weight-license metadata and has no license file, so local loading is allowed
  for research but redistribution is not claimed. Added `ADAPTER_AUDIT.md` and
  DEC-014.
- Added framework-neutral encoder/provenance contracts, a feature/label/audit
  input separator, and lossless structure-aware document token chunk plans.
  Every token maps back to its source DART block; explicit compute overflow is
  an error and never truncates.
- Added the KoBigBird adapter and a pinned-fork PatchTST adapter. PatchTST sees
  only the eight availability-gated raw FSC channels plus their observed masks
  and exposes pre-forecast-head patch states. Neither legacy fork requirements
  file was installed.
- Added input-conditioned learned candidate slots and gates, source-block and
  slot-market attention, sparsity/diversity terms, cross-modal fusion, and a
  positive-definite correlated Gaussian 1/3/5-session decoder. End-to-end NLL
  tests confirm gradients reach both encoder boundaries.
- Isolated model packages in the optional `model` extra: NumPy 2.2.6, PyTorch
  2.7.0 CPU, and Transformers 4.57.1. Version 4.57.0 was rejected after pip
  marked it yanked. A failed first PyTorch install was caused by the Windows
  long-path limit; it was repaired through temporary drive `T:` and that
  mapping was removed. No model weights were downloaded.
- Full verification passed **120 tests**, Ruff, and `git diff --check` (line-ending
  warnings only). No provider request, credential read, raw-data change,
  checkpoint, commit, or push occurred. G7 chronological selection and forecast
  provenance are now active.

## 2026-07-19 10:04 KST - G7 chronological evaluation and report contracts

- Added expanding walk-forward folds on entry/label session indices with label
  purge, a validation-to-test embargo, deterministic fold IDs, and correction-
  family isolation. Added an exact `CorrectionFamilyRegistry`; a missing receipt
  is fatal because the current DART index exposes only a correction marker, not
  reliable original/correction lineage.
- Added canonical model candidates and a selector that accepts validation scores
  only, requires identical fold sets, records finite `K_max`, and rejects any
  train/final-test metric. Added validation-only conformal scale calibration and
  horizon NLL, CRPS, coverage/error, direction, and rank metrics.
- Added a train/validation-only PyTorch fold trainer with early stopping, gradient
  clipping, sparse/diversity loss, and deterministic safetensors checkpoint bytes.
  `ModelTrainingBatch` rejects final-test input.
- Added constrained long-only replay with positive-score/tradability gates,
  max names/position, turnover participation, fees, two-way slippage, and
  square-root impact. Added full, document-only, market-only, structure-removed,
  and deterministic train-timing-shuffle ablations on identical sealed-test
  support.
- Added selected experiment/checkpoint provenance, main source/config code locks,
  full gate profiles, DART block and FSC patch evidence pointers, immutable model
  and forecast artifacts, and claim-scoped JSON/Markdown research reports. Raw
  provider text/rows are not copied into evidence cards.
- Added DEC-015, `IMPLEMENTATION_GOAL.md`, `MODEL_CARD.md`, and
  `EVALUATION_PROTOCOL.md`. The goal now separates G7 code completion from G8-G10
  corpus, real training, sealed-test, and portfolio execution.
- Full verification passed **139 tests**, Ruff, and `git diff --check` (line-ending
  warnings only). The verified model/evaluation/reporting code lock was
  `e8d671811de39ca05ca682b4248dd818628ee938f93f766944d45b98336fe8a8`
  across 23 files. No weights, provider data, credentials, external source calls,
  empirical metrics, commit, or push were produced. G8 corpus pre-registration
  and collection are now active.

## 2026-07-19 10:36 KST - G8 preregistration and resumable corpus collector

- Added `CorpusPlanV1` with immutable chronological train/validation/sealed-test
  periods, market coverage, Y/K query partitions of at most 92 inclusive days,
  KOSPI/KOSDAQ weekday plans, minimum support, horizons/seed, and hard DART page,
  disclosure, document, FSC weekday, external-request, and admitted-raw-byte
  budgets. `osi-corpus` emits the canonical plan plus query/date JSONL manifests.
- Added `CorpusSourceLockV1` for multiple complete DART queries sharing one FSC
  calendar. Strict readers and the credential-free dataset command now accept
  either the original pilot lock or the corpus lock without scanning the data
  root or selecting a latest artifact.
- Added a strict content-hashed collection ledger and `CorpusCollector` /
  `osi-corpus-collect`. Requests are reserved before dispatch; only complete
  query batches, one document outcome per receipt, and complete two-market FSC
  dates become resume boundaries. Resume verifies exact artifact hashes before
  skipping work; finalization requires all preregistered units and exact global
  receipt accounting.
- Preserved OpenDART `013` no-data bodies as one empty raw/bronze page so an
  empty planned query has exact evidence. Separated result-independent batch IDs
  from page-specific wire-query fingerprints, which differ across `page_no`.
- Audited the official OpenDART disclosure-index and original-document API
  guides. They expose correction markers/independent receipts but no documented
  original-receipt link. Added `CORRECTION_LINEAGE_AUDIT.md` and kept evaluation
  fail-closed instead of inferring families from report names, dates, or `rm`.
- Synthetic end-to-end collection finalized one two-query/five-weekday corpus,
  then resumed it with zero new client calls. A raw-byte cap test confirmed the
  request remains counted while an over-budget response is not admitted.
- Verification: `pytest -q -p no:cacheprovider --basetemp data/test-tmp/g8-full`
  passed **150 tests**; Ruff and `git diff --check` passed. The current main
  model/evaluation/reporting lock is
  `791ddb6d5960422dd17cb42890774f205d63d749f574a6786d788f3b637772f3`
  across 23 source/config files. No broad credentialed backfill, model-weight download,
  empirical training, commit, or push was performed. One concrete real corpus
  scope and authoritative correction-lineage source remain required for G8.

## 2026-07-19 10:51 KST - Official DART correction-lineage source resolved

- Re-audited the official DART filing detail for the fixed correction-marked
  pilot after the OpenDART API guides showed no original-receipt field. The
  public official viewer exposes `select#family` with explicit
  `rcpNo=<14 digits>` option values for the original and correction versions.
- Added `DartCorrectionFamilyClient`, exact UTF-8 HTML parsing that ignores
  visible labels, raw/bronze persistence, strict artifact registry entries,
  `CorrectionLineageLockV1`, full-corpus assignment loader, and bounded
  `osi-lineage`. Missing/duplicate selectors, invalid receipt values,
  conflicting overlapping snapshots, missing marked receipts, raw/normalized
  drift, or source-lock mismatch fail closed.
- Ran one public, credential-free viewer request for the already fixed pilot
  under a 1-request/2-MiB cap. The 40,772-byte exact page exposed seven official
  family receipts. The current one-receipt corpus received one assignment under
  lineage lock
  `3b7c3e07d9192c27e2b581e042dc17c593aa29520a058727d388f0a8a89a9b72`
  and registry
  `00b2887c78ccaaea62e28789d8d256012a1e503248fc2bcd149864f04bbce1fb`.
- Re-ran the same command. It strictly restored the existing artifacts/lock and
  emitted the same IDs with zero external requests. Exact raw HTML and receipt
  rows remain in Git-ignored `data/`; no visible report label or provider body
  was added to tracked artifacts.
- Added DEC-017 and corrected the earlier API-only audit conclusion: the APIs
  have no lineage field, while the official viewer does. A full-corpus lineage
  run still depends on first freezing and collecting the concrete G8 corpus.
- Final verification passed **154 tests**, Ruff, and `git diff --check`. The
  updated 26-file model/evaluation/reporting code lock is
  `d76e3b02c1b2edb6155b649b94b80019fb75145254981b4929d57881db7f19fd`.

## 2026-07-19 13:19 KST - G0 reproducible pre-execution baseline frozen

- Audited the accumulated source/PiT/model/evaluation prototype against the new
  strict G0–G12 objective. The earlier Worklog G1–G8 labels remain unchanged as
  historical implementation phases; they do not mean the stricter empirical
  goals are complete. No meaningful real-corpus fit, validation selection or
  calibration, final refit, or sealed-test open has occurred.
- Fixed the reproducibility boundary at Windows x86-64 CPython 3.12.13. Added a
  fully transitive hash-locked binary dependency set, exact lock metadata,
  pinned build/dev/model tooling, LF/CRLF attributes, project-local bootstrap and
  verification commands, and a Windows short-path runbook. Dependency-lock
  SHA-256 is
  `c1c1cec6418c0a2abc0aeb34c0f394b857982cdd447c438cb42958dbc4913838`.
- Verified a disposable clean environment through a temporary `T:` mapping. It
  installed only the locked wheels, built the editable package without
  dependency resolution or build isolation, passed `pip check`, checked both
  clean adjacent forks and their LICENSE hashes, passed Ruff and **162 tests**,
  and emitted the exact runtime inventory. The mapping was removed. Repository-
  local Git now uses `core.longpaths=true`; no system-wide setting changed.
- Pinned adjacent KoBigBird source at
  `0d46da938def21fb8120b9a39a1aa52685353c5c` and PatchTST at
  `204c21efe0b39603ad6e2ca640ef5896646ab1a9`. Both LICENSE hashes are
  `1eb85fc97224598dad1852b5d6483bbcf0aa8608790dcc657a5a2a761ae9c8c6`.
  The current KoBigBird adapter still executes the pinned Transformers model-
  repository implementation, not the adjacent source tree. Revision
  `8a37e13f8166f9c9ffbd32c4040ef0d919406b66` remains local-only because exact
  tokenizer/weight file hashes and weight rights are unresolved.
- Expanded the main code lock from the old model-only subset to every package
  Python file plus declared dependency/runtime configuration inputs. The
  checked-in 78-input file manifest is
  `configs/executable-code-lock.json`, tree SHA-256
  `48ddf287dfaadb8c008f612d6a81c44abb6caf216e671a7fe387c6a6b092f97c`;
  the verifier and regression suite fail on drift.
- Corrected baseline integrity defects found during audit: seed and deterministic
  mode now precede model construction; PatchTST rejects dirty forks and preserves
  missingness masks through mask-aware normalization; checkpoint manifests parse
  safetensors and bind their tensor manifest; metric/calibration contracts reject
  duplicate or mixed-partition support; forecast/report contracts reject invalid
  non-finite distributions and require explicit test-seal evidence. Equal-support
  digests, strict persisted dataset gates, full replay lifecycle, and end-to-end
  trace remain explicitly assigned to later strict goals.
- Scanned 142 candidate tracked/untracked files without printing values or raw
  rows. Three non-placeholder local `.env` values had zero exact matches;
  high-confidence private-key/cloud/token patterns had zero paths; no candidate
  file was at least 1 MiB, used a raw/bronze/silver/sealed/weight/checkpoint path,
  or had a weight/archive/provider-binary extension. Ignore guards for `.env`,
  data zones, test scratch, safetensors, and checkpoints all passed.
- Updated the model card, architecture, overview, current state, and
  reproducibility guide to describe this as a pre-execution prototype baseline.
  Added DEC-018. Existing ignored raw/provider artifacts were preserved; no
  credentialed or public provider request, weight download, empirical training,
  external message, deletion of unrelated content, push, or publication occurred.
- The local commit containing this entry is the unpushed G0 prototype baseline;
  its pre-G0 parent is
  `780d208eb0e674aa5cf1bc3e285ef1ea116cc430`. Exact next work is G1:
  implement canonical immutable `ExecutionPlanV1`, strict persisted-dataset
  gates, and sealed-label isolation before choosing dates or making source calls.

## 2026-07-19 14:17 KST - IRVS scope lock and first integration boundary

- Started the user-authorized DART × FSC Interview-Ready Research Vertical Slice
  while preserving local G0 commit `ed92d1e` and the strict G1–G12 roadmap.
- Added a canonical IRVS plan contract and checked-in plan ID
  `4c15178d99722d4b0051c5fdeee39009700829857999b79a92abceb6ea8418da`.
  The plan fixes result-blind listed-issuer hashing, disjoint 12/4/4 issuer
  quotas, at most five receipts per issuer/partition, 100 selected documents,
  CPU training, one model configuration, two baselines, and one test stage.
- Initial compact dates were rejected before source calls because five-session
  train and validation labels would cross the next partition. Moved train and
  validation earlier and expanded only the market lookback start to 2023-09-04;
  this keeps train/validation/test label windows separated rather than accepting
  an origin-only leakage weakness.
- Extended the existing corpus collector contract to admit a deterministic
  selected document scope while retaining complete Y/K index evidence. Added
  strict reuse of plan-bound FSC snapshot references, so the prior 156 snapshots
  can be hash-verified and seeded into a new ledger without network calls; only
  planned dates absent from that lock may use the FSC client.
- Added the strict manifest-bound dataset reader, fixed entry-session split with
  label purge and correction-family isolation, and audited train/validation
  batching with test fail-closed. The reader restored the existing one-example
  pilot using only its explicit build ID and manifest SHA; no provider row was
  printed or copied.
- The focused plan/collector checks pass six tests; the dataset/split/batching
  related suite passes 27 tests; Ruff passes and `git diff --check` is clean for
  those surfaces. The full suite reached 171 passes with only the expected
  executable-code-lock drift, which remains root-owned until this implementation
  batch is complete.
- Audited the real encoder boundary without downloading weights. The pinned
  KoBigBird snapshot is approximately 458 MB and CPU extraction is the material
  runtime cost. The pinned PatchTST source publishes no compatible checkpoint;
  DEC-019 therefore records it as a deterministic untrained frozen feature map,
  never a pretrained model. No provider request, weight download, model fit,
  test-label access, credential output, commit, or push occurred in this entry.

### 14:26 KST correction

- After the leakage-safe dates expanded the DART index interval to one month,
  raised only the hard index-evidence cap from 80 pages/8,000 rows to 150
  pages/15,000 rows before any provider call. The selected issuer/document scope
  remains exactly 12/4/4 issuer slots and at most 100 documents; the external
  request cap remains 500. The corrected immutable IRVS plan ID is
  `a6d2007505dfab90146c4fb3ac8b1a1e4e0130570658a56fd33bc315dd366a33`.

## 2026-07-19 14:51 KST - IRVS credential-free execution boundary completed

- Completed the fixed pre-execution path from selected corpus evidence through
  strict dataset restoration, retained-receipt correction lineage, label-purged
  chronological split, frozen embeddings, head-only CPU training, aligned
  predictions, two baselines, probabilistic metrics, SVGs, and a terminal report
  manifest. No source/provider request, model-weight download, real fit, or test
  evaluation occurred in this implementation entry.
- The dataset reader verifies the exact build and manifest, losslessly restores
  typed examples, and recomputes source/calendar/input/label invariants. Training
  batching remains fail-closed for TEST. A separate inference-only batch type is
  the sole fixed-test input surface.
- Scoped correction-lineage collection now derives every receipt from the exact
  restored dataset, rejects receipts outside successful documents or the locked
  DART index, and reuses an exact lineage lock with zero viewer calls. The CLI
  requires the externally reported lineage-lock ID.
- Added real local KoBigBird safetensors identity/loading and a frozen PatchTST
  random-feature identity at seed 1729. Cache IDs bind the plan, dataset
  build/manifest, fixed split, correction registry, executable code, full
  encoder identities, input hashes, tensor hashes, and support. Windows path
  escape, symlinks, unexpected tree entries, stale code, changed inputs, and
  resident-memory excess fail closed.
- Added deterministic CPU smoke-fit and full head training with validation NLL
  early stopping, gradient checks, tensor/time caps, and a head-only safetensors
  checkpoint. Immutable training artifacts record the first runtime and strictly
  reuse the same logical run when only repeat wall-clock time differs.
- Added aligned TRAIN/VALIDATION/TEST inference, immutable validation/test
  predictions, train-only zero-return and historical-mean baselines, horizon
  NLL/CRPS/MAE/direction/80% coverage, deterministic plots, and a write-once
  report path binding the entire local artifact chain. The PatchTST encoder is
  explicitly recorded as deterministic and untrained, never pretrained.
- Ruff and focused artifact/model checks pass. The full suite passes **214
  tests** with only the expected stale executable-code-lock assertion; the lock
  refresh and local implementation-boundary commit are the next actions. No
  credential value, provider row/text, DART document, weight, checkpoint, push,
  publication, or unrelated workspace content was exposed or changed.

### 14:54 KST verification continuation

- Refreshed the executable-code manifest to 94 package/config/dependency inputs,
  tree SHA-256
  `e3bfa5447336e4b4351555e4713dbbc0cc7a0f7289c99baedbb19c337b6d128b`,
  and updated dependency metadata for the unchanged locked wheel set after
  registering the `osi-interview` command.
- The exact project verifier passed dependency integrity, both clean pinned
  adjacent forks and LICENSE hashes, executable-lock verification, Ruff, **215
  tests**, Git diff checks, and the locked Windows CPython 3.12.13 CPU runtime
  inventory. This supersedes the pre-refresh 214-pass/stale-lock line above.

### 14:56 KST count correction

- The refreshed executable-code manifest contains 95 inputs, not 94 as stated
  in the immediately preceding continuation; its tree SHA-256 is unchanged.

### 15:06 KST provider-call gate hardening

- A final independent review found no P0 source, model, shape, or artifact-chain
  defect. Before any real call, added fail-closed project path policy: IRVS plan
  and credentials must use the checked-in config and ignored `.env`; provider
  data/datasets must stay below ignored `data/`; weights, caches, training,
  predictions, evaluation, plots, and reports must stay below ignored
  `artifacts/`. This protects extensionless Hugging Face blobs and
  provider-derived JSONL from accidental `git add -A` exposure.
- Exact interrupted embedding staging is now safely removed only after verifying
  its deterministic name, real-directory type, and direct containment in the
  cache root; a retry recomputes with count-only progress. Existing complete
  caches still require full hash/input/identity verification.
- Added a write-once TEST-stage lock bound to code, plan, dataset, split,
  correction lineage, cache, training run/manifest, and checkpoint. It is
  created before TEST targets are materialized; any repeat invocation fails
  before reopening TEST. A process failure after opening is intentionally
  fail-closed rather than silently evaluating again.
- Focused path, TEST-stage, cache-restart, corpus, dataset, and lineage checks
  pass 34 tests. The executable lock and full verifier must be refreshed once
  more before the local implementation-boundary commit.

### 15:10 KST final pre-execution verification

- Refreshed the executable-code manifest to 96 inputs at tree SHA-256
  `c8f0fd410bcde8c92cf5f75400adcd48d91e6a55beb654d53657004cd00a43e0`.
- The exact verifier passed dependency integrity, clean pinned adjacent forks
  and license hashes, executable-lock verification, Ruff, Git diff checks,
  the locked Windows CPython 3.12.13 CPU inventory, and all **218 tests**.
- The sole transient failure was a path-policy test whose `tmp_path` became an
  allowed `data/` descendant under the verifier's isolated base directory. The
  test now uses an explicit forbidden project location; the production path
  policy was not weakened.
- No credential value, provider payload, model weight, checkpoint, evaluation
  result, publication, push, or unrelated workspace content was exposed or
  changed. The next action is the local implementation-boundary commit, then
  the fixed real IRVS execution.

## 2026-07-19 15:17 KST - Fixed real IRVS corpus collected

- Created local implementation-boundary commit `75d5227` and installed the
  editable package without changing the locked dependency set. The new
  `osi-interview` entry point and existing corpus entry point both load.
- Executed only plan
  `a6d2007505dfab90146c4fb3ac8b1a1e4e0130570658a56fd33bc315dd366a33`.
  The collector reused all 156 G0 FSC snapshots and fetched the missing 30 FSC
  snapshots for 15 weekdays. It locked 2 DART queries, 91 pages, and 9,011
  indexed disclosures, then selected 20 issuers and downloaded all 38 selected
  documents with zero unavailable or normalization failure.
- The completed corpus used 174 of 500 external requests and 13,901,849 of
  2,147,483,648 raw bytes. Corpus source-lock ID is
  `d730a32d7070cd906a46c3eae32fb64deb2e896686352c3cd725ba915dfc8833`;
  collection-ledger ID is
  `e7aafe2d34b85ae57639aed934747c44575ec5d1ec3604f76464ffaa909e1d87`.
- Only counts and immutable IDs were printed. Credentials and provider payloads
  remain in ignored project-local paths. No lineage viewer call, model download,
  fit, validation result, or TEST-stage open occurred.

### 15:18 KST strict dataset and pre-lineage budget

- Built all 38 selected observations from the exact corpus lock with 60 prior
  sessions and 1/3/5-session labels. Dataset build ID is
  `6e0270a38fad96d8fe8953d7ba6dcbcebf6529b1813e10676e36ea450fb2a077`;
  manifest SHA-256 is
  `54c48e727202392cefc3958d0a4707d627e61e415b091c38a3f10dffe3e221d0`.
  The other 8,973 indexed disclosures are explicitly excluded rather than
  silently entering training support.
- Before any DART viewer request, fixed the lineage collector's remaining
  global caps to **326 requests** and **2,133,581,799 raw bytes**. These are
  exactly the original plan caps minus completed corpus usage; request-before-
  dispatch enforcement therefore cannot exceed the preregistered overall
  envelope. No viewer call had occurred when these limits were recorded.

### 15:21 KST real-data reader correction before lineage

- The first lineage invocation failed before network dispatch because strict
  restoration inferred a date from each receipt-number prefix. Aggregate-only
  inspection found 59 such mismatches among 8,973 exclusions, all
  `missing_document`: provider `rcept_dt` was one to four calendar days later.
  Retained examples and immutable files were unchanged; viewer usage remained
  zero.
- DEC-020 now treats normalized OpenDART `rcept_dt` as the event date and the
  14-digit receipt number as an opaque identifier. The reader verifies source-
  lock date coverage instead of unsupported prefix equality. A positive real-
  shape regression and a negative outside-coverage regression preserve both
  compatibility and fail-closed behavior.
- Focused dataset/lineage tests pass, and the exact real build restores all 38
  examples plus 8,973 exclusions with its original build ID and manifest hash.
  The already recorded 326-request/2,133,581,799-byte lineage limits remain
  unchanged for the first actual viewer dispatch.
- Removed the same prefix-date assumption from corpus-lock construction. Exact
  document identities still contain their opaque receipt number, and strict
  domain restoration still requires every document receipt to occur in the
  hashed index pages. Corpus/source-loader/dataset/lineage focused verification
  passes all 39 tests.

### 15:34 KST receipt-date contract verification

- Refreshed the 96-input executable-code lock to tree SHA-256
  `bec1d84d81d1dfb3bab203df359837f1672b3ecb1d88c9b4c7e8fa8c7db53849`.
- The exact project verifier passed dependency integrity, clean pinned adjacent
  forks and license hashes, executable-lock verification, Ruff, Git diff checks,
  the locked Windows CPython 3.12.13 CPU inventory, and all **221 tests**.
- The real dataset still restores 38 retained examples and 8,973 explicit
  exclusions at its unchanged build and manifest IDs. No lineage viewer
  response, model download, embedding extraction, training, TEST-stage open,
  credential output, raw payload output, push, or publication occurred.

### 15:38 KST retained lineage and fixed split completed

- Collected only the correction-marked subset needed by the 38 retained dataset
  receipts. Six official DART viewer requests admitted 312,912 raw bytes. The
  immutable correction-lineage lock ID is
  `0b1f8014e537e9b0b8b90e2776f767ceab539eb495f148550ed49de1989fd1e6`;
  all 38 receipts are assigned under registry ID
  `8266ce546559dd03fcce732c68296d5843b5bdfddda3bc6a257497c88fb2df56`.
- Strictly restored the corpus, dataset, retained lineage, and fixed plan in one
  runtime context. Split ID is
  `b7cb3f5ad23c27d1481f86a9be06272b0ac1efebaa3f9050cf07f43261973df9`.
  It retains train/validation/test support of **23/7/8**, has zero label-boundary,
  outside-window, or earlier-family exclusion, and exceeds the fixed 12/3/3
  minimums without changing the plan.
- No model weight was downloaded, no embedding or fit was computed, and no
  TEST prediction/metric stage was opened. The next implementation action is a
  write-once, code-bound embedding preflight manifest required by the cache CLI.

### 15:41 KST embedding-preflight execution gate implemented

- Added canonical `EmbeddingPreflightManifestV1` with strict canonical parsing,
  ID/support digest reproduction, partition disjointness, complete exclusion
  counts, symlink rejection, and immutable exact-write reuse. It binds plan,
  source, dataset, lineage, registry, split, and executable-code identities but
  contains no provider values or targets.
- Added `osi-interview prepare`. It restores every pre-model artifact, rebuilds
  the fixed split, converts all retained examples to label-free encoder inputs,
  and writes the preflight receipt. `osi-interview cache` now requires the
  manifest plus external preflight ID and rejects drift before loading either
  encoder.
- Ruff and 31 focused plan/dataset/lineage/preflight/CLI tests pass. No model
  download or embedding execution occurred. The executable-code lock and full
  verifier remain to be refreshed before the real preflight receipt is created.

### 15:43 KST embedding-preflight gate verification

- Refreshed the executable-code manifest to 97 inputs at tree SHA-256
  `f6d21951da5e69dfa7658502dbd12b1dec3f1eadc523f793809a7f23d96aa8db`.
- The exact verifier passed dependency integrity, clean pinned adjacent forks
  and license hashes, executable-lock verification, Ruff, Git diff checks, the
  locked Windows CPython 3.12.13 CPU inventory, and all **225 tests**.
- No model snapshot, tokenizer, encoder state, embedding tensor, fit, or TEST
  result was created. The next action is to commit this code boundary and create
  the actual immutable preflight receipt from the already fixed 23/7/8 split.

### 15:45 KST real embedding preflight frozen

- Ran `osi-interview prepare` twice against the exact plan, corpus-backed
  dataset, correction-lineage lock, and fixed split. Both runs produced
  preflight ID
  `4d04653fb333c21e96c3fa080e0065e01908b3e562c27e42444f8bd11040c197`
  and embedding-support SHA-256
  `4c3e5ebad72c654fe30e3afa380a642e2e3222eade328b09b2b5d692f1b1892e`.
- Strictly reparsed the immutable ignored manifest and confirmed 38 disjoint
  label-free inputs on the fixed 23/7/8 support. The receipt binds executable
  code tree `f6d21951da5e69dfa7658502dbd12b1dec3f1eadc523f793809a7f23d96aa8db`.
- Added a public-safe handoff containing the exact next KoBigBird fetch and
  preflight-required cache commands. No model/tokenizer file was downloaded,
  no embedding tensor was generated, and no training or TEST stage was opened.

### 15:47 KST embedding handoff final audit

- The exact verifier again passed all **225 tests**, Ruff, dependency and
  adjacent-fork integrity, executable-code lock, Git diff checks, and the locked
  Windows CPython 3.12.13 CPU runtime after the real preflight and handoff were
  recorded.
- Scanned 172 tracked/untracked commit candidates against three configured local
  secret values without printing them: exact matches, large files, provider/model
  binary files, and ignored-zone candidates were all zero. The local artifact
  root contains only corpus, lineage, and preflight JSON artifacts.
- Confirmed that neither the KoBigBird Hugging Face cache nor the frozen
  embedding-cache directory exists. The implementation is intentionally stopped
  at the requested boundary: the next operation is the documented pinned model
  fetch, followed by the preflight-required cache command.

## 2026-07-19 16:17 KST - IBM Granite PatchTST compatibility audit

- Performed a non-adopting compatibility audit before official embedding
  extraction. Resolved `ibm-granite/granite-timeseries-patchtst` to immutable
  revision `7fe295d8bc8fbac8041b60ab351882634165517f` with Apache-2.0 model-card
  metadata and downloaded its four required public files only under ignored
  `artifacts/model-audits/`. The 2,472,368-byte safetensors file hashes to
  `c7fca6ed95f1b0c2be80f421f100ad744b0334b598b1fbacd4f5a5e01afdcc4f`.
- Loaded the original `PatchTSTForPrediction` under the locked Python 3.12.13,
  PyTorch 2.7.0 CPU, Transformers 4.57.1 runtime with zero missing, unexpected,
  mismatched, or errored key. The checkpoint contains 70 base-model tensors and
  only two forecast-head tensors.
- Verified a 60-session adaptation with both eight and sixteen channels. No
  learned parameter conflicts; the sole shape change is a non-trainable
  sinusoidal position table from 43 to six rows. A deterministic adapter can
  retain the checkpoint CLS row plus the final five patch-position rows. Channel
  duplication and permutation checks were exact, outputs were finite and
  bitwise deterministic, and every encoder parameter was frozen.
- Exercised only the 38 label-free preflight market inputs. Across 2,280 sessions
  all eight raw channels had zero missing values. The eight-channel output was
  `[38, 8, 6, 128]`; the sixteen-channel variant added only constant redundant
  mask-channel states. No target, validation metric, TEST metric, training, or
  official cache was used or created.
- Connected the flattened `[38, 48, 128]` state to the existing fusion and
  Gaussian decoder. It produced finite `[38, 3]` means and positive-definite
  `[38, 3, 3]` scales. A one-thread full-support encoder pass took approximately
  0.17 seconds; the complete multi-model audit peaked at approximately 765 MB,
  below the 8 GiB IRVS budget.
- Recorded the technical pass and rejected shortcuts in
  `docs/IBM_PATCHTST_COMPATIBILITY_AUDIT.md`. DEC-019, the checked-in plan,
  executable-code lock, preflight, corpus, dataset, lineage, split, and official
  embedding boundary remain unchanged. Adoption would require a new
  parent-bound model amendment and regenerated preflight before results.

## 2026-07-19 19:18 KST - Frozen encoder cache completed

- Adopted the audited IBM PatchTST pre-head encoder through DEC-022 and
  parent-bound amendment
  `7b1f2c725e967c3a28e872bf7bbdcae8c9d400998f0011b16df5a2462bbda20a`.
  The amendment pins the exact IBM files, keeps the forecast head absent,
  freezes both encoders, and retains KoBigBird inference chunk batch size one.
- Performed a label-free size audit over the fixed 38-example split. The support
  contained 1,319 KoBigBird chunks; the 916-chunk VALIDATION and 186-chunk TRAIN
  outliers accounted for 1,102. Fixed a 32-chunk resource ceiling before any
  validation or TEST metric and excluded those two observations without
  truncation. Corpus, dataset, lineage, and fixed split IDs remain unchanged;
  encoder support is now 22/6/8, 36 observations, 217 chunks, maximum 26.
- Refreshed the 100-input executable-code lock to
  `50387fbb09d209e1ff46afc7b33700a06e1e1212f5540febda6d0d9570d6ac21`.
  The exact verifier passed dependency and adjacent-fork integrity, Ruff, Git
  diff checks, the locked CPU runtime, and all **227 tests**.
- Created immutable preflight
  `30e8ce05ae50b8fcc9cc3f8ec1f59e1abf8960b8fb6b852ada2bd7beed77c780`
  on support digest
  `347d27880bd28ffb1706f6c445a38ba05304e54277919b54072553aa20304b94`.
  Built all 36 KoBigBird and IBM PatchTST embedding pairs with per-observation
  progress, zero truncation, and no restart under cache ID
  `c4cadb1f125d7cdc1361d084a0188eaafa88f955e8fd641b2f944ed8d8b9cd6d`;
  its manifest hashes to
  `4c2062f2d630a838550826e8f9b90acd6774864d4ee5809ed37b5adb853de261`.
- Strict cache restoration and a target-free head-only smoke passed. The head
  produced finite `[4,3]` means and `[4,3,3]` positive-diagonal Gaussian scales
  with 3,631,370 trainable parameters and no encoder state in the checkpoint
  boundary. Fixed TRAIN/VALIDATION/TEST samples re-encoded bitwise identically
  for both encoder states and masks.
- Audited the 39-file, 21,358,227-byte cache. All document states have hidden
  width 768, every market state is `[48,128]`, both excluded IDs are absent,
  and metadata contains no raw text, market values, labels, targets,
  credentials, or API keys. No training, validation metric, TEST label,
  prediction, metric, commit, push, or publication occurred. Stage 4 CPU head
  training is the exact next action.

## 2026-07-19 19:48 KST - Decoder-independent cache compatibility

- Added canonical compatibility receipt
  `0d1e3047525471a67d98f87aa886beae8bd957d0e754c9c0c36aff407a2a9227`
  for the existing 36-observation cache. It retains the cache's legacy global
  code identity and separately binds its manifest, build spec, support, encoder
  identities, and encoder/cache code boundary
  `ee228d5b59a5f9f6012bd0b433076b21a9554dde4296e72f114fbb4944dcf55b`.
- Replaced the cache loader's current-global-code equality check with the new
  strict receipt check. Decoder, fusion, slot, training, and reporting changes
  can now reuse the immutable embeddings; any selected encoder/cache-code drift
  or cache/receipt tampering is rejected. `verify-cache`, `train`, and
  `evaluate` require the exact checked-in receipt and report its identity.
- Verified that a decoder-only file change leaves the encoder/cache lock stable,
  a selected encoder change alters it, and receipt, cache-manifest, and
  encoder-code tampering fail closed. The actual ignored cache strictly restored
  all 36 entries under the receipt and repeated the target-free head smoke with
  finite `[4,3]` means, positive-diagonal `[4,3,3]` scales, no encoder state,
  and `target_accessed=false`.
- Refreshed the 102-input executable-code lock to
  `07fea9d8bb6f444b9d3a9acf921223c142417b21fffc2e6ea40d430cee165583`.
  No encoder was rerun, no cache artifact was changed, and no training,
  validation metric, TEST label, TEST prediction, or TEST metric was opened.

## 2026-07-19 20:06 KST - Stage 4 CPU head training complete

- The first authorized Stage 4 invocation stopped before artifact publication
  because its four-epoch smoke gate compared TRAIN loss even though checkpoint
  selection uses VALIDATION NLL. Reproduction on the fixed first TRAIN and
  VALIDATION batches showed transient TRAIN loss `1.31 -> 97.37 -> 50.41 ->
  9.08` while VALIDATION NLL improved `133.67 -> 52.09 -> 9.01 -> 4.72`.
  Aligned only the smoke acceptance criterion with the already fixed checkpoint
  criterion; seed, optimizer, decoder, supports, and all model hyperparameters
  remain unchanged. A regression test covers the transient-TRAIN-loss case.
- Refreshed the 102-input executable-code lock to
  `2c43518275a14d0139c838f69272e271b76e032fca0a413cf3f057d61d2be907`.
  The decoder-independent cache receipt remained unchanged and strictly
  accepted the original 36-observation cache after this orchestration-only
  revision, directly proving the intended compatibility boundary.
- Trained the fixed 3,631,370-parameter head on 22 TRAIN observations and used
  six VALIDATION observations for checkpoint selection. Run
  `3741d772d475950933688d64cf9cc07e801654bef8ef20d76e8dede3ac2baa09`
  selected epoch 15 at VALIDATION NLL `-3.264897584915161`, stopped early after
  22 recorded epochs, and took 8.39685790000658 seconds for the main CPU fit.
- Persisted canonical manifest
  `aa35cdd6a8167d43f6eef16fc2d2bcd15148c384e48d1ce3b714197e205c8edf`
  and 14,528,080-byte checkpoint
  `6c073c6c5fd5305b32393f6f3b0a356d7e2fa88a58b939b775bfb382dc6fc2b3`.
  Strict independent restoration verified all 27 finite float32 tensors and
  exact parameter count: 3,548,161 slot, 82,624 fusion, 585 Gaussian decoder,
  and zero encoder tensors.
- Reloaded the best checkpoint and ran a VALIDATION-only pre-TEST forward smoke:
  finite `[4,3]` means, positive-diagonal `[4,3,3]` scales, and no TEST batch
  construction. TEST lock, prediction, evaluation, plot, and report paths all
  remain absent. The exact parsed Stage 5 command is now documented; no TEST
  label, prediction, or metric was opened.
- The exact project verifier passed dependency integrity, clean pinned adjacent
  forks and license hashes, the executable-code lock, Ruff, Git diff integrity,
  the locked CPU inventory, and all **232 tests**.

## 2026-07-19 20:15 KST - Stage 5 single fixed TEST complete

- Reconfirmed that the run-specific TEST lock, prediction, evaluation, plot,
  and report paths were absent, while Stage 4 training run
  `3741d772d475950933688d64cf9cc07e801654bef8ef20d76e8dede3ac2baa09`
  and executable code lock
  `2c43518275a14d0139c838f69272e271b76e032fca0a413cf3f057d61d2be907`
  remained exact. Executed the documented evaluation command once.
- Wrote upstream-bound TEST-stage lock
  `aee554f7b441e1381e3137dc1bac5e3c75295e5053fcc82ed765157d55a0dc6f`
  before materializing the fixed eight TEST rows. Persisted prediction artifact
  `d1c1fdd6d0ba5d68f8b972aa11d540f8e2a52daefeb9deff39b5a1b79594cb5c`,
  evaluation result
  `28eab5ed28d8a892805d5bc7a673fa1cdc6a95b7a41a0552c83659999ba4da66`,
  and report
  `da6568f13d6b7d12dee962833251438cebed5b39b43c985115d9792b8fc3d28f`.
- Strictly restored the exact 22 TRAIN actual, six VALIDATION prediction, and
  eight TEST prediction rows. Independently verified canonical report/result
  IDs, prediction and evaluation manifest hashes, TEST-lock ID/hash, all 12 SVG
  byte counts and hashes, distinct support digests, and marker
  `single-test-evaluation-after-validation/v1`. Reissuing the same command was
  rejected before TEST reopening.
- On fixed TEST, the model's three-horizon averages are NLL `-0.9690`, CRPS
  `0.04285`, MAE `0.04839`, direction accuracy `0.2917`, and 80%-interval
  coverage `1.0`. It does not beat either zero-return or train-historical-mean
  baselines on NLL, CRPS, or MAE; direction accuracy ties zero-return overall
  and trails the train mean. The result is recorded as a bounded negative
  performance result, not reinterpreted or tuned after TEST.
- The exact post-TEST verifier passed dependency integrity, clean pinned
  adjacent forks and license hashes, executable-code lock, Ruff, Git diff
  integrity, locked CPU inventory, and all **232 tests**.

## 2026-07-19 20:50 KST - Stage 6 interview delivery packaged

- Added `docs/INTERVIEW_PACKAGE_KO.md` with a one-sentence definition,
  30-second and two-minute narratives, end-to-end flow, fixed result, honest
  limitations, expected questions, forbidden claims, and next-experiment
  priorities.
- Derived the implemented tensor algebra directly from code and frozen cache:
  raw market `[60,8]`, IBM pre-head `[8,6,128]`, flattened market `[48,128]`,
  variable document `[B_i,768]` with actual `B_i=16..785`, slot attention
  `[n,4,B_*]`, market attention `[n,4,48]`, fused `[n,64]`, mean `[n,3]`, and
  Cholesky `[n,3,3]`. Recorded all matrix dimensions, equations, objective, and
  exact `3,548,161 + 82,624 + 585 = 3,631,370` parameter derivation.
- Added `docs/INTERVIEW_RUNBOOK_KO.md` with a read-only quick start, environment
  verifier, exact cache smoke command, plot commands, artifact map, TEST replay
  prohibitions, backup/troubleshooting guidance, and the gated sequence for a
  separately isolated new experiment.
- Added read-only `scripts/show_interview_result.ps1`. It requires the fixed
  report/evaluation/TEST/training IDs and prints the complete horizon-by-method
  TEST table without invoking an encoder, trainer, network client, or evaluator.
  Executed it successfully against the frozen local result.
- Linked the package and runbook from the root README and Stage 5 handoff. The
  bounded IRVS is now complete through Stage 6; the strict G1–G12 MVP remains a
  separate future scope.
- Cross-checked every documented shape and component parameter count against the
  frozen cache and training manifest. The exact final verifier passed dependency
  integrity, adjacent-fork/license hashes, executable-code lock, Ruff, Git diff
  integrity, CPU inventory, and all **232 tests**.

## 2026-07-19 22:30 KST - Separate Intel Arc batch-four path implemented

- Added DEC-024 and canonical XPU experiment config
  `6c6b9ef2a14ef01a929159e7cbe5892fcf599e2f90add327f34bc65f5948ab6d`.
  It binds the parent plan/amendment and official CPU cache while fixing
  `xpu:0`, float32, seed 1729, deterministic algorithms, KoBigBird chunk batch
  four, one controller, one XPU worker, one in-flight task, and no target
  access.
- Added isolated `xpu-doctor` and `xpu-cache` commands. The latter creates only
  under `artifacts/interview-xpu-a6d200/`, verifies the CPU cache and manifest
  before and after execution, moves one frozen copy of each encoder to the
  device-owning worker, synchronizes every task, writes per-observation
  progress, and emits an immutable device/thread/task/timing receipt.
- Added a post-publication bitwise audit that re-encodes one label-free input
  from each of TRAIN, VALIDATION, and TEST against the new XPU cache. CPU and
  XPU cache IDs remain distinct; no backend-dependent tensor can overwrite the
  official CPU cache.
- Audited the fixed label-free support without model forward or target access.
  Its 36 observations contain 217 chunks with per-observation counts 1..26.
  Batch four requires exactly 70 KoBigBird forward calls, 147 fewer than batch
  one. A first full cache would submit 36 document, 36 market, and one transfer
  task, followed by six partition-stratified determinism tasks; at most one
  top-level task is in flight.
- Added isolated environment and run scripts plus
  `docs/INTEL_XPU_ENCODING_KO.md`. Focused Ruff and 12 tests pass for config
  canonicality, path isolation, task serialization, thread separation,
  readiness failure, and receipt rules.
- Read the installed Intel Arc device through the Windows PnP inventory. Main
  driver `31.0.101.5007` is below the official PyTorch 2.7 XPU minimum
  `32.0.101.6739`; the current environment is `torch 2.7.0+cpu`, XPU count zero.
  Readiness therefore failed closed before XPU environment installation,
  model transfer, encoding, or cache creation. The official CPU manifest still
  hashes to
  `4c2062f2d630a838550826e8f9b90acd6774864d4ee5809ed37b5adb853de261`.
  A user-authorized driver update and reboot are the exact external blocker.

## 2026-07-19 23:10 KST - Intel Arc driver and isolated XPU runtime ready

- Identified the laptop as LG gram `16Z90S-GA5CK` with Intel Arc PCI device
  `VEN_8086&DEV_7D55`. The user installed the Intel graphics update and
  rebooted; the observed driver is now `32.0.101.8132`, above the required
  `32.0.101.6739` minimum.
- The first runtime attempt exposed the default Windows long-path limit and
  failed closed before a usable Torch installation. Changed both XPU scripts
  to use the isolated short path `%LOCALAPPDATA%/IRVS/xpu-a6d200/py312`, accept
  explicit absolute or repository-relative overrides, validate Python 3.12,
  and treat every native installer/cache nonzero exit as fatal. The official
  CPU environment and cache were not modified.
- Installed the exact `torch 2.7.0+xpu` runtime and pinned project dependencies.
  `pip check` passes. The readiness receipt reports `ready=true`, one device
  named `Intel(R) Arc(TM) Graphics`, driver `32.0.101.8132`, and no failure
  reasons. Actual 36-observation cache execution has not started; the battery
  probe reported 87% and discharging, so the high-load run waits for external
  power.

## 2026-07-19 23:21 KST - One-observation Intel Arc speed probe completed

- Confirmed AC power (`BatteryStatus=2`) and added a repeatable, label-free
  single-observation benchmark. It selects the fixed support item nearest a
  requested chunk count without reading targets, uses the same batch-four,
  float32, deterministic, controller/worker boundary as the planned cache, and
  writes only an ignored benchmark receipt.
- The selected item had exactly 10 chunks, hence three KoBigBird forwards. The
  measured model transfer was 0.420488 s. Cold/warm KoBigBird document times
  were 23.616611/13.818160 s; cold/warm IBM PatchTST market times were
  1.719898/0.023781 s. Model loading took 6.273447 s after the 20.019962 s fixed
  support restore.
- The cold and warm document states/masks and market states/masks were bitwise
  identical. The run accessed no target and created no XPU cache. Its ignored
  receipt ID is
  `72c42430b5a1495ec14bdcc54c7372d7a88e0988bde7238a7c3e4d19ed423226`.

## 2026-07-19 23:54 KST - Intel XPU change set final verification

- Ran the exact project verifier with both required adjacent forks. Dependency
  integrity, pinned fork revisions and license hashes, the 104-input executable
  code lock at
  `7bd64a3f971eaa028d7ed1b22f5a58233c93e7e712045f9bb79f13fbb3afb972`,
  Ruff, Git diff integrity, and the locked Windows CPython 3.12.13 CPU inventory
  all passed.
- The complete test suite passed **239 tests**. Ignored model snapshots, CPU/XPU
  caches, isolated runtimes, and benchmark receipts remain outside the commit.

## 2026-07-21 KST - Public repository presentation refresh

- Reworked the root README opening into a concise research overview and status
  table suitable for the public GitHub landing page.
- Made the bounded negative predictive-performance result and the stronger
  reproducibility/governance contribution visible before the implementation
  details, without changing any scientific claim.
- Updated `docs/PROJECT_STATE.md` only to record this presentation change.
  Data contracts, code, model artifacts, frozen TEST evidence, and the strict
  G1-G12 next actions are unchanged.
- Validation: the exact repository verifier passed dependency and adjacent-fork
  integrity, executable-code lock checks, Ruff, Git diff integrity, the locked
  CPython 3.12.13 runtime, and all **239 tests**. No credential, provider row,
  raw artifact, or model weight was added.

## 2026-07-21 KST - Corrected GitHub repository name

- Renamed the GitHub repository from `open-source-intelligene` to
  `open-source-intelligence` to correct the spelling error.
- Updated the local `origin` fetch and push URL to
  `https://github.com/Moon-Young-Choi/open-source-intelligence.git`.
- Left the local workspace directory and historical internal references
  unchanged; this change only corrects the remote repository name.
- Verification: GitHub reports the corrected repository identity, and the local
  `origin` resolves to the corrected fetch and push URL.
