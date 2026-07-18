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
