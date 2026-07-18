# Current project state

**Last updated:** 2026-07-18 17:04 KST<br>
**Authority:** This is the mutable handoff snapshot. Read `WORKLOG.md` for the
append-only history and `DECISIONS.md` for durable choices.

For the full current implementation map, planned components, and phase-by-phase
roadmap, read [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md).

## Current phase

**Phase 1 — source contract verification and deterministic example building.**
OpenDART is verified end-to-end through source collection and document
normalization. The document-bound daily labelled-example boundary is implemented
with synthetic data. KRX client code is in place but awaiting the user’s
approved KRX credential and first real response.

## Implemented and verified

- OpenDART adapters retrieve corporation codes, disclosure-index pages, and
  original document ZIPs with immutable SHA-256 manifests and Git-ignored raw
  / bronze storage.
- DART document ZIPs are normalized into parser-versioned member inventory and
  structural blocks in `data/silver/`, preserving native table-cell structure,
  DOM paths, archive/member hashes, and XBRL inventory status.
- The daily point-in-time contract, KRX client shapes, market calendar, and
  observation eligibility primitives are implemented and tested.
- `DailyDatasetExampleBuilder` now binds the exact DART `DocumentBundleRef` to
  pre-receipt market context and retains raw post-execution bars as 1/3/5-day
  labels. It rejects a mismatched receipt, future/missing bars, missing entry
  opens, and ambiguous same-day KRX instrument-master records.
- The DART stock-code validator accepts the real six-character KRX code format
  (including alphanumeric codes such as `0068Y0`), rather than assuming digits
  only.
- Latest code verification: Ruff passed and `pytest` passed **25 tests**.

## Real-source smoke evidence (non-secret)

The current execution environment successfully completed these small OpenDART
operations on 2026-07-18:

| Operation | Result |
|---|---|
| corporation-code archive | stored raw SHA prefix `d83d78e985b9de69e1a7` |
| index: 2024-01-02, market `Y` | 132 disclosure rows across 2 pages |
| normalized receipt `20240102800001` | 1 archive entry and 61 structural blocks; raw SHA prefix `2125a026ba15c97e0dbf` |

Exact artifact paths and full hashes are in `WORKLOG.md`. These data files are
local and ignored by Git; do not expect them to transfer with a clone.

## Credentials

- **DART:** was available to the last verified local execution. Never inspect
  or write its value into a log. The intended per-machine location is the
  ignored `.env` file (`DART_API_KEY=...`). If a new account/environment cannot
  access a local credential, ask the user to enter it again.
- **KRX:** pending. The user will supply the approved `KRX_AUTH_KEY` later.
  Do not run a large KRX backfill before a one-day KOSPI/KOSDAQ smoke test
  succeeds and the response schema is checked.

## Exact next implementation action

1. After the user enters `KRX_AUTH_KEY` locally, run one KOSPI and one KOSDAQ
   `krx-daily` request plus matching `krx-instruments` requests for a single
   date. Inspect only metadata/schema and persist their hashes.
2. Add a source-schema fixture from the verified response (redacted/minimal) and
   strengthen client validation before any multi-date collection.
3. Add a provenance-preserving bronze/silver artifact reader and a separate
   dataset-build command that feeds the already-tested `DailyDatasetExampleBuilder`.
4. Run a small complete pilot window and add point-in-time rejection tests for
   real schema edge cases, corrections, halts, and unresolved instruments.

## Not implemented yet

- A real KRX data collection and schema validation.
- A persisted-artifact reader and dataset command that joins filing, document,
  instrument, calendar, OHLCV, and labels.
- KoBigBird/PatchTST adapters, latent-slot fusion, decoder training, and model
  checkpoints.
- Walk-forward evaluation, constrained replay, reports, and a portfolio demo.

## Repository and local-environment status

- The implementation baseline is committed as `e1b6577` on `main` and pushed to
  the public `origin` remote `Moon-Young-Choi/open-source-intelligene`.
  `main` tracks `origin/main`. Source code and documentation can now be cloned
  on another machine; ignored local credentials and provider data do not travel
  with the repository.
- Adjacent editable forks are `../forks/KoBigBird` and `../forks/PatchTST`;
  their remote details are in the workspace parent’s `repositories.json`.
- The requested parent-folder rename is **not complete**. The desired target
  folder already exists but is empty and Windows reports it and the current
  folder as in use; a second verified attempt after active helper work finished
  had the same result. No project content was moved or deleted. Do not force a
  copy/delete migration while Codex, an editor, or a terminal holds either path.
  Once the move succeeds, recreate path-bound Windows virtual environments and
  add new Git safe-directory entries before running commands.
- `data/raw/`, `data/bronze/`, and `data/silver/` are intentionally ignored so
  real source rows and provenance manifests cannot be accidentally committed.
- Never delete raw source data or a virtual environment without checking the
  precise target and receiving appropriate authorization.

## Handoff checklist

Read [../AGENTS.md](../AGENTS.md) (from the repository root), check git status,
then follow the numbered next action above. Update this state file and append
to the work log before handing off again.
