# Open-Source Intelligene

**Point-in-time representation learning for Korean corporate disclosures and post-disclosure market paths.**

Open-Source Intelligene is a research system for testing whether complete DART disclosures and market information available before execution contain reproducible predictive structure. It avoids hand-labelled event types, sentiment buckets, and engineered financial ratios; instead, it learns latent document representations and evaluates probabilistic return-path forecasts under explicit point-in-time constraints.

## Research status

| Area | Current evidence |
| --- | --- |
| Data lineage | Immutable OpenDART documents and FSC market snapshots with hash-locked provenance |
| Point-in-time controls | Availability-aware market context, next-session execution, correction-family isolation, and leakage tests |
| Model path | Frozen long-document and market encoders with learned latent-slot fusion and a probabilistic multi-horizon decoder |
| Evaluation | One bounded interview vertical slice completed on fixed chronological support |
| Result | Negative predictive-performance result against simple baselines; positive end-to-end reproducibility and governance result |

The completed bounded experiment is not evidence of market-wide predictive superiority or profitability. Its value is the auditable source-to-result pipeline, explicit failure boundaries, and reproducible negative-result interpretation.

## Research contract

- Observation unit: issuer × DART receipt-date document bundle
- Document cutoff: immutable source version available at the fold cutoff
- Market context: completed prior sessions admitted only when their FSC-declared availability precedes the entry cutoff
- First eligible execution: next observed Korean-equity session open
- Primary horizons: 1, 3, and 5 sessions
- Semantic event types and hand-engineered financial ratios are not model inputs
- Active latent-slot allocation is learned per observation; any maximum capacity is selected by temporal validation and compute budget, not assigned economic meaning
- Exchange calendar, availability, trading halts, costs, and capacity are execution constraints

## Package layout

```text
src/open_source_intelligene/
├─ ingestion/     # DART source adapters and immutable document storage
├─ document/      # HTML/DOM/table canonical representation
├─ artifacts/     # exact source locks and strict persisted-artifact readers
├─ corpus/        # immutable scope plans and resumable budgeted collection
├─ dataset/       # credential-free deterministic processed builds
├─ models/        # document encoder, input-conditioned gated slots, market encoder, decoder
├─ pit/           # cutoff-aware snapshots and leakage tests
├─ evaluation/    # lineage, splits, selection, metrics, ablations, constrained replay
└─ reporting/     # immutable evidence cards and research reports
```

Adjacent editable forks live one level above this repository under `../forks/`. They keep independent Git histories and are not vendored into this project.

## Continuity across accounts and AI agents

The project keeps its durable handoff in the repository rather than in chat
history. Start with [AGENTS.md](AGENTS.md), then read the
[complete project overview](docs/PROJECT_OVERVIEW.md),
[project charter](docs/PROJECT_CHARTER.md),
[current state](docs/PROJECT_STATE.md),
[decision record](docs/DECISIONS.md), and
[append-only work log](docs/WORKLOG.md). Credentials and raw data remain local
and are never written into these documents.

## Local setup

From this repository, create the fully pinned development/model environment:

```powershell
.\bootstrap.cmd
```

The reproducible G0 path requires 64-bit CPython 3.12.13 on Windows. The broader
package metadata range is not evidence that another interpreter reproduces this
baseline.

Then run the credential-free verification suite:

```powershell
.\verify.cmd
```

`requirements.lock` contains hashes for the tested Windows CPython dependency
set. See [the reproducibility runbook](docs/REPRODUCIBILITY.md) for exact runtime,
fork, weight, and Windows long-path details. The parent workspace bootstrap is a
legacy convenience entry point and is not the reproducibility authority.

## Interview result quick start

The bounded DART × FSC interview vertical slice has completed its single fixed
TEST evaluation. From the repository root, inspect the frozen local result
without rerunning training or TEST:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\show_interview_result.ps1
```

Read the [Korean interview package](docs/INTERVIEW_PACKAGE_KO.md) for the
architecture, matrix shapes, parameter derivation, result interpretation, and
expected questions. Read the [Korean operator runbook](docs/INTERVIEW_RUNBOOK_KO.md)
for exact verification commands, plots, artifact paths, safety rules, backup,
and isolated-new-experiment procedure. The separate
[Intel Arc XPU encoding note](docs/INTEL_XPU_ENCODING_KO.md) documents the
batch-four cache boundary, controller/worker task policy, readiness result, and
driver-gated execution commands. The fixed model does not beat its two
simple TEST baselines; the valid deliverable is the audited end-to-end research
cycle and its explicit negative-result interpretation.

## Official DART × Financial Services Commission price-data boundary

The source/PiT mechanical vertical slice is implemented without a scraped
market-data dependency. The empirical research MVP is not complete.

- **OpenDART** supplies corporation codes, filing indexes, and immutable original-document ZIPs.
- **Financial Services Commission Stock Price Information Open API** (`getStockPriceInfo`) is the project's only market-price provider. Its paginated daily rows combine OHLCV with ticker, ISIN, name, market classification, and listed-share metadata.
- The verified FSC source contract is schema `1.0`; its OHLC basis is recorded as `provider_reported_unadjusted_nominal_ohlc`.
- Every response is saved under the Git-ignored `data/raw/` directory with a SHA-256 manifest; a companion canonical JSONL file is written to `data/bronze/`.
- DART corrections remain separate filing versions. They are provenance, not hand-engineered event features.
- Correction-family isolation uses exact receipt links from the official DART
  filing viewer's `select#family`, stored as a separate source lock. Visible
  report names and date proximity never define a family.
- The daily MVP treats every DART receipt as executable only at the **first observed Korean-equity session after its receipt date**. A prior bar is admitted to market context only when its declared Financial Services Commission publication time precedes that execution cutoff.
- The evidence-backed calendar distinguishes verified closures from unknown or incomplete dates. Both KOSPI and KOSDAQ must be complete, and every context bar plus its exact-date identity must satisfy strict `available_at < entry_at`.

See [the source and point-in-time contract](docs/data-sources.md) before requesting credentials or running a backfill.

## Run a small, credentialed smoke collection

1. Copy `.env.example` to `.env` and enter local credentials. Do not commit `.env`.
2. Enter a DART OpenAPI key and `FSC_STOCK_PRICE_SERVICE_KEY` in the local `.env`.
3. Run one small operation before any historical backfill:

```powershell
# from this repository
.\.venv\Scripts\python.exe -m open_source_intelligene.ingestion dart-corp-codes
.\.venv\Scripts\python.exe -m open_source_intelligene.ingestion dart-index --start 2024-01-02 --end 2024-01-02 --market Y
.\.venv\Scripts\python.exe -m open_source_intelligene.ingestion dart-document 20240102000001 --normalize
.\.venv\Scripts\python.exe -m open_source_intelligene.ingestion fsc-stock-prices --date 2024-01-02 --market KOSPI
.\.venv\Scripts\python.exe -m open_source_intelligene.ingestion fsc-stock-prices --date 2024-01-02 --market KOSDAQ
```

The paginated Financial Services Commission command has completed its first
credentialed, one-day KOSPI/KOSDAQ contract smoke. It stores every raw page
separately and emits market-bar and same-row instrument-observation artifacts
only after the advertised page set is complete. Provider rows and credentials
remain local and ignored; committed tests use a minimal synthetic/anonymised
fixture and never call external services.

## Preregister and collect a chronological corpus

`osi-corpus` requires explicit chronological split dates, extended market
coverage, minimum support, and hard collection budgets. It writes an immutable
plan bundle before any provider response is observed. `osi-corpus-collect` then
executes only that plan, updating a content-hashed resume ledger and emitting one
exact corpus source lock. Run `--help` for the required budget arguments:

```powershell
.\.venv\Scripts\osi-corpus.exe --help
.\.venv\Scripts\osi-corpus-collect.exe --help
.\.venv\Scripts\osi-lineage.exe --help
```

The collector verifies completed artifacts before skipping them on resume,
counts each request before dispatch, and never writes credentials into the plan,
ledger, source lock, or summary. A concrete historical backfill must not start
until canonical `ExecutionPlanV1`, strict persisted-dataset gates, and sealed-
label isolation are implemented, reviewed, and frozen with its dates and API/
compute budget.

## Rebuild one exact dataset without credentials

Dataset construction never scans for a newest artifact. Supply one explicit
pilot `SourceLockV1` or multi-query `CorpusSourceLockV1` file containing every
manifest and content hash:

```powershell
.\.venv\Scripts\python.exe -m open_source_intelligene.dataset build `
  --source-lock .\data\pilot\source-lock.json `
  --data-root .\data `
  --output-root .\data\processed
```

The command does not read `.env` or create ingestion clients. It verifies the
locked DART/FSC artifacts and writes an immutable build directory containing
the canonical source lock, build spec, model-ready examples, exclusions,
quality summary, and final hash manifest. Repeating the same lock and spec must
produce the same `build_id` and byte-identical files.

This processed writer is a prototype artifact boundary. Until the strict
persisted-dataset reader, split/support/leakage gates, and sealed-label capability
are implemented, its output is not an approved production training or sealed-
evaluation input.

The first bounded real-source result and its permitted claims are documented in
[the pilot data card](docs/PILOT_DATA_CARD.md).

The current implementation status and remaining execution work are tracked in
[the implementation Goal](docs/IMPLEMENTATION_GOAL.md). Model inputs, revisions,
limitations, and evidence outputs are in [the model card](docs/MODEL_CARD.md);
chronological selection, calibration, ablation, and replay rules are in
[the evaluation protocol](docs/EVALUATION_PROTOCOL.md).
