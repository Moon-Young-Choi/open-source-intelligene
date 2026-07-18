# open-source-intelligene

Point-in-time latent disclosure-to-market representation learning system for DART disclosures.

사람이 정의한 공시 유형·감성·재무비율을 입력으로 사용하지 않고, 시점 제한된 DART 원문과 공시 이전 시장 경로에서 잠재 공시 표현을 학습하는 것이 목표입니다. 모델은 다음 거래 가능 시점 이후의 수익·변동성 경로 분포와 원문 근거 위치를 출력합니다.

## Research contract

- Observation unit: issuer × DART receipt-date document bundle
- Document cutoff: immutable source version available at the fold cutoff
- Market context: sessions ending no later than D-1
- First eligible execution: next XKRX session open
- Primary horizons: 1, 3, and 5 sessions
- Semantic event types and hand-engineered financial ratios are not model inputs
- Exchange calendar, availability, trading halts, costs, and capacity are execution constraints

## Package layout

```text
src/open_source_intelligene/
├─ ingestion/     # DART source adapters and immutable document storage
├─ document/      # HTML/DOM/table canonical representation
├─ models/        # document encoder, latent slots, market encoder, decoder
├─ pit/           # cutoff-aware snapshots and leakage tests
├─ execution/     # next-session replay and cost constraints
└─ evaluation/    # calibration, ranking, ablations, stress tests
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

From the workspace root:

```powershell
.\bootstrap-main.cmd
```

To install the development package after dependency review:

```powershell
.\bootstrap-main.cmd -Install
```

## Official DART × KRX data boundary

The first vertical slice is now implemented without a scraped market-data dependency.

- **OpenDART** supplies corporation codes, filing indexes, and immutable original-document ZIPs.
- **KRX Data Marketplace Open API** supplies whole-market, daily KOSPI/KOSDAQ OHLCV and instrument-master snapshots.
- Every response is saved under the Git-ignored `data/raw/` directory with a SHA-256 manifest; a companion canonical JSONL file is written to `data/bronze/`.
- DART corrections remain separate filing versions. They are provenance, not hand-engineered event features.
- The daily MVP treats every DART receipt as executable only at the **first XKRX session after its receipt date**. Market context must end at the preceding observed session.

See [the source and point-in-time contract](docs/data-sources.md) before requesting credentials or running a backfill.

## Run a small, credentialed smoke collection

1. Copy `.env.example` to `.env` and enter local credentials. Do not commit `.env`.
2. Obtain a DART OpenAPI key and KRX approval for the services listed in `docs/data-sources.md`.
3. Run one small operation before any historical backfill:

```powershell
# from this repository
.\.venv\Scripts\python.exe -m open_source_intelligene.ingestion dart-corp-codes
.\.venv\Scripts\python.exe -m open_source_intelligene.ingestion dart-index --start 2024-01-02 --end 2024-01-02 --market Y
.\.venv\Scripts\python.exe -m open_source_intelligene.ingestion dart-document 20240102000001 --normalize
.\.venv\Scripts\python.exe -m open_source_intelligene.ingestion krx-daily --date 2024-01-02 --market KOSPI
.\.venv\Scripts\python.exe -m open_source_intelligene.ingestion krx-instruments --date 2024-01-02 --market KOSPI
```

The same commands are available as `osi-ingest` after reinstalling the editable package. The clients do not call external services during the default test suite.
