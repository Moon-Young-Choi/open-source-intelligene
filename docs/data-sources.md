# Official data sources and point-in-time contract

`open-source-intelligene` owns the source contract. Convenience libraries may be
used during investigation, but their tables are never the canonical dataset.

## 1. Credentials and rights

Create a local `.env` from `.env.example`; it is ignored by Git.

```text
DART_API_KEY=<OpenDART 40-character key>
KRX_AUTH_KEY=<approved KRX Open API header key>
```

No key is written to an artifact manifest. OpenDART requires `crtfc_key` in its
query string, so the local client removes it from every URL it persists. KRX
requires `AUTH_KEY` in an HTTP header, never in a query string.

Before collecting KRX data, request approval for these four services in the KRX
Data Marketplace account:

1. KOSPI daily trading information
2. KOSDAQ daily trading information
3. KOSPI instrument base information
4. KOSDAQ instrument base information

The source URL and endpoint mapping are configurable because KRX's approved
development specification is the authority for an account. The defaults match
the published Open API service family:

```text
https://data-dbg.krx.co.kr/svc/apis/sto/stk_bydd_trd
https://data-dbg.krx.co.kr/svc/apis/sto/ksq_bydd_trd
https://data-dbg.krx.co.kr/svc/apis/sto/stk_isu_base_info
https://data-dbg.krx.co.kr/svc/apis/sto/ksq_isu_base_info
```

## 2. What is collected

| Source | Operation | Immutable key | Canonical rows |
|---|---|---|---|
| OpenDART | `corpCode.xml` | content hash + collection day | `corp_code`, company, latest stock code |
| OpenDART | `list.json` | request window + page + content hash | receipt number, receipt date, issuer, report name, correction lineage |
| OpenDART | `document.xml` | `rcept_no` + content hash | complete original ZIP; no representative page selected yet |
| KRX | daily market API | market + `basDd` + content hash | raw OHLCV, volume, turnover, market cap, shares |
| KRX | instrument master API | market + `basDd` + content hash | ISIN, short ticker, listing metadata |

All original API bodies live in `data/raw/`; derived JSONL rows live in
`data/bronze/`. DART document-member inventories and structure-preserving
blocks live in `data/silver/`; every row includes the originating archive hash
and normalizer version. Neither directory should be committed or redistributed.
The KRX contract must be reviewed before displaying or redistributing its data.

## 3. Identifier rule

The DART corporate code is an issuer identity, not a permanent tradable
instrument identity. The project stores all of the following instead of making
a permanent one-to-one assumption:

```text
DART disclosure: corp_code + stock_code + rcept_no
KRX daily snapshot: trade_date + raw short instrument code
KRX instrument snapshot: as_of_date + ISIN + short ticker
```

In the KRX daily-trading response, `ISU_CD` is normalized as the six-digit
short ticker. In the KRX instrument-master response, `ISU_CD` is the ISIN and
`ISU_SRT_CD` is the short ticker. The join is therefore explicit:

```text
daily.raw_short_ticker = instrument.ISU_SRT_CD
```

Historical first/last observed dates are reconstructed from daily snapshots.
Formal delisting dates remain a separately sourced lifecycle field; they are
not invented from a missing daily row.

## 4. No-leakage daily MVP policy

OpenDART's index returns a receipt **date**, not an intraday availability time.
The project deliberately does not infer one from the receipt number.

For a receipt date `D`:

```text
document input cutoff       = immutable original filing indexed on D
market-context cutoff       = latest observed XKRX session strictly before D
first execution session     = first observed XKRX session strictly after D
labels                       = only sessions after first execution
```

This delays even a pre-open weekday disclosure until the next session. It is
conservative, but it makes the daily OpenAPI-only MVP auditable. A future
intraday extension must add a separately versioned DART visible timestamp and
licensed intraday market bars; it may not silently change this contract.

The daily label stores the raw issuer bars from the first execution session
through the largest requested horizon. For a horizon of `h` observed sessions,
the transparent gross target is:

```text
close(first_execution_session + h - 1 sessions) / open(first_execution_session) - 1
```

Missing entry opens, missing intermediate bars, and non-positive closing prices
make an observation ineligible; the pipeline must not pad or forward-fill them.
Corporate-action adjustment semantics are whatever the approved KRX response
documents for its raw daily fields and must be verified before interpretation.
Transaction costs and slippage are applied only in the later execution replay.

The daily observation builder derives its session calendar from **whole-market
KRX daily snapshots**, then selects the issuer's raw OHLCV bars for the last 60
of those sessions. A halted, newly listed, or otherwise incomplete series is
rejected rather than padded or forward-filled. The DART stock code is resolved
only against an instrument-master snapshot on or before the context cutoff.

## 5. Commands

```powershell
.\.venv\Scripts\python.exe -m open_source_intelligene.ingestion dart-corp-codes
.\.venv\Scripts\python.exe -m open_source_intelligene.ingestion dart-index --start 2024-01-02 --end 2024-01-02 --market Y
.\.venv\Scripts\python.exe -m open_source_intelligene.ingestion dart-document 20240102000001 --normalize
.\.venv\Scripts\python.exe -m open_source_intelligene.ingestion krx-daily --date 2024-01-02 --market KOSPI
.\.venv\Scripts\python.exe -m open_source_intelligene.ingestion krx-instruments --date 2024-01-02 --market KOSPI
```

The DART whole-market index command enforces the documented maximum three-month
window. Backfills should issue one KOSPI and one KOSDAQ KRX request per trading
date, cache each result, and stop rather than spin when a service reports a
quota failure.

## 6. Authoritative references

- [OpenDART corporation-code API](https://opendart.fss.or.kr/guide/detail.do?apiGrpCd=DS001&apiId=2019018)
- [OpenDART disclosure-search API](https://opendart.fss.or.kr/guide/detail.do?apiGrpCd=DS001&apiId=2019001)
- [OpenDART original-document API](https://opendart.fss.or.kr/guide/detail.do?apiGrpCd=DS001&apiId=2019003)
- [KRX Open API service list](https://openapi.krx.co.kr/contents/OPP/INFO/service/OPPINFO004.cmd)
- [KRX Open API usage procedure](https://openapi.krx.co.kr/contents/OPP/INFO/OPPINFO003.jsp)
- [KRX Open API terms](https://openapi.krx.co.kr/contents/OPP/INFO/OPPINFO002.jsp)
