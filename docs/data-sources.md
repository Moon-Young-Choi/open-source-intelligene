# Official data sources and point-in-time contract

`open-source-intelligene` owns the source contract. Convenience libraries and
scrapers are not part of the research dataset. The project has exactly two
external source families: OpenDART for disclosure evidence and the Financial
Services Commission (FSC) Stock Price Information Open API for daily market
prices. There is no other direct market-data API dependency.

## 1. Credentials, endpoint, and local configuration

Create a local `.env` from `.env.example`; it is ignored by Git.

```text
DART_API_KEY=<OpenDART key>
FSC_STOCK_PRICE_SERVICE_KEY=<data.go.kr serviceKey>
```

The only price endpoint is:

```text
https://apis.data.go.kr/1160100/service/GetStockSecuritiesInfoService/getStockPriceInfo
```

`serviceKey` is an essential query parameter. It must be redacted before a URL,
exception, artifact manifest, or log is persisted. No credential value, token,
or partial key may enter Git. The declared service URL is configurable through
`OPEN_SOURCE_INTELLIGENE_FSC_STOCK_PRICE_API_BASE_URL` only for an explicitly
verified gateway change.

The public portal documents REST JSON/XML, page-number pagination, the
`basDt`/`beginBasDt`/`endBasDt` date filters, `mrktCls` and identifier filters,
and a free, unrestricted-use listing. The project still keeps raw responses
local and Git-ignored: source licensing does not make accidental publication of
large raw data extracts appropriate for this repository.

## 2. What is collected

| Source | Operation | Immutable key | Canonical use |
|---|---|---|---|
| OpenDART | `corpCode.xml` | content hash + collection day | `corp_code`, company, latest disclosed stock code |
| OpenDART | `list.json` | request window + page + content hash | receipt number, receipt date, issuer, report name, correction marker |
| OpenDART | `document.xml` | `rcept_no` + content hash | complete original ZIP; no representative page selected |
| DART filing viewer | `dsaf001/main.do?rcpNo=...` | requested receipt + content hash | explicit `select#family` receipt links for correction-family isolation |
| FSC Stock Price Information | `getStockPriceInfo` pages | trade date + requested market filter + page number + content hash | daily raw OHLCV and same-date instrument identity fields |

The credentialed two-market smoke fixed the FSC response contract as source
schema `1.0`. The observed JSON envelope is
`response -> {header, body}`; `body` contains `numOfRows`, `pageNo`,
`totalCount`, and `items`. An item contains these provider string fields:

```text
basDt, srtnCd, isinCd, itmsNm, mrktCtg,
clpr, vs, fltRt, mkp, hipr, lopr, trqu, trPrc,
lstgStCnt, mrktTotAmt
```

The adapter parses numeric fields into exact integers/decimals only after the
raw page has been preserved. The normalised contract is:

| FSC field | Project field / use |
|---|---|
| `basDt` | `trade_date` and identity observation date |
| `srtnCd` | DART join ticker |
| `isinCd` | point-in-time ISIN |
| `itmsNm` | instrument name |
| `mrktCtg` | observed market classification |
| `mkp`, `hipr`, `lopr`, `clpr` | raw OHLC |
| `trqu`, `trPrc` | volume and turnover |
| `lstgStCnt`, `mrktTotAmt` | listed shares and market capitalization |

`vs` and `fltRt` are retained in the immutable raw page but deliberately not
copied into the canonical market-bar record: they can be deterministically
derived from prices and are not independent model inputs. All identifier,
date, market, OHLC, volume, turnover, listed-share, and market-capitalisation
fields listed in the table are required for an accepted row. Unknown additive
provider fields remain raw-only until a new source-schema version explicitly
adopts them; missing or incompatible required fields fail closed.

The API does not create a separate instrument-master dependency. The source
adapter derives an `InstrumentSnapshot` from the identity fields on the same
daily row. Fields not supplied by this API, such as a formal listing date, stay
`None`; they must not be inferred from a missing bar or an unrelated source.

The fixed price-basis value for schema `1.0` is:

```text
provider_reported_unadjusted_nominal_ohlc
```

It was established without recording provider rows by comparing a known 5:1
stock-split boundary: both the reported close and listed-share count changed by
approximately the split factor. No adjusted-price claim is made. Any later
adjustment layer must be a separate, versioned transformation and must never be
mixed with these nominal source bars.

Every raw page is stored independently in `data/raw/` with a content hash and a
redacted source URL. The normalised page-derived rows are stored in
`data/bronze/`; DART document inventory and structure-preserving blocks remain
in `data/silver/`. All three zones are Git-ignored. A date/market snapshot is
incomplete unless every advertised page has been collected, validated, and
deduplicated. Incomplete snapshots cannot create a market session or a training
observation. Source schema and price semantics are included in every new
manifest identity and metadata so that a first-write immutable manifest from an
older contract cannot silently masquerade as the current one.

The disclosure index does not expose an original-receipt linkage field. For
fold isolation only, `DartCorrectionFamilyClient` snapshots the public official
DART detail page for every correction-marked corpus receipt and parses only the
`rcpNo=<14 digits>` values under `select#family`. Visible labels, issuer names,
report names, and date proximity never determine a family. The exact HTML and
receipt-only normalized rows remain local/ignored; `CorrectionLineageLockV1`
names their hashes and fails on missing selectors, conflicting family snapshots,
or an unassigned corpus receipt.

## 3. Identifier and session rules

The DART corporate code identifies an issuer, not a permanent tradable
instrument. The project records a point-in-time join rather than assuming a
permanent mapping:

```text
DART disclosure       = corp_code + stock_code + rcept_no
FSC daily price record = basDt + srtnCd + isinCd + mrktCtg
```

At a disclosure's availability-gated market-context cutoff, the instrument must
come from the exact same-date FSC identity row whose `srtnCd` equals the DART
`stock_code`. An older identity is never forward-filled. Conflicting same-date
identities, missing ISINs, incomplete pages, stale mappings, and future-only
observations are fail-closed exclusions.

Observed Korean-equity sessions are derived from complete daily price snapshots,
not a hard-coded holiday table. A complete open market day requires exactly one
non-empty, page-complete KOSPI snapshot and one non-empty, page-complete KOSDAQ
snapshot for the same date. A one-sided, mixed empty/non-empty, partial, or
conflicting pair cannot establish an observed session.

The evidence-backed calendar classifies every civil date in its declared range
as `OPEN_COMPLETE` or `CLOSED_VERIFIED`. A weekend rule or a complete two-market
zero-row pair can verify a closure. Any missing weekday, one-sided response, or
unclassified gap remains unknown and prevents the resolver from crossing it.

## 4. Provider-availability point-in-time policy

The FSC portal states that data for trading date `T` is published after 13:00
KST on the next business day. Therefore `trade_date` and `available_at` are
different facts and must be persisted separately.

For a disclosure receipt date `D`:

```text
E = first observed Korean-equity session strictly after D
entry = open(E)
candidate market bar T = a completed source row with T < D
eligible market context = candidate T only if available_at(T) < entry
```

`available_at(T)` is resolved by policy
`next-complete-business-session-1300-kst/v1`. Until an independently verified
provider-business calendar is added, the next fully evidenced Korean-equity
session is used as a conservative proxy for the provider's next business day.
The resolver derives it from contiguous evidence rather than hard-coding
`T + 1`. If its availability cannot be resolved, the bar is excluded. This is
especially important when `D` falls before a weekend or holiday: the immediately
preceding trading bar can become public after the first otherwise eligible open.

The DART index supplies only the receipt date, so the daily MVP never claims an
intraday document time. Future bars beginning at `entry` are labels only and
must never reach a document or market encoder. For horizon `h`, the transparent
gross target remains:

```text
close(h-th observed session beginning at E) / open(E) - 1
```

The resolver is mandatory in both observation and dataset builders;
`fetched_at` never substitutes for `available_at`. Every selected context bar
and its exact-cutoff instrument identity retain an `AvailabilityStamp` with the
policy ID and calendar fingerprint. `available_at == entry` fails because the
contract is strictly `<`. Missing entry opens, missing
intermediate bars, duplicate bars, non-positive
closing prices, unresolved identity, and unavailable context make an observation
ineligible.

## 5. Required source-migration implementation sequence

The legacy market-price client and commands have been removed. The migration
sequence and its current status are:

1. **Completed:** the paginated FSC client sends `serviceKey`, requests JSON,
   follows `pageNo`/`numOfRows`/`totalCount`, and converts API-level errors
   into typed failures even when HTTP returns 200.
2. **Completed:** each raw page is persisted separately; complete snapshots
   emit market bars plus same-date identity observations whose manifests retain
   the complete raw-page hash list.
3. **Completed:** tests cover query-key redaction,
   page completion, duplicate/mismatched rows, missing OHLC values, derived
   ticker/ISIN identity rows, persistence provenance, the single FSC CLI, empty
   results, single/multiple items, and pagination variation.
4. **Completed:** a 2024-01-02 credentialed smoke collected 953 KOSPI rows in
   one page and 1,704 KOSDAQ rows in two pages. Only counts, hashes, field names,
   and contract booleans were logged. A minimal synthetic/anonymised fixture now
   reproduces the real envelope without provider rows.
5. **Completed:** source schema `1.0`, two-market completeness, versioned
   manifest identities, and `provider_reported_unadjusted_nominal_ohlc` are
   fixed in code, tests, configuration, and this contract.
6. **Completed:** the evidence-backed calendar, conservative 13:00 KST resolver,
   exact-cutoff identity gate, and weekday/weekend/continuous-closure/equality
   regressions enforce `available_at < entry` for every model input.
7. **Completed:** exact pilot/corpus source locks, strict persisted-artifact
   readers, deterministic offline builds, immutable corpus plans, resumable
   collection, and official-viewer correction lineage are implemented.
8. **Next:** freeze and execute one concrete real chronological corpus, then
   create its complete correction registry and data card before model fitting.

## 6. Authoritative references

- [OpenDART corporation-code API](https://opendart.fss.or.kr/guide/detail.do?apiGrpCd=DS001&apiId=2019018)
- [OpenDART disclosure-search API](https://opendart.fss.or.kr/guide/detail.do?apiGrpCd=DS001&apiId=2019001)
- [OpenDART original-document API](https://opendart.fss.or.kr/guide/detail.do?apiGrpCd=DS001&apiId=2019003)
- [DART filing detail viewer family selector](https://dart.fss.or.kr/dsaf001/main.do?rcpNo=20240102800001)
- [Financial Services Commission Stock Price Information API](https://www.data.go.kr/data/15094808/openapi.do)
