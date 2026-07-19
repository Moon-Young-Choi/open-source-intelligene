# DART × FSC small-pilot data card

**Status:** mechanical source/PiT gate passed, 2026-07-19 09:17 KST<br>
**Scope:** one preselected issuer and one disclosure date; this is not evidence
of predictive performance or population coverage.

## Immutable build identity

| Contract | Exact ID or hash |
|---|---|
| Source lock | `4ec57a56ba4afb2c407bcc73f95bf9385ced0fa5f8a1822ded896cb02efbeed3` |
| Dataset spec | `0bc955febe919f8c35fc949caadddbdc64624042d9953a85d3481a4b3b7d79fd` |
| Calendar fingerprint | `286cac373024d9ad2d2ae1d9878a49c12f53f408ee26eeb953fb3916bdd65d63` |
| Build ID | `b4d4c697dbb3c34925c2cac20a0b6e36660b73c9409d089fc469e63cacb168a3` |
| Build-manifest SHA-256 | `481f0d2d045504f549b7d0338d1fc35c57fc209fb4cf2e48862d944efe36d700` |

The local source lock, provider artifacts, processed rows, and detailed JSON
quality report remain under Git-ignored `data/`. They are intentionally not
redistributed. The hashes above are safe reproduction evidence, not substitutes
for the locked local files.

## Selection and source coverage

- DART query: one issuer fixed before the build (`corp_code=00146232`), market
  class `Y`, receipt window 2024-01-02 only.
- FSC query: every weekday from 2023-09-25 through 2024-01-10, separately for
  KOSPI and KOSDAQ.
- FSC result: 78 classified weekdays, 70 complete open dates, 8 complete
  dual-market zero-row closures, and 156 exact market snapshots.
- DART result: one disclosure page, one disclosure, one original document ZIP,
  and no document-download or normalization failure.
- The selected disclosure carries a correction marker. It remains a separate
  receipt/version object; the correction status is provenance and is not a
  model input feature.

This issuer/date was selected because an earlier bounded source smoke already
identified it, not because of its future return. Even so, a one-issuer pilot has
strong selection and survivorship limitations and cannot estimate population
coverage.

## Document quality

| Measure | Result |
|---|---:|
| Archive members inventoried | 1 |
| Structural blocks | 61 |
| Paragraph blocks | 2 |
| Native table-cell blocks | 59 |
| XBRL-only documents | 0 |
| Parser status | 1 `recovered` entry |

The recovered status is retained rather than rewritten as a clean parse. The
pilot therefore proves that the fallback path preserves a usable structural
bundle, but a broader window must measure how often recovery occurs and whether
recovered documents behave differently from strict parses.

## Dataset result

| Measure | Result |
|---|---:|
| Retained examples | 1 |
| Exclusions | 0 |
| Context sessions | 60 |
| Label sessions retained | 5 |
| Horizons | 1, 3, 5 sessions |
| Ticker/name/listed-share changes across this example | 0 / 0 / 0 |

The source lock and spec were built twice through the credential-free offline
path. Both runs returned the same build ID and manifest hash; immutable-output
checks accepted every existing file byte-for-byte. `examples.jsonl` has one row
and `exclusions.jsonl` is the canonical empty file.

## Leakage and traceability gates

All of the following evaluated to true on the retained example:

- every context bar date is strictly before the DART receipt date;
- every context bar and exact-date identity is available strictly before entry;
- execution begins on the first complete session strictly after receipt;
- context and label sessions are disjoint;
- document raw/entries/blocks hashes resolve back through the exact source lock;
- one ISIN is preserved through context and label identity observations.

These checks demonstrate contract enforcement on this pilot. They do not prove
that an untested parser, new provider schema, wider date range, or future model
cannot introduce a new leakage path; those remain regression obligations.

## Known limitations and permitted claims

- Historical APIs may revise what they return today. The lock reproduces the
  bytes retrieved for this study, not necessarily the provider's first-ever
  historical response.
- FSC OHLC is `provider_reported_unadjusted_nominal_ohlc`; corporate-action
  adjustment is not inferred or silently added.
- The next-complete-session 13:00 KST availability rule is conservative until
  an independently versioned provider-business calendar exists.
- One correction filing cannot establish correction-family grouping policy for
  walk-forward evaluation. All versions for one underlying filing family must
  later remain in the same temporal fold.
- No encoder, latent-slot model, calibration result, trading replay, or alpha
  claim is supported by this pilot.

## Reproduction commands

With the ignored local source files present:

```powershell
.\.venv\Scripts\python.exe -m open_source_intelligene.dataset build `
  --source-lock .\data\pilot\2024-01-02-00146232\source-lock.json `
  --data-root .\data `
  --output-root .\data\processed\pilot-2024-01-02-00146232 `
  --lookback-sessions 60 --horizons 1 3 5

.\.venv\Scripts\python.exe -m open_source_intelligene.pilot.report_cli `
  --source-lock .\data\pilot\2024-01-02-00146232\source-lock.json `
  --data-root .\data `
  --output .\data\pilot\2024-01-02-00146232\quality-report.json `
  --lookback-sessions 60 --horizons 1 3 5
```

Repository verification at this gate: Ruff passed and `pytest` passed **112
tests** with a short workspace-local basetemp.
