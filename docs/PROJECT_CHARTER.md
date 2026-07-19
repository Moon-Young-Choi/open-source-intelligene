# Project charter — open-source-intelligene

## One-sentence goal

Build a reproducible, point-in-time research system that turns complete DART
disclosure bundles and pre-disclosure Financial Services Commission daily-price
paths into learned latent
representations, then evaluates whether their forecasts could have been traded
without time leakage.

## What “structure an event” means here

An event is **not** a human-selected label such as “earnings surprise”, “M&A”,
or “positive sentiment”. For one DART receipt number, the system creates a
versioned research object with explicit provenance:

```text
issuer identity + receipt date + immutable original ZIP
  -> ordered member inventory
  -> paragraphs, headings, lists, native table cells, and DOM locations
  -> input-conditioned, learned-gated document latent slots
  + issuer market path visible before the receipt date
  -> probabilistic post-execution market-path forecast
  -> evidence pointer, calibrated confidence, and constrained replay result
```

The encoder is allowed to discover variables that a human cannot name. What is
not allowed to be opaque is the evidence trail, data availability, identifier
resolution, or execution timing.

## Research hypothesis

The complete textual/structural disclosure representation, combined with a
causal market-context representation, may contain predictive information about
the distribution of the issuer’s next tradable return/volatility path. This is
a research hypothesis, not a claim of alpha or an invitation to trade live.

## Daily MVP definition of done

The MVP is complete only when all of these are reproducible from a clean local
environment:

1. **Source layer** — collect OpenDART corporation codes, filing index rows,
   and original document ZIPs; collect complete paginated KOSPI and KOSDAQ
   daily rows through the Financial Services Commission Stock Price Information
   API; derive same-date instrument observations from those rows; retain
   immutable raw artifacts and manifests.
2. **Point-in-time dataset** — build eligible issuer × receipt-date examples
   using only a market context ending before the receipt date, an explicitly
   resolved instrument, and future labels beginning at the next observed
   Korean-equity session open.
3. **Learned baseline** — train one document encoder with structural inputs,
   input-conditioned learned-gated latent-slot aggregation, a causal market
   encoder, and a probabilistic multi-horizon path head. Active slot count and
   semantic meaning are learned per document; a finite maximum capacity is only
   a compute bound selected through chronological validation, never from
   final-test performance. No manually engineered event category, sentiment
   feature, or financial-ratio feature may enter the model input.
4. **Evaluation** — run an expanding walk-forward experiment with purge rules,
   calibration/ranking diagnostics, and a next-session execution replay with
   documented costs and eligibility exclusions.
5. **Traceability** — for a sampled forecast, trace the evidence pointer back
   through silver blocks to its raw DART ZIP and show all cutoffs used to
   construct the example.

The first functional dataset milestone is a small, complete pilot window—not a
large unverified historical backfill. Scaling begins only after the contracts,
hashes, and leakage tests work on the pilot.

## Non-goals for the MVP

- No LLM requirement, prompt-based labels, or hand-curated event taxonomy.
- No intraday claim from daily APIs; no inferred intraday DART publication time.
- No live trading, portfolio execution, or performance marketing.
- No silent forward fill for halted, unlisted, or unresolved instruments.
- No redistribution of data that is restricted by a source’s license or terms.

## Fixed point-in-time rule

For a disclosure receipt date `D`:

| Element | MVP rule |
|---|---|
| Document input | immutable DART source version indexed on `D` |
| Market context | latest observed session before `D` whose declared FSC availability is before the execution cutoff |
| First eligible execution | first observed Korean-equity session strictly after `D`, at open |
| Labels | raw bars from execution through each horizon; gross return is horizon close / execution open − 1 |
| Corrections | separate receipt/version objects; never overwrite history |

This deliberately conservative convention prevents a daily-data experiment from
claiming that it knew an unobserved intraday timestamp.

For horizon `h`, the target exit is the close of the `h`-th observed session
starting with the execution session. Costs and slippage belong to the later
execution replay, not to the source label.

## Intended architecture

```text
DART ZIP -> structure-preserving document encoder -> input-conditioned
           dynamically gated latent slots ------------------------------+
                                                                  +-----+-> probabilistic path decoder
pre-D causal FSC price path -> causal market encoder ------------+
                                                                  +-> evidence pointers / calibration / replay
```

KoBigBird is an adjacent source candidate for a Korean long-document encoder;
PatchTST is an adjacent source candidate for the causal market-path encoder.
They retain independent histories. This project owns the adapters, data
contract, learned-gated slot aggregation, fusion layer, decoder, evaluation,
and provenance tests.

## Measures of success

- Every retained training observation passes availability and identifier checks.
- Dataset construction is deterministic from recorded raw hashes and versions.
- Leakage tests reject same-day or future market context.
- Each model experiment records its validation-selected capacity and each
  forecast's gate profile / active-slot summary; neither has a human-assigned
  economic meaning.
- The learned baseline beats declared naive comparators only if the walk-forward
  result survives calibration, turnover/cost, and ablation checks. A negative
  result is still a valid completed research result when documented honestly.

For source details and parser invariants, see
[data-sources.md](data-sources.md) and
[document-contract.md](document-contract.md).
