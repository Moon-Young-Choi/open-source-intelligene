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
