# AI / account continuity protocol

This file is the entry point for every AI agent, model, and human contributor
working on `open-source-intelligene`. Its purpose is to make a handoff between
accounts safe without relying on chat history.

## Read before changing anything

1. Read [docs/PROJECT_OVERVIEW.md](docs/PROJECT_OVERVIEW.md),
   [docs/PROJECT_CHARTER.md](docs/PROJECT_CHARTER.md),
   [docs/PROJECT_STATE.md](docs/PROJECT_STATE.md), and the latest entries in
   [docs/WORKLOG.md](docs/WORKLOG.md).
2. Read [docs/DECISIONS.md](docs/DECISIONS.md) before changing the data,
   point-in-time, or modelling contract.
3. Check `git status --short` in this repository and in a fork before editing
   that fork. Treat existing uncommitted work as user-owned.
4. Make the smallest change that advances the stated next step, then verify it
   in proportion to the risk.

If `PROJECT_STATE.md` and an older work-log entry conflict, preserve the log
and update the state document after resolving the discrepancy from code/tests.

## Security and data rules

- Never print, copy, commit, or log `.env` values, API keys, cookies, tokens,
  or full raw market/disclosure data.
- It is safe to record only credential **status** such as “configured” or
  “pending”, never a value or a partial value.
- Keep API responses in the Git-ignored data zones. Do not publish or
  redistribute Financial Services Commission price data without checking the
  applicable source terms and the project's data-governance decision.
- Preserve immutable source artifacts and their hashes. Do not overwrite raw
  artifacts to make a test pass.

## Research rules that must not drift silently

- The model may learn opaque latent variables; manual disclosure-event labels,
  sentiment buckets, and hand-engineered financial ratios are not model inputs.
- The daily MVP uses the full original DART document bundle and Financial
  Services Commission price data that pass the provider-availability cutoff.
  The first tradable point is the next observed Korean-equity session open.
- Provenance, issuer/instrument identity, availability time, and execution
  constraints are explicit contracts even when representations are black-box.
- Do not add an LLM merely as a shortcut. The initial model family is a
  trainable document encoder/decoder with input-conditioned, learned-gated
  latent slots plus a causal market encoder. A maximum slot capacity is a
  compute-bound selected by temporal validation; active slot counts and slot
  meanings must not be hard-coded.

## How to leave a durable handoff

After every **material** change, do all that apply:

1. Update `docs/PROJECT_STATE.md` with the current phase, exact next action,
   blockers, and verification result.
2. Append a dated entry in `docs/WORKLOG.md`. A material change includes code,
   schema, data contract, dependency, model decision, experiment, external
   source interaction, or folder/repository topology change.
3. Add a numbered decision to `docs/DECISIONS.md` when the change is a durable
   trade-off rather than a reversible implementation detail.
4. Record commands/results at the level needed for reproduction, but redact
   secret values and never paste raw source bodies into the log.
5. Do not commit, push, fork, publish, delete material data, or change external
   permissions unless the user explicitly authorizes that action.

`WORKLOG.md` is append-only: correct a prior entry with a new entry rather than
rewriting history. Keep the documents portable by using repository-relative
paths whenever possible.

## Repository topology

```text
open-source-intelligene-workspace/
  open-source-intelligene/      # this implementation repository
  forks/KoBigBird/              # adjacent editable fork; independent Git history
  forks/PatchTST/               # adjacent editable fork; independent Git history
```

Fork code is integrated through adapters, pinned revisions, and tests—not by
copying its Git history into this repository. See `repositories.json` in the
workspace parent for remote/fork details.
