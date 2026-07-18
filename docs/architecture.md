# open-source-intelligene architecture boundary

```text
DART source ZIP ──> member inventory ──> document blocks / DOM / table cells ──> latent slots
                                                               │
pre-event raw market path ──> causal market encoder ───────────┤
                                                               ↓
                                               probabilistic path decoder
                                                               │
                                evidence pointer + calibrated path samples
                                                               │
                                               execution constraints/replay
```

The model may learn opaque latent variables. Provenance, time availability, instrument identity, and execution constraints remain explicit because they define whether an experiment is reproducible and tradable.

External forks remain adjacent repositories. Integration occurs through adapters, pinned commits, and tests rather than by merging upstream histories into this repository.

The document boundary is intentionally source-preserving: raw ZIP files remain in
`data/raw`, API index rows in `data/bronze`, and parser-versioned member/block
representations in `data/silver`. XBRL stays inventoried but outside the native
HTML/text pathway until a separate structured-XBRL module is introduced.
