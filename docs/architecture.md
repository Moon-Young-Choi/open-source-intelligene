# open-source-intelligene architecture boundary

```text
DART source ZIP -> member inventory -> document blocks / DOM / table cells
                -> document encoder -> input-conditioned, dynamically gated latent slots

FSC availability-gated raw market path -> causal market encoder

dynamically gated slots + causal market state
                -> fusion
                -> probabilistic multi-horizon path decoder
                -> evidence pointer + calibrated path samples
                -> execution constraints / replay
```

The model may learn opaque latent variables. Provenance, time availability,
instrument identity, and execution constraints remain explicit because they
define whether an experiment is reproducible and tradable.

## Dynamic latent-slot allocation

The slot mechanism is input-conditioned: different documents may activate
different subsets of the available latent slots. Slot content, activation, and
economic interpretation are learned; no slot is assigned a human event type or
financial factor.

The current trainable prototype forms a finite set of candidate slots up to
`K_max`, then learns differentiable document-conditioned gates `g[i, k]` that
weight each candidate slot for observation `i`. Sparsity pressure discourages
every slot from being active for every document; diversity pressure discourages
the active slots from collapsing into the same representation. `K_max` is
required only for tensor shapes and compute. It is a resource bound chosen
through chronological validation, recorded in the experiment configuration, and
never selected from final-test performance. The model records the gate profile
and active-slot summary for each observation without treating either as a
hand-engineered feature.

The adapter/core/evaluation primitives are synthetic-tested, but this does not
yet constitute the production runtime: a strict persisted-dataset batch reader,
real KoBigBird weight manifest and forward/backward run, experiment runner,
final pre-test refit, and sealed-test capability remain required.

External forks remain adjacent repositories. Integration occurs through
adapters, pinned commits, and tests rather than by merging upstream histories
into this repository. PatchTST imports the audited adjacent fork at runtime. The
current KoBigBird adapter instead delegates to the pinned Transformers model-
repository implementation; it does not execute the adjacent KoBigBird source
tree. Production G5 must resolve that distinction and bind every tokenizer and
weight file hash before training.

The document boundary is intentionally source-preserving: raw ZIP files remain
in `data/raw`, API index rows in `data/bronze`, and parser-versioned
member/block representations in `data/silver`. XBRL stays inventoried but
outside the native HTML/text pathway until a separate structured-XBRL module is
introduced.
