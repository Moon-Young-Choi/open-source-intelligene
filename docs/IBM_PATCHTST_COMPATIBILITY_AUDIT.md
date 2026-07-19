# IBM Granite PatchTST compatibility audit

**Audit time:** 2026-07-19 16:17 KST
**Status:** technically compatible with a bounded adapter; not adopted
**Checkpoint:** `ibm-granite/granite-timeseries-patchtst` at
`7fe295d8bc8fbac8041b60ab351882634165517f`

## Scope and result boundary

This audit asks whether the IBM ETTh1 forecasting checkpoint can supply a
frozen market encoder for the already fixed 60-session IRVS inputs. It does not
approve the model, change the checked-in IRVS plan, replace DEC-019, invalidate
the current preflight, train a parameter, select on validation, or open TEST.
Only label-free encoder inputs were exercised. No target value or metric was
used, inspected, printed, or reported.

The result is **conditional technical pass**. The checkpoint cannot be loaded
into the current adjacent-fork adapter, but every learned Hugging Face encoder
parameter can be reused through a small, explicit Transformers-backed adapter.
Predictive usefulness for Korean equities remains completely untested.

## Immutable source and file evidence

The public model API resolves the repository to the exact revision above and
declares Apache-2.0 in its model-card metadata. The repository contains no
custom Python implementation. The downloaded local audit snapshot is under the
Git-ignored `artifacts/model-audits/` tree.

| File | Bytes | SHA-256 |
|---|---:|---|
| `README.md` | 6,491 | `0d738f21e4af2a95166283f96fb621de9cb6df14ef6617c0cb92b940e343b233` |
| `config.json` | 1,287 | `ea352fe0f40d0b4581469702464533c2cee7c016819a68d1c2be01a7c350c55a` |
| `generation_config.json` | 74 | `e4bf63f073138eaba314f40645dea0c621c41bbf9e9dbd5ee134702fb2e7bd8c` |
| `model.safetensors` | 2,472,368 | `c7fca6ed95f1b0c2be80f421f100ad744b0334b598b1fbacd4f5a5e01afdcc4f` |

The weight file is safetensors, not pickle. It contains 72 tensors: 70 under
the base model and exactly two forecast-head tensors. The original
`PatchTSTForPrediction` loaded on the locked project runtime with no missing,
unexpected, mismatched, or errored key:

- CPython 3.12.13;
- PyTorch 2.7.0 CPU;
- Transformers 4.57.1; and
- safetensors 0.8.0.

The exact original output shapes were encoder state `[2, 7, 43, 128]` and
forecast `[2, 96, 7]`. The complete model has 614,496 parameters; the two-tensor
forecast head accounts for 12,384 of them and is not needed by this project.

## Shape compatibility

The checkpoint uses shared channel embeddings and no channel attention. Its
trained encoder tensors therefore do not depend on the number of channels.
Changing seven channels to either eight or sixteen caused no learned-parameter
shape mismatch. Identical channels produced exactly identical states and a
channel permutation produced exactly the same permutation of outputs.

Changing the context from 512 to 60 changes the sequence from 42 patches plus
CLS to five patches plus CLS. Exactly one stored tensor changes shape:

```text
encoder.positional_encoder.position_enc: [43, 128] -> [6, 128]
```

This tensor is the deterministic sinusoidal position table and has
`requires_grad=False`; it is not learned. Every learned parameter, including
the learned CLS token, loaded from the checkpoint. A bounded adapter can retain
the checkpoint's CLS row and the last five patch-position rows
`[0, 38, 39, 40, 41, 42]`, aligning the available 60 sessions with the most
recent five 12-step patches in the original 512-step layout. This is preferable
to silently random-initialising or partially ignoring a learned weight.

The following policies should remain fixed if the checkpoint is adopted:

- patch length 12;
- stride 12, preserving the checkpoint's non-overlapping patch semantics;
- 128-dimensional states, 16 heads, three encoder layers, FFN 512;
- checkpoint CLS plus its final five fixed position rows; and
- frozen inference in evaluation mode.

## Real label-free IRVS input check

The exact 38 preflight observations contain 2,280 market sessions. All eight raw
FSC channels are observed in every session; missing counts are
`[0, 0, 0, 0, 0, 0, 0, 0]`.

Both eight-channel and sixteen-channel variants executed successfully:

| Variant | Hidden state | Result |
|---|---|---|
| eight raw channels + native observed mask | `[38, 8, 6, 128]` | finite and bitwise deterministic |
| eight raw + eight mask channels | `[38, 16, 6, 128]` | finite and bitwise deterministic |

The raw-channel states were exactly equal between the variants. The eight mask
channels were constant across all observations and generated constant redundant
states. Feeding those extra states into fusion would double the token count
without adding information for this fixed support. The recommended IRVS adapter
therefore uses eight raw channels, passes the eight observed flags through the
Hugging Face `past_observed_mask` interface, and fails closed if a future IRVS
support unexpectedly contains a missing value. A later full-MVP missingness
policy requires its own decision; it must not be inferred from this all-observed
slice.

The eight-channel audit tensor was `[38, 8, 6, 128]`, occupied 933,888 bytes,
and had SHA-256
`b30e4e6d629a0a71688e7481755272df7804294641e3e675fdfabbe9da977c6e`.
There were 25 distinct market tensors because multiple disclosures can share
the same issuer/cutoff market path. No tensor values are recorded here.

## Existing fusion and decoder compatibility

Flattening channel and position yields 48 market tokens per observation:

```text
[38, 8, 6, 128]
  -> [38, 48, 128] market state
  -> current CrossModalFusion
  -> [38, 64] fused state
  -> current ProbabilisticPathDecoder
  -> mean [38, 3] and scale_tril [38, 3, 3]
```

An isolated smoke passed with finite outputs and strictly positive Gaussian
scale diagonals. The existing fusion already projects an arbitrary market hidden
size to 64, so changing the market hidden size from 64 to 128 requires a new
projection weight during normal head training but no decoder redesign.

## CPU and memory check

With one PyTorch CPU thread and a frozen eight-channel encoder:

- median batch-four forward: approximately 0.024 seconds in the final audit;
- one 38-observation forward: approximately 0.17 seconds;
- observed process peak working set during the complete audit: approximately
  765 MB; and
- all encoder parameters were frozen.

The measured process peak includes Python, PyTorch, multiple simultaneously
instantiated audit models, restored dataset objects, fusion, and decoder. It is
well below the fixed 8 GiB IRVS limit. KoBigBird, not PatchTST, remains the
material CPU/runtime cost.

## Rejected shortcuts

1. **Do not load these weights into the current adjacent-fork adapter.** The
   current IRVS model is 64-dimensional, two-layer, four-head, LayerNorm,
   stride-six code from a different implementation. A permissive state-dict
   load would be misleading.
2. **Do not left-pad 60 sessions to 512 merely to preserve the old shape.** The
   Hugging Face observed mask affects scaling but is not an encoder attention
   padding mask. This would create 37 artificial historical patches that the
   CLS token can attend to.
3. **Do not retain the IBM 96-hour forecast head.** It is trained for ETTh1 and
   conflicts with the project's correlated 1/3/5-session Gaussian decoder.
4. **Do not call this a finance-pretrained model.** It is a supervised ETTh1
   electrical-transformer forecasting checkpoint, not a broad financial or
   general time-series foundation model.
5. **Do not treat technical execution as evidence of transfer quality.** The
   change from hours to trading sessions and the ETTh1-to-equity domain shift
   remain empirical risks.

## Governance impact if adopted

DEC-019 and the current plan explicitly bind a deterministic untrained
PatchTST. The current preflight also binds that plan and the current executable
code tree. Adoption therefore requires a controlled parent-bound model
amendment before any official cache, validation, or TEST result:

1. preserve the existing corpus, dataset, lineage, fixed split, and parent plan
   IDs as immutable inputs;
2. define a new model/encoder amendment ID rather than pretending the original
   plan always selected IBM;
3. pin the IBM revision and all four file hashes above;
4. implement a Transformers-backed pre-head adapter with strict learned-weight
   coverage and the fixed tail-position policy;
5. use eight raw channels and require the already observed zero-missing support;
6. refresh the executable-code lock and regenerate a parent-bound embedding
   preflight and cache identity; and
7. keep the encoder frozen and the IBM forecast head absent from checkpoints.

No validation metric or TEST result has been observed, so this is still a
methodologically permissible time to make that amendment. It is not a one-line
weight substitution, but it is a small bounded adapter rather than a model
redesign.

## Audit artifacts

The repeatable ignored audit script is
`artifacts/model-audits/run_patchtst_compatibility.py`, SHA-256
`81e0d71208dd76a0a117f9e4bedb604b8db7b42e78098ff8338941cfe2c75719`.
Its final JSON result is
`artifacts/model-audits/patchtst_compatibility_results.json`, SHA-256
`54fc680f2553a90303cd2d02929603a0c3d0c401cf310fae564a03fc0fb3ade9`.
Weights, tensors, and derived inputs remain under ignored local paths.

## Adoption outcome

DEC-022 subsequently adopted the audited IBM encoder before any validation or
TEST metric. Parent-bound amendment
`7b1f2c725e967c3a28e872bf7bbdcae8c9d400998f0011b16df5a2462bbda20a`
retains the eight-channel, all-observed, frozen pre-head policy described above.
It also applies a separate label-free 32-chunk KoBigBird resource ceiling that
excludes the 916- and 186-chunk document outliers without truncation.

The official 36-observation embedding cache is
`c4cadb1f125d7cdc1361d084a0188eaafa88f955e8fd641b2f944ed8d8b9cd6d`.
Its strict reader, three-partition bitwise re-encoding audit, and target-free
head-only forward smoke passed. This adoption establishes technical execution
only; it does not change the ETTh1-to-equity transfer limitation or make a
performance claim.
