# IRVS frozen-embedding and trained-head handoff

**Status:** Stage 6 interview delivery complete; bounded IRVS complete<br>
**Scope boundary:** frozen encoders, one fixed TRAIN/VALIDATION head fit, and one
terminal TEST evaluation. TEST is permanently bound to its write-once stage lock.

Korean delivery documents:

- `docs/INTERVIEW_PACKAGE_KO.md`: interview narrative, tensor mathematics,
  parameter derivation, metrics, limitations, and expected questions.
- `docs/INTERVIEW_RUNBOOK_KO.md`: read-only quick start, exact commands, plots,
  artifact map, safety rules, backup, and new-experiment procedure.
- `scripts/show_interview_result.ps1`: one-command fixed-ID and TEST-metric view.

## Frozen upstream identities

| Boundary | Identity |
|---|---|
| IRVS parent plan | `a6d2007505dfab90146c4fb3ac8b1a1e4e0130570658a56fd33bc315dd366a33` |
| Dataset build | `6e0270a38fad96d8fe8953d7ba6dcbcebf6529b1813e10676e36ea450fb2a077` |
| Dataset manifest | `54c48e727202392cefc3958d0a4707d627e61e415b091c38a3f10dffe3e221d0` |
| Correction-lineage lock | `0b1f8014e537e9b0b8b90e2776f767ceab539eb495f148550ed49de1989fd1e6` |
| Correction registry | `8266ce546559dd03fcce732c68296d5843b5bdfddda3bc6a257497c88fb2df56` |
| Fixed split | `b7cb3f5ad23c27d1481f86a9be06272b0ac1efebaa3f9050cf07f43261973df9` |
| Encoder amendment | `7b1f2c725e967c3a28e872bf7bbdcae8c9d400998f0011b16df5a2462bbda20a` |
| Cache-generation executable code | `50387fbb09d209e1ff46afc7b33700a06e1e1212f5540febda6d0d9570d6ac21` |
| Stage 4 executable code | `2c43518275a14d0139c838f69272e271b76e032fca0a413cf3f057d61d2be907` |
| Embedding support | `347d27880bd28ffb1706f6c445a38ba05304e54277919b54072553aa20304b94` |
| Embedding preflight | `30e8ce05ae50b8fcc9cc3f8ec1f59e1abf8960b8fb6b852ada2bd7beed77c780` |
| Embedding cache | `c4cadb1f125d7cdc1361d084a0188eaafa88f955e8fd641b2f944ed8d8b9cd6d` |
| Cache manifest SHA-256 | `4c2062f2d630a838550826e8f9b90acd6774864d4ee5809ed37b5adb853de261` |
| Cache compatibility | `0d1e3047525471a67d98f87aa886beae8bd957d0e754c9c0c36aff407a2a9227` |
| Encoder/cache code boundary | `ee228d5b59a5f9f6012bd0b433076b21a9554dde4296e72f114fbb4944dcf55b` |

The upstream fixed split remains 23 train, 7 validation, and 8 test. DEC-022's
label-free 32-chunk resource policy excludes one 186-chunk TRAIN observation
and one 916-chunk VALIDATION observation without truncating either document.
The official encoder/cache support is therefore **22/6/8 = 36 observations**.
It contains 217 KoBigBird chunks, has a maximum of 26 chunks, and has zero
truncated document.

## Frozen encoder identities

- KoBigBird model revision:
  `8a37e13f8166f9c9ffbd32c4040ef0d919406b66`.
- KoBigBird weight SHA-256:
  `a136c042a8a5bb60cf97017678ccd02c94eb7b851697ca8e4e92c2f93108da07`.
- IBM PatchTST model revision:
  `7fe295d8bc8fbac8041b60ab351882634165517f`.
- IBM PatchTST weight SHA-256:
  `c7fca6ed95f1b0c2be80f421f100ad744b0334b598b1fbacd4f5a5e01afdcc4f`.
- Both encoders are frozen, in evaluation mode, and loaded only from exact
  ignored local safetensors snapshots. The IBM forecast head is absent.
- KoBigBird chunk length is 4,096 and inference chunk batch size remains one.
- Each cached document state has hidden width 768. Each cached market state is
  exactly `[48, 128]`.

## Completed cache evidence

The immutable ignored cache is:

```text
artifacts/interview-a6d200/embedding-cache-enc-7b1f2c72/ec-b0a6f82cb4fb
```

It contains 36 safetensors entries plus three canonical JSON/JSONL metadata
files: 39 files and 21,358,227 bytes total. Tensor payloads occupy 21,288,111
bytes; the largest observation payload is 2,436,929 bytes. The exact two
resource-excluded observation IDs are absent.

Strict restoration verified every file identity and tensor. A label-free head
smoke produced finite means `[4, 3]`, finite lower-triangular scales
`[4, 3, 3]`, and positive scale diagonals from 3,631,370 trainable head
parameters. The checkpoint boundary contained no encoder parameter and the
smoke recorded `target_accessed=false`.

Fixed TRAIN, VALIDATION, and TEST samples were independently re-encoded after
cache publication. KoBigBird states, IBM PatchTST states, and both valid masks
were bitwise equal to the persisted cache in all three cases.

The metadata contains hashes, shapes, opaque observation IDs, and encoder
identities only. It contains no document text, raw market values, labels,
targets, credentials, or API keys, and it does not copy either model checkpoint
into the cache.

The checked-in compatibility receipt is
`configs/interview-embedding-cache-compatibility.json`. It preserves the
cache-generation executable identity while separately locking the files that
determine encoder inputs and outputs. Decoder/head-only changes therefore
require a new global executable-code lock and a new training run, but do not
require regenerating this cache. Encoder/cache-boundary drift and cache or
receipt tampering still fail closed.

## Completed Stage 4 — CPU decoder training

The authorized command completed under the following exact boundary:

```powershell
.\.venv\Scripts\osi-interview.exe train `
  --plan configs/interview-research-slice.json `
  --encoder-amendment configs/interview-ibm-patchtst-amendment.json `
  --data-root data `
  --dataset-output-root data/processed/interview-a6d200 `
  --dataset-build-id 6e0270a38fad96d8fe8953d7ba6dcbcebf6529b1813e10676e36ea450fb2a077 `
  --dataset-manifest-sha256 54c48e727202392cefc3958d0a4707d627e61e415b091c38a3f10dffe3e221d0 `
  --lineage-lock artifacts/interview-a6d200/lineage-lock.json `
  --lineage-lock-id 0b1f8014e537e9b0b8b90e2776f767ceab539eb495f148550ed49de1989fd1e6 `
  --embedding-cache-directory artifacts/interview-a6d200/embedding-cache-enc-7b1f2c72/ec-b0a6f82cb4fb `
  --embedding-cache-id c4cadb1f125d7cdc1361d084a0188eaafa88f955e8fd641b2f944ed8d8b9cd6d `
  --cache-compatibility configs/interview-embedding-cache-compatibility.json `
  --training-output-root artifacts/interview-a6d200/head-training-enc-7b1f2c72
```

This command reads only the frozen cache for encoder inputs. It trains the
slot allocator, cross-modal fusion, and correlated Gaussian decoder on TRAIN,
uses VALIDATION for the fixed checkpoint choice, and rejects TEST labels from
the training path. Stage 5 remains the only authorized one-time TEST evaluation.

### Training result

| Boundary | Result |
|---|---|
| TRAIN / VALIDATION support | `22 / 6` |
| Training run | `3741d772d475950933688d64cf9cc07e801654bef8ef20d76e8dede3ac2baa09` |
| Training manifest SHA-256 | `aa35cdd6a8167d43f6eef16fc2d2bcd15148c384e48d1ce3b714197e205c8edf` |
| Checkpoint SHA-256 | `6c073c6c5fd5305b32393f6f3b0a356d7e2fa88a58b939b775bfb382dc6fc2b3` |
| Best epoch | `15` |
| Best VALIDATION NLL | `-3.264897584915161` |
| Stop reason | `early_stopping` after 22 recorded epochs |
| Main-fit CPU runtime | `8.39685790000658 seconds` |
| Checkpoint | `27` float32 tensors, `14,528,080` bytes |
| Trainable parameters | `3,631,370` |

The immutable bundle strictly restores from its external run and manifest IDs.
Its checkpoint contains 3,548,161 slot-allocation parameters, 82,624 fusion
parameters, and 585 Gaussian output parameters, with zero encoder, KoBigBird,
or PatchTST tensor. A separately restored best checkpoint produced finite
`[4,3]` means and positive-diagonal `[4,3,3]` scales on VALIDATION only.

### Trainable-head specification

- Input-conditioned slots: four learned 768-wide queries use four-head
  attention over the variable-length KoBigBird state. A `1536 -> 768 -> 1`
  GELU/sigmoid gate conditions each slot on the masked document summary.
- Cross-modal fusion: document slots project `768 -> 64`; 48 IBM PatchTST
  tokens project `128 -> 64`. Four-head attention lets gated document slots
  attend to historical market tokens. The gated slot and masked market
  summaries concatenate to 128 and pass through `128 -> 64`, GELU, and layer
  normalization.
- Probabilistic decoder: one `64 -> 9` linear head emits three means for the
  1/3/5-session return horizons and six lower-triangular Cholesky parameters.
  Diagonal scales use `softplus + 1e-4`; the resulting correlated Gaussian
  covariance is positive definite.
- Objective and optimizer: joint Gaussian NLL plus `0.001` slot sparsity and
  `0.001` diversity penalties; AdamW, learning rate `0.001`, weight decay
  `0.0001`, gradient clipping `1.0`, batch size four, CPU, seed 1729, maximum
  40 epochs, and validation patience five.

## Completed Stage 5 — single fixed TEST evaluation

This exact authorized command wrote the TEST-stage lock before opening TEST and
completed once. Repeating it now fails before TEST reopening:

```powershell
.\.venv\Scripts\osi-interview.exe evaluate `
  --plan configs/interview-research-slice.json `
  --encoder-amendment configs/interview-ibm-patchtst-amendment.json `
  --data-root data `
  --dataset-output-root data/processed/interview-a6d200 `
  --dataset-build-id 6e0270a38fad96d8fe8953d7ba6dcbcebf6529b1813e10676e36ea450fb2a077 `
  --dataset-manifest-sha256 54c48e727202392cefc3958d0a4707d627e61e415b091c38a3f10dffe3e221d0 `
  --lineage-lock artifacts/interview-a6d200/lineage-lock.json `
  --lineage-lock-id 0b1f8014e537e9b0b8b90e2776f767ceab539eb495f148550ed49de1989fd1e6 `
  --embedding-cache-directory artifacts/interview-a6d200/embedding-cache-enc-7b1f2c72/ec-b0a6f82cb4fb `
  --embedding-cache-id c4cadb1f125d7cdc1361d084a0188eaafa88f955e8fd641b2f944ed8d8b9cd6d `
  --cache-compatibility configs/interview-embedding-cache-compatibility.json `
  --training-output-root artifacts/interview-a6d200/head-training-enc-7b1f2c72 `
  --training-run-id 3741d772d475950933688d64cf9cc07e801654bef8ef20d76e8dede3ac2baa09 `
  --training-manifest-sha256 aa35cdd6a8167d43f6eef16fc2d2bcd15148c384e48d1ce3b714197e205c8edf `
  --prediction-output-root artifacts/interview-a6d200/irvs-5-3741d772d47595093368/predictions `
  --evaluation-output-root artifacts/interview-a6d200/irvs-5-3741d772d47595093368/evaluation `
  --plots-root artifacts/interview-a6d200/irvs-5-3741d772d47595093368/plots `
  --report-manifest artifacts/interview-a6d200/irvs-5-3741d772d47595093368/report-manifest.json `
  --test-stage-lock artifacts/interview-a6d200/irvs-5-3741d772d47595093368/test-stage-lock.json
```

### Terminal artifact identities

| Boundary | Identity |
|---|---|
| TEST-stage lock | `aee554f7b441e1381e3137dc1bac5e3c75295e5053fcc82ed765157d55a0dc6f` |
| Prediction artifact | `d1c1fdd6d0ba5d68f8b972aa11d540f8e2a52daefeb9deff39b5a1b79594cb5c` |
| Prediction manifest | `e51241cd700e98868870fc8305732bdc117eb5a914a6122cea27f83c7fa3539d` |
| Evaluation result | `28eab5ed28d8a892805d5bc7a673fa1cdc6a95b7a41a0552c83659999ba4da66` |
| Evaluation manifest | `f94598875946c48c7577b0a61f39fdd26fdd20d6214c28998a53b55ceaa711ad` |
| Final report | `da6568f13d6b7d12dee962833251438cebed5b39b43c985115d9792b8fc3d28f` |

Strict restoration verified 22 TRAIN actual rows, six VALIDATION prediction
rows, eight TEST prediction rows, both evaluation files, the report, TEST lock,
and all 12 SVG hashes. The marker is
`single-test-evaluation-after-validation/v1`; replay is rejected before TEST
can reopen.

### Fixed TEST metrics

Lower is better for NLL, CRPS, and MAE. Higher is better for direction accuracy;
the coverage target is 0.8.

| Horizon | Method | NLL | CRPS | MAE | Direction | 80% coverage |
|---:|---|---:|---:|---:|---:|---:|
| 1 | model | -1.4345 | 0.03108 | 0.05013 | 0.500 | 1.000 |
| 1 | zero return | -2.9722 | 0.00613 | 0.00748 | 0.500 | 0.875 |
| 1 | train mean | -2.9698 | 0.00616 | 0.00748 | 0.500 | 0.875 |
| 3 | model | -0.7522 | 0.04765 | 0.04749 | 0.125 | 1.000 |
| 3 | zero return | -2.2377 | 0.01119 | 0.01177 | 0.125 | 1.000 |
| 3 | train mean | -2.2173 | 0.01182 | 0.01461 | 0.125 | 1.000 |
| 5 | model | -0.7203 | 0.04981 | 0.04755 | 0.250 | 1.000 |
| 5 | zero return | -2.0837 | 0.01383 | 0.01505 | 0.250 | 1.000 |
| 5 | train mean | -2.0828 | 0.01383 | 0.01354 | 0.750 | 1.000 |

Across the three horizons, the model averages NLL `-0.9690`, CRPS `0.04285`,
MAE `0.04839`, direction accuracy `0.2917`, and coverage `1.0`. It does not beat
either fixed baseline on NLL, CRPS, or MAE. Its direction accuracy ties the zero
baseline overall and trails the train-mean baseline. Coverage of 1.0 against a
0.8 target, together with the error metrics, indicates overly wide/weakly
centered predictions rather than superior calibration.

This is a bounded negative result, not evidence that the frozen encoders or the
full research idea are ineffective. TEST contains only eight observations, and
the 3.63-million-parameter head is large relative to 22 TRAIN observations. The
valid claim is that the audited DART/FSC-to-cache-to-model-to-terminal-metric
cycle works and that its fixed baselines prevented an exaggerated performance
claim. No post-TEST tuning or rerun is permitted for this result.
