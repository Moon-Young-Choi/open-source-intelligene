# Encoder adapter audit

**Audit date:** 2026-07-19 KST<br>
**Scope:** adjacent `KoBigBird` and `PatchTST` worktrees only

This record fixes the exact external code and the narrow interface used by the
main repository. Neither fork's legacy training environment is installed into
the source/data virtual environment.

## Locked sources

| Component | Upstream | Audited commit | License | License SHA-256 |
|---|---|---|---|---|
| KoBigBird | `monologg/KoBigBird` | `0d46da938def21fb8120b9a39a1aa52685353c5c` | Apache-2.0 | `1eb85fc97224598dad1852b5d6483bbcf0aa8608790dcc657a5a2a761ae9c8c6` |
| PatchTST | `yuqinie98/PatchTST` | `204c21efe0b39603ad6e2ca640ef5896646ab1a9` | Apache-2.0 | `1eb85fc97224598dad1852b5d6483bbcf0aa8608790dcc657a5a2a761ae9c8c6` |
| KoBigBird weights | `monologg/kobigbird-bert-base` | `8a37e13f8166f9c9ffbd32c4040ef0d919406b66` | not declared in the model-card metadata | n/a |

Both adjacent worktrees were clean and their feature branches matched the
listed upstream code commits when audited. The KoBigBird model repository's
immutable commit was resolved from the Hugging Face model API. Its model card
does not declare a weight license and the revision has no `LICENSE` file, so
the project may load it locally but must not redistribute the weights or claim
a redistribution right without a separate license resolution.

## Rejected legacy entry points

KoBigBird's task-specific fine-tuning path pins PyTorch 1.8.1, Transformers
4.11.3, Datasets 1.13.3, and scikit-learn 0.24.2. Its common sequence default is
512 tokens and the classification preprocessing uses `truncation=True`. That
path would silently discard most filing content and is not used.

PatchTST's legacy supervised environment pins PyTorch 1.11.0. Its public
`Model.forward` accepts `[batch, length, channel]`, runs a forecast head, and
returns forecasts rather than encoder states. The main adapter bypasses that
head and exposes the pinned `PatchTST_backbone.backbone` output after RevIN and
patch formation.

## Main-repository boundaries

The model extra is isolated and exactly pinned to NumPy 2.2.6, PyTorch 2.7.0,
and Transformers 4.57.1 for Python 3.11/3.12. Transformers 4.57.0 was rejected
after the package index identified it as a yanked release with setup errors.
Source collection, source-lock
verification, dataset builds, and report inspection have no model dependency.

The KoBigBird adapter:

- serializes every native DART paragraph/table cell with its entry, DOM path,
  table, and cell coordinates;
- tokenizes every block exactly once and greedily packs all tokens into chunks
  up to 4,096 positions;
- carries a token-to-block map through the encoder and reduces token states
  back to ordered block states;
- raises an error if an explicit chunk compute bound is exceeded; it never
  truncates a block or document; and
- requires an immutable pretrained-weight commit and defaults to local-only
  loading so a training run cannot silently fetch a changed revision.

The PatchTST adapter:

- verifies the adjacent fork HEAD and license bytes before importing it;
- accepts only the availability-gated historical path, never label rows;
- supplies the eight raw FSC channels in schema order plus eight binary
  observed-value mask channels, with missing raw values represented by zero
  only while their mask remains false;
- returns channel-independent patch states before the original forecast head;
  and
- allows bidirectional attention only inside the already historical 60-session
  context. It is causal at the forecast cutoff because no state at or after the
  entry session is present.

Patch length, stride, hidden size, and all later `K_max`/gate choices are
experiment parameters. They must be selected on chronological training and
validation folds and cannot be fixed from the one-example pilot or final test.
