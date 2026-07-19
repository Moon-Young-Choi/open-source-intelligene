# IRVS frozen-embedding handoff

**Status:** ready to start the fixed encoder stage<br>
**Scope boundary:** no model weight, tokenizer, encoder state, or embedding
tensor has been downloaded or generated yet.

## Frozen upstream identities

| Boundary | Identity |
|---|---|
| IRVS plan | `a6d2007505dfab90146c4fb3ac8b1a1e4e0130570658a56fd33bc315dd366a33` |
| Corpus source lock | `d730a32d7070cd906a46c3eae32fb64deb2e896686352c3cd725ba915dfc8833` |
| Dataset build | `6e0270a38fad96d8fe8953d7ba6dcbcebf6529b1813e10676e36ea450fb2a077` |
| Dataset manifest | `54c48e727202392cefc3958d0a4707d627e61e415b091c38a3f10dffe3e221d0` |
| Correction-lineage lock | `0b1f8014e537e9b0b8b90e2776f767ceab539eb495f148550ed49de1989fd1e6` |
| Correction registry | `8266ce546559dd03fcce732c68296d5843b5bdfddda3bc6a257497c88fb2df56` |
| Fixed split | `b7cb3f5ad23c27d1481f86a9be06272b0ac1efebaa3f9050cf07f43261973df9` |
| Executable code | `f6d21951da5e69dfa7658502dbd12b1dec3f1eadc523f793809a7f23d96aa8db` |
| Embedding support | `4c3e5ebad72c654fe30e3afa380a642e2e3222eade328b09b2b5d692f1b1892e` |
| Embedding preflight | `4d04653fb333c21e96c3fa080e0065e01908b3e562c27e42444f8bd11040c197` |

The fixed support is 23 train, 7 validation, and 8 test observations, with zero
fixed-split exclusion. `artifacts/interview-a6d200/embedding-preflight.json` is
the ignored immutable receipt. Repeating `osi-interview prepare` reproduced the
same preflight and support IDs exactly.

## Next command 1 — fetch the pinned KoBigBird snapshot

Run from the repository root:

```powershell
.\.venv\Scripts\osi-interview.exe fetch-kobigbird `
  --plan configs/interview-research-slice.json `
  --cache-dir artifacts/interview-a6d200/hf-cache
```

Record the returned `snapshot_path` and `identity_id`. The command permits only
the plan-pinned revision and six required tokenizer/config/safetensors files
inside ignored `artifacts/`. It does not train any parameter.

## Next command 2 — build the frozen embedding cache

Replace `<snapshot_path>` only with the exact path returned above:

```powershell
.\.venv\Scripts\osi-interview.exe cache `
  --plan configs/interview-research-slice.json `
  --data-root data `
  --dataset-output-root data/processed/interview-a6d200 `
  --dataset-build-id 6e0270a38fad96d8fe8953d7ba6dcbcebf6529b1813e10676e36ea450fb2a077 `
  --dataset-manifest-sha256 54c48e727202392cefc3958d0a4707d627e61e415b091c38a3f10dffe3e221d0 `
  --lineage-lock artifacts/interview-a6d200/lineage-lock.json `
  --lineage-lock-id 0b1f8014e537e9b0b8b90e2776f767ceab539eb495f148550ed49de1989fd1e6 `
  --preflight-manifest artifacts/interview-a6d200/embedding-preflight.json `
  --preflight-id 4d04653fb333c21e96c3fa080e0065e01908b3e562c27e42444f8bd11040c197 `
  --kobigbird-snapshot <snapshot_path> `
  --patchtst-repo ..\forks\PatchTST `
  --cache-root artifacts/interview-a6d200/embedding-cache
```

The cache command reconstructs and compares the full preflight before loading
either encoder. KoBigBird must be the pinned pretrained local-only safetensors
identity. PatchTST must be the pinned clean source at seed 1729 and is an
untrained deterministic frozen feature map, never a pretrained encoder.

## Fail-closed conditions

- Any plan, dataset, lineage, split, support, or executable-code drift requires
  a new exact preflight; the cache command rejects the current receipt.
- Raw/provider files, weights, and tensors must remain under ignored `data/` or
  `artifacts/`; the sensitive CLIs reject paths outside those roots.
- Cache progress reports counts only. It never prints document text, market
  rows, targets, credentials, weights, or tensors.
- Training and TEST evaluation are later stages and are not authorized by this
  handoff command pair.
