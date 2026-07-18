# DART document-bundle contract

The input to the document encoder is not a manually classified “event.” It is a
parser-versioned representation of the complete immutable archive returned for
one DART receipt number.

```text
OpenDART document ZIP
  → member inventory (every member and hash)
  → strict XML parse or deterministic legacy-HTML recovery
  → paragraph / heading / list-item / native table-cell blocks
  → data/silver/dart/document_{entries,blocks}/
```

## Parsing policy

- ZIP members are read in archive order; they are never extracted to disk.
- Every member receives its own SHA-256, byte count, decode outcome, parser
  strategy, and parse status.
- UTF-8, CP949, and EUC-KR decoding is strict. A member that cannot decode is
  recorded as failed rather than silently converted with replacement text.
- Well-formed markup uses `xml_strict`; legacy or malformed markup uses
  `html_recovery_stdlib`. `path_namespace` records which DOM produced a block.
- Entity declarations, unsafe paths, encrypted members, duplicate member names,
  extreme compression ratios, and oversized archives are rejected.
- Empty source table cells remain table-cell records, because cell coordinates
  and spans are part of the native document structure.

## Block policy

`DocumentBlock` retains the following structural fields:

```text
source_entry, entry_index, block_index, kind, text,
dom_path, path_namespace,
table_id, parent_table_id,
row_index, column_index, rowspan, colspan, cell_tag
```

Paragraphs inside a table are not separately emitted, which avoids duplicating
text already represented by the table cell. Nested tables receive their own
table IDs; their text is excluded from the enclosing cell's text.

XBRL members are inventoried and explicitly marked `skipped_xbrl`. They are not
mixed into the text encoder in the MVP; a later structured-XBRL module can
consume those same immutable member hashes.

## Provenance rule

Each silver row carries:

```text
rcept_no, archive_sha256, normalizer_version
```

The pipeline refuses to persist a normalized bundle unless its archive hash
matches the exact raw ZIP just stored. This makes a model evidence pointer
traceable from a block back to a ZIP member and original OpenDART receipt.

## Command

After setting `DART_API_KEY` in the local `.env`, fetch and normalize a single
filing in one operation:

```powershell
.\.venv\Scripts\osi-ingest.exe dart-document 20240102000001 --normalize
```

The command writes the original ZIP below `data/raw/dart/documents/` and its
member inventory plus blocks below `data/silver/dart/`.
