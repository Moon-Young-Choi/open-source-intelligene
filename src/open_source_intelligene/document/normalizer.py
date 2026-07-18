"""Loss-aware DART document normalization from original ZIP archives.

This module deliberately has no dependency on an ingestion client.  It accepts
an immutable archive as bytes and emits blocks tied to the exact archive/member
hashes, so a later DART source adapter is only one possible input provider.
"""

from __future__ import annotations

import codecs
import hashlib
import io
import re
import zipfile
from dataclasses import dataclass, field
from enum import StrEnum
from html.parser import HTMLParser
from pathlib import PurePosixPath
from typing import Iterable
from xml.etree import ElementTree


NORMALIZER_VERSION = "0.2"
_TEXT_SUFFIXES = {".htm", ".html", ".xhtml", ".xml"}
_VOID_TAGS = {
    "area",
    "base",
    "br",
    "col",
    "embed",
    "hr",
    "img",
    "input",
    "link",
    "meta",
    "param",
    "source",
    "track",
    "wbr",
}
_IGNORED_TAGS = {"script", "style", "noscript", "template", "head", "svg"}
_BLOCK_TAGS = {
    "address",
    "article",
    "blockquote",
    "dd",
    "div",
    "dl",
    "dt",
    "figcaption",
    "figure",
    "footer",
    "header",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "li",
    "main",
    "ol",
    "p",
    "section",
    "ul",
}
_XML_ENCODING_RE = re.compile(r"<\?xml[^>]*encoding\s*=\s*['\"]([^'\"]+)", re.IGNORECASE)
_HTML_CHARSET_RE = re.compile(r"<meta[^>]+charset\s*=\s*['\"]?([^\s'\"/>;]+)", re.IGNORECASE)
_HTML_CONTENT_TYPE_RE = re.compile(r"charset\s*=\s*['\"]?([^\s'\"/>;]+)", re.IGNORECASE)
_DOCTYPE_RE = re.compile(r"<!DOCTYPE", re.IGNORECASE)
_ENTITY_RE = re.compile(r"<!ENTITY", re.IGNORECASE)


class DocumentNormalizationError(ValueError):
    """Raised for an unsafe or unsupported raw document archive."""


class BlockKind(StrEnum):
    """Structural kinds available to a future document encoder."""

    PARAGRAPH = "paragraph"
    HEADING = "heading"
    LIST_ITEM = "list_item"
    TABLE_CAPTION = "table_caption"
    TABLE_CELL = "table_cell"


@dataclass(frozen=True, slots=True)
class DocumentEntry:
    """Provenance and parse outcome for every member of a DART source archive."""

    name: str
    entry_index: int
    sha256: str
    byte_count: int
    parsed_as_text: bool
    markup_kind: str
    declared_encoding: str | None
    detected_encoding: str | None
    parser: str | None
    parse_status: str
    parse_error: str | None


@dataclass(frozen=True, slots=True)
class DocumentBlock:
    """One native document block, without a hand-authored financial label."""

    source_entry: str
    entry_index: int
    block_index: int
    kind: BlockKind
    text: str
    dom_path: str
    path_namespace: str
    table_id: str | None = None
    parent_table_id: str | None = None
    row_index: int | None = None
    column_index: int | None = None
    rowspan: int | None = None
    colspan: int | None = None
    cell_tag: str | None = None

    def __post_init__(self) -> None:
        if not self.text and self.kind is not BlockKind.TABLE_CELL:
            raise ValueError("Non-table document blocks must have non-empty text")
        if not self.dom_path.startswith("/"):
            raise ValueError("DOM paths must be absolute within their document entry")
        if not self.path_namespace:
            raise ValueError("Document blocks must identify the DOM parser namespace")
        table_fields = (self.table_id, self.row_index, self.column_index, self.rowspan, self.colspan)
        if self.kind is BlockKind.TABLE_CELL and any(field is None for field in table_fields):
            raise ValueError("Table-cell blocks require native table coordinates")


@dataclass(frozen=True, slots=True)
class NormalizedDocumentBundle:
    """A loss-aware, archive-level representation of a single DART filing."""

    rcept_no: str
    archive_sha256: str
    normalizer_version: str
    entries: tuple[DocumentEntry, ...]
    blocks: tuple[DocumentBlock, ...]


@dataclass(frozen=True, slots=True)
class DocumentBundleRef:
    """A durable link from one raw filing archive to its silver block artifacts."""

    rcept_no: str
    archive_sha256: str
    normalizer_version: str
    entries_artifact_sha256: str
    blocks_artifact_sha256: str


@dataclass(slots=True)
class _Node:
    tag: str
    attributes: dict[str, str]
    parent: _Node | None
    children: list[_Node | str] = field(default_factory=list)
    dom_path: str = ""


class _TolerantHtmlTree(HTMLParser):
    """A deterministic recovery parser for malformed legacy HTML exports."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.root = _Node(tag="#document", attributes={}, parent=None)
        self._stack = [self.root]

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        normalized_tag = tag.lower()
        node = _Node(
            tag=normalized_tag,
            attributes={name.lower(): value or "" for name, value in attrs},
            parent=self._stack[-1],
        )
        self._stack[-1].children.append(node)
        if normalized_tag not in _VOID_TAGS:
            self._stack.append(node)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs)
        if tag.lower() not in _VOID_TAGS:
            self.handle_endtag(tag)

    def handle_endtag(self, tag: str) -> None:
        normalized_tag = tag.lower()
        for index in range(len(self._stack) - 1, 0, -1):
            if self._stack[index].tag == normalized_tag:
                del self._stack[index:]
                return

    def handle_data(self, data: str) -> None:
        if data:
            self._stack[-1].children.append(data)


class DartDocumentNormalizer:
    """Convert all safe, text-like DART ZIP members into structural blocks."""

    def __init__(
        self,
        *,
        max_entries: int = 10_000,
        max_uncompressed_bytes: int = 1_000_000_000,
        max_member_uncompressed_bytes: int = 250_000_000,
        max_compression_ratio: int = 1_000,
    ) -> None:
        self._max_entries = max_entries
        self._max_uncompressed_bytes = max_uncompressed_bytes
        self._max_member_uncompressed_bytes = max_member_uncompressed_bytes
        self._max_compression_ratio = max_compression_ratio

    def normalize(self, *, rcept_no: str, archive_bytes: bytes) -> NormalizedDocumentBundle:
        """Normalize archive members in ZIP order without extracting them to disk."""

        if len(rcept_no) != 14 or not rcept_no.isdigit():
            raise ValueError("rcept_no must be a fourteen-digit DART receipt number")
        archive_sha256 = hashlib.sha256(archive_bytes).hexdigest()
        try:
            compressed = zipfile.ZipFile(io.BytesIO(archive_bytes))
        except zipfile.BadZipFile as error:
            raise DocumentNormalizationError("DART document archive is not a readable ZIP file") from error

        with compressed:
            infos = compressed.infolist()
            self._validate_infos(infos)
            entries: list[DocumentEntry] = []
            blocks: list[DocumentBlock] = []
            block_index = 0
            for entry_index, info in enumerate(infos):
                raw = compressed.read(info)
                entry, entry_blocks = self._normalize_member(
                    raw,
                    filename=info.filename,
                    entry_index=entry_index,
                    starting_block_index=block_index,
                )
                entries.append(entry)
                blocks.extend(entry_blocks)
                block_index += len(entry_blocks)

        return NormalizedDocumentBundle(
            rcept_no=rcept_no,
            archive_sha256=archive_sha256,
            normalizer_version=NORMALIZER_VERSION,
            entries=tuple(entries),
            blocks=tuple(blocks),
        )

    def _normalize_member(
        self,
        raw: bytes,
        *,
        filename: str,
        entry_index: int,
        starting_block_index: int,
    ) -> tuple[DocumentEntry, tuple[DocumentBlock, ...]]:
        member_sha256 = hashlib.sha256(raw).hexdigest()
        if not self._is_text_member(filename):
            return (
                DocumentEntry(
                    name=filename,
                    entry_index=entry_index,
                    sha256=member_sha256,
                    byte_count=len(raw),
                    parsed_as_text=False,
                    markup_kind="opaque",
                    declared_encoding=None,
                    detected_encoding=None,
                    parser=None,
                    parse_status="skipped",
                    parse_error=None,
                ),
                (),
            )

        declared_encoding = _declared_encoding(raw)
        try:
            source, detected_encoding = _decode_document(raw, declared_encoding)
            tree, parser_name = _parse_markup(source)
            if _is_xbrl(tree):
                return (
                    DocumentEntry(
                        name=filename,
                        entry_index=entry_index,
                        sha256=member_sha256,
                        byte_count=len(raw),
                        parsed_as_text=False,
                        markup_kind="xbrl",
                        declared_encoding=declared_encoding,
                        detected_encoding=detected_encoding,
                        parser=parser_name,
                        parse_status="skipped_xbrl",
                        parse_error=None,
                    ),
                    (),
                )
            _assign_dom_paths(tree)
            entry_blocks = _extract_blocks(
                tree,
                source_entry=filename,
                entry_index=entry_index,
                starting_block_index=starting_block_index,
                path_namespace=parser_name,
            )
            return (
                DocumentEntry(
                    name=filename,
                    entry_index=entry_index,
                    sha256=member_sha256,
                    byte_count=len(raw),
                    parsed_as_text=True,
                    markup_kind="xml" if parser_name == "xml_strict" else "html",
                    declared_encoding=declared_encoding,
                    detected_encoding=detected_encoding,
                    parser=parser_name,
                    parse_status="parsed" if parser_name == "xml_strict" else "recovered",
                    parse_error=None,
                ),
                entry_blocks,
            )
        except DocumentNormalizationError:
            raise
        except (UnicodeError, ValueError) as error:
            return (
                DocumentEntry(
                    name=filename,
                    entry_index=entry_index,
                    sha256=member_sha256,
                    byte_count=len(raw),
                    parsed_as_text=False,
                    markup_kind="unknown",
                    declared_encoding=declared_encoding,
                    detected_encoding=None,
                    parser=None,
                    parse_status="failed",
                    parse_error=f"{type(error).__name__}: {error}",
                ),
                (),
            )

    def _validate_infos(self, infos: Iterable[zipfile.ZipInfo]) -> None:
        info_list = list(infos)
        if len(info_list) > self._max_entries:
            raise DocumentNormalizationError("DART document archive has too many members")
        if sum(info.file_size for info in info_list) > self._max_uncompressed_bytes:
            raise DocumentNormalizationError("DART document archive exceeds the uncompressed-size guard")

        names: set[str] = set()
        for info in info_list:
            if info.filename in names:
                raise DocumentNormalizationError("DART document archive contains a duplicate member name")
            names.add(info.filename)
            if "\x00" in info.filename:
                raise DocumentNormalizationError("DART document archive contains a NUL byte in a member name")
            path = PurePosixPath(info.filename.replace("\\", "/"))
            if path.is_absolute() or ".." in path.parts or any(":" in part for part in path.parts):
                raise DocumentNormalizationError("DART document archive contains an unsafe entry path")
            if info.flag_bits & 0x1:
                raise DocumentNormalizationError("Encrypted DART document members are unsupported")
            if info.file_size > self._max_member_uncompressed_bytes:
                raise DocumentNormalizationError("DART document member exceeds the uncompressed-size guard")
            if info.file_size > 0 and info.compress_size == 0:
                raise DocumentNormalizationError("DART document member has an invalid compressed size")
            if info.compress_size > 0 and info.file_size / info.compress_size > self._max_compression_ratio:
                raise DocumentNormalizationError("DART document member exceeds the compression-ratio guard")

    @staticmethod
    def _is_text_member(filename: str) -> bool:
        return PurePosixPath(filename).suffix.lower() in _TEXT_SUFFIXES


def _declared_encoding(raw: bytes) -> str | None:
    """Read an encoding declaration without assuming the byte payload's charset."""

    probe = raw[:8192].decode("latin-1")
    for pattern in (_XML_ENCODING_RE, _HTML_CHARSET_RE, _HTML_CONTENT_TYPE_RE):
        match = pattern.search(probe)
        if not match:
            continue
        try:
            return codecs.lookup(match.group(1).strip()).name
        except LookupError:
            return None
    return None


def _decode_document(raw: bytes, declared_encoding: str | None) -> tuple[str, str]:
    """Decode strictly; a corrupt member remains an audited failure, never replacement text."""

    candidates = [declared_encoding, "utf-8-sig", "utf-8", "cp949", "euc-kr"]
    attempted: list[str] = []
    for candidate in candidates:
        if candidate is None or candidate in attempted:
            continue
        attempted.append(candidate)
        try:
            return raw.decode(candidate), candidate
        except (LookupError, UnicodeDecodeError):
            continue
    raise UnicodeError(f"No strict decoder succeeded ({', '.join(attempted)})")


def _parse_markup(source: str) -> tuple[_Node, str]:
    """Prefer strict XML; fall back to deterministic HTML recovery for legacy markup."""

    if _ENTITY_RE.search(source):
        raise DocumentNormalizationError("Entity declarations are not accepted in DART document members")
    if not _DOCTYPE_RE.search(source):
        try:
            element = ElementTree.fromstring(source)
        except ElementTree.ParseError:
            pass
        else:
            root = _Node(tag="#document", attributes={}, parent=None)
            root.children.append(_node_from_element(element, root))
            return root, "xml_strict"

    parser = _TolerantHtmlTree()
    parser.feed(source)
    parser.close()
    return parser.root, "html_recovery_stdlib"


def _node_from_element(element: ElementTree.Element, parent: _Node) -> _Node:
    node = _Node(
        tag=_local_name(element.tag).lower(),
        attributes={_local_name(key).lower(): value for key, value in element.attrib.items()},
        parent=parent,
    )
    if element.text:
        node.children.append(element.text)
    for child_element in list(element):
        if not isinstance(child_element.tag, str):
            continue
        child = _node_from_element(child_element, node)
        node.children.append(child)
        if child_element.tail:
            node.children.append(child_element.tail)
    return node


def _local_name(value: str) -> str:
    return value.rsplit("}", maxsplit=1)[-1]


def _is_xbrl(tree: _Node) -> bool:
    return any(node.tag == "xbrl" for node in _descendants(tree))


def _extract_blocks(
    tree: _Node,
    *,
    source_entry: str,
    entry_index: int,
    starting_block_index: int,
    path_namespace: str,
) -> tuple[DocumentBlock, ...]:
    body = next((node for node in _descendants(tree) if node.tag == "body"), tree)
    blocks: list[DocumentBlock] = []
    table_counter = 0

    def append_block(
        kind: BlockKind,
        text: str,
        node: _Node,
        *,
        table_id: str | None = None,
        parent_table_id: str | None = None,
        row_index: int | None = None,
        column_index: int | None = None,
        rowspan: int | None = None,
        colspan: int | None = None,
        cell_tag: str | None = None,
        allow_empty: bool = False,
    ) -> None:
        normalized = _normalize_whitespace(text)
        if not normalized and not allow_empty:
            return
        blocks.append(
            DocumentBlock(
                source_entry=source_entry,
                entry_index=entry_index,
                block_index=starting_block_index + len(blocks),
                kind=kind,
                text=normalized,
                dom_path=node.dom_path or "/#document[1]",
                path_namespace=path_namespace,
                table_id=table_id,
                parent_table_id=parent_table_id,
                row_index=row_index,
                column_index=column_index,
                rowspan=rowspan,
                colspan=colspan,
                cell_tag=cell_tag,
            )
        )

    def emit_table(table: _Node, parent_table_id: str | None = None) -> None:
        nonlocal table_counter
        table_counter += 1
        table_id = f"{entry_index}-table-{table_counter:04d}"
        captions = [
            node
            for node in _descendants(table)
            if node.tag == "caption" and _nearest_ancestor_with_tag(node, "table") is table
        ]
        for caption in captions:
            append_block(
                BlockKind.TABLE_CAPTION,
                _text_content(caption),
                caption,
                table_id=table_id,
                parent_table_id=parent_table_id,
            )

        occupied: set[tuple[int, int]] = set()
        rows = [
            node
            for node in _descendants(table)
            if node.tag == "tr" and _nearest_ancestor_with_tag(node, "table") is table
        ]
        for row_index, row in enumerate(rows):
            column_index = 0
            cells = [
                node
                for node in _descendants(row)
                if node.tag in {"td", "th"}
                and _nearest_ancestor_with_tag(node, "tr") is row
                and _nearest_ancestor_with_tag(node, "table") is table
            ]
            for cell in cells:
                while (row_index, column_index) in occupied:
                    column_index += 1
                rowspan = _positive_span(cell.attributes.get("rowspan"))
                colspan = _positive_span(cell.attributes.get("colspan"))
                append_block(
                    BlockKind.TABLE_CELL,
                    _text_content(cell, exclude_nested_tables=True),
                    cell,
                    table_id=table_id,
                    parent_table_id=parent_table_id,
                    row_index=row_index,
                    column_index=column_index,
                    rowspan=rowspan,
                    colspan=colspan,
                    cell_tag=cell.tag,
                    allow_empty=True,
                )
                for covered_row in range(row_index, row_index + rowspan):
                    for covered_column in range(column_index, column_index + colspan):
                        occupied.add((covered_row, covered_column))
                column_index += colspan

        nested_tables = [
            node
            for node in _descendants(table)
            if node.tag == "table" and node is not table and _nearest_ancestor_with_tag(node, "table") is table
        ]
        for nested_table in nested_tables:
            emit_table(nested_table, parent_table_id=table_id)

    def walk(node: _Node) -> None:
        if node.tag in _IGNORED_TAGS:
            return
        if node.tag == "table":
            emit_table(node)
            return
        if node.tag in _BLOCK_TAGS and not _has_descendant_content_block(node):
            append_block(_block_kind(node.tag), _text_content(node), node)
            return

        child_nodes = [child for child in node.children if isinstance(child, _Node)]
        if not child_nodes and node.tag != "#document":
            append_block(BlockKind.PARAGRAPH, _text_content(node), node)
            return
        for child in node.children:
            if isinstance(child, _Node):
                walk(child)
            else:
                append_block(BlockKind.PARAGRAPH, child, node)

    walk(body)
    return tuple(blocks)


def _assign_dom_paths(node: _Node) -> None:
    counts: dict[str, int] = {}
    for child in node.children:
        if not isinstance(child, _Node):
            continue
        counts[child.tag] = counts.get(child.tag, 0) + 1
        prefix = "" if node.tag == "#document" else node.dom_path
        child.dom_path = f"{prefix}/{child.tag}[{counts[child.tag]}]"
        _assign_dom_paths(child)


def _descendants(node: _Node) -> Iterable[_Node]:
    for child in node.children:
        if isinstance(child, _Node):
            yield child
            yield from _descendants(child)


def _nearest_ancestor_with_tag(node: _Node, tag: str) -> _Node | None:
    current = node.parent
    while current is not None:
        if current.tag == tag:
            return current
        current = current.parent
    return None


def _has_descendant_content_block(node: _Node) -> bool:
    return any(descendant.tag in _BLOCK_TAGS or descendant.tag == "table" for descendant in _descendants(node))


def _text_content(node: _Node, *, exclude_nested_tables: bool = False) -> str:
    fragments: list[str] = []
    for child in node.children:
        if isinstance(child, str):
            fragments.append(child)
        elif child.tag in _IGNORED_TAGS:
            continue
        elif child.tag == "table" and exclude_nested_tables:
            continue
        elif child.tag == "br":
            fragments.append(" ")
        else:
            fragments.append(_text_content(child, exclude_nested_tables=exclude_nested_tables))
    return " ".join(fragments)


def _normalize_whitespace(text: str) -> str:
    return " ".join(text.split())


def _block_kind(tag: str) -> BlockKind:
    if tag.startswith("h") and len(tag) == 2 and tag[1].isdigit():
        return BlockKind.HEADING
    if tag == "li":
        return BlockKind.LIST_ITEM
    return BlockKind.PARAGRAPH


def _positive_span(raw: str | None) -> int:
    if raw is None:
        return 1
    try:
        parsed = int(raw)
    except ValueError:
        return 1
    return parsed if parsed > 0 else 1
