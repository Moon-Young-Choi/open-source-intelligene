from __future__ import annotations

import io
import zipfile

import pytest

from open_source_intelligene.document import (
    BlockKind,
    DartDocumentNormalizer,
    DocumentNormalizationError,
)


def _zip_bytes(files: dict[str, bytes]) -> bytes:
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w") as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    return output.getvalue()


def test_normalizer_preserves_native_table_coordinates_and_dom_provenance() -> None:
    document = """<html><body>
      <h1>주요 사항</h1>
      <p>첫 문장 <b>중요</b></p>
      <table><caption>요약</caption>
        <tr><th>항목</th><th>값</th></tr>
        <tr><td rowspan='2'>매출</td><td>100</td></tr>
        <tr><td>120</td></tr>
      </table>
    </body></html>""".encode()
    bundle = DartDocumentNormalizer().normalize(
        rcept_no="20240102000001", archive_bytes=_zip_bytes({"main.xml": document})
    )

    assert bundle.entries[0].parser == "xml_strict"
    assert bundle.entries[0].parse_status == "parsed"
    assert any(block.kind is BlockKind.HEADING and block.text == "주요 사항" for block in bundle.blocks)
    assert any(block.kind is BlockKind.PARAGRAPH and block.text == "첫 문장 중요" for block in bundle.blocks)

    table_cells = [block for block in bundle.blocks if block.kind is BlockKind.TABLE_CELL]
    assert len(table_cells) == 5
    revenue = next(block for block in table_cells if block.text == "매출")
    assert (revenue.row_index, revenue.column_index, revenue.rowspan, revenue.colspan) == (1, 0, 2, 1)
    second_value = next(block for block in table_cells if block.text == "120")
    assert (second_value.row_index, second_value.column_index) == (2, 1)
    assert all(block.dom_path.startswith("/html[1]") for block in bundle.blocks)


def test_normalizer_decodes_legacy_korean_html_and_inventories_binary_members() -> None:
    legacy = "<html><body><p>한글 공시</p></body></html>".encode("cp949")
    bundle = DartDocumentNormalizer().normalize(
        rcept_no="20240102000001",
        archive_bytes=_zip_bytes({"legacy.html": legacy, "chart.png": b"not-a-text-document"}),
    )

    legacy_entry = bundle.entries[0]
    binary_entry = bundle.entries[1]
    assert legacy_entry.detected_encoding == "cp949"
    assert any(block.text == "한글 공시" for block in bundle.blocks)
    assert not binary_entry.parsed_as_text
    assert binary_entry.parse_status == "skipped"


def test_normalizer_keeps_nested_tables_separate_without_copying_inner_text_to_outer_cell() -> None:
    document = b"""<html><body><table><tr><td>outer-before
    <table><tr><td>inner-value</td></tr></table>
    outer-after</td></tr></table></body></html>"""
    bundle = DartDocumentNormalizer().normalize(
        rcept_no="20240102000001", archive_bytes=_zip_bytes({"nested.xml": document})
    )

    cells = [block for block in bundle.blocks if block.kind is BlockKind.TABLE_CELL]
    outer = next(block for block in cells if block.parent_table_id is None)
    inner = next(block for block in cells if block.parent_table_id is not None)
    assert outer.text == "outer-before outer-after"
    assert inner.text == "inner-value"
    assert inner.parent_table_id == outer.table_id


def test_normalizer_preserves_empty_source_cells_and_recovers_malformed_html() -> None:
    malformed = b"<html><body><p>broken <b>html</p><table><tr><td></td><td>present</td></tr>"
    bundle = DartDocumentNormalizer().normalize(
        rcept_no="20240102000001", archive_bytes=_zip_bytes({"legacy.html": malformed})
    )

    assert bundle.entries[0].parser == "html_recovery_stdlib"
    assert bundle.entries[0].parse_status == "recovered"
    assert any(block.text == "broken html" for block in bundle.blocks)
    cells = [block for block in bundle.blocks if block.kind is BlockKind.TABLE_CELL]
    assert [(cell.column_index, cell.text) for cell in cells] == [(0, ""), (1, "present")]


def test_normalizer_inventories_xbrl_without_feeding_it_to_the_document_encoder() -> None:
    xbrl = b"<xbrl><amount>100</amount></xbrl>"
    bundle = DartDocumentNormalizer().normalize(
        rcept_no="20240102000001", archive_bytes=_zip_bytes({"financial.xml": xbrl})
    )

    assert bundle.entries[0].markup_kind == "xbrl"
    assert bundle.entries[0].parse_status == "skipped_xbrl"
    assert bundle.blocks == ()


def test_normalizer_rejects_path_traversal_and_entity_declarations() -> None:
    normalizer = DartDocumentNormalizer()
    with pytest.raises(DocumentNormalizationError, match="unsafe entry path"):
        normalizer.normalize(
            rcept_no="20240102000001", archive_bytes=_zip_bytes({"../escape.xml": b"<doc />"})
        )

    dangerous = b"<!DOCTYPE doc [<!ENTITY expansion 'boom'>]><doc>&expansion;</doc>"
    with pytest.raises(DocumentNormalizationError, match="Entity declarations"):
        normalizer.normalize(
            rcept_no="20240102000001", archive_bytes=_zip_bytes({"entity.xml": dangerous})
        )
