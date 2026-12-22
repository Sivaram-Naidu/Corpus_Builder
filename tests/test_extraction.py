from __future__ import annotations

from pathlib import Path

import pytest

from app.core.exceptions import ExtractionError
from app.schemas.pipeline import ExtractionOptions
from app.services.extraction import ExtractedUnit, get_extractor
from app.services.extraction.html_extractor import HtmlExtractor
from app.utils.ids import make_document_id
from app.utils.text import split_long_text
from tests import samples


def run(fmt: str, path: Path, **options: object) -> tuple[list[ExtractedUnit], list[str]]:
    extractor = get_extractor(fmt, ExtractionOptions(**options))  # type: ignore[arg-type]
    units = list(extractor.extract(path))
    return units, extractor.warnings


def test_pdf_extracts_pages_with_offsets(sample_dir: Path) -> None:
    units, _ = run("pdf", sample_dir / "sample.pdf")
    assert len(units) == 1
    unit = units[0]
    assert samples.PDF_PAGE_1 in unit.content and samples.PDF_PAGE_2 in unit.content
    meta = unit.metadata
    assert meta["page_count"] == 2 and meta["page_start"] == 1 and meta["page_end"] == 2
    page2 = meta["pages"][1]
    assert unit.content[page2["start"] : page2["end"]] == samples.PDF_PAGE_2
    assert meta["title"] == "Sample PDF"


def test_pdf_splits_by_page_without_truncation(tmp_path: Path) -> None:
    import pymupdf

    doc = pymupdf.open()
    body = "word " * 2500  # ~12.5k chars/page over several lines
    for _ in range(3):
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(36, 36, 576, 806), body, fontsize=4)
    doc.save(tmp_path / "long.pdf")
    units, _ = run("pdf", tmp_path / "long.pdf", max_document_chars=10_000)
    assert len(units) == 3
    assert [u.metadata["page_start"] for u in units] == [1, 2, 3]


def test_corrupted_pdf_raises(tmp_path: Path) -> None:
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"%PDF-1.7\n this is not really a pdf")
    with pytest.raises(ExtractionError):
        run("pdf", bad)


def test_docx_preserves_structure(sample_dir: Path) -> None:
    units, _ = run("docx", sample_dir / "sample.docx")
    content = units[0].content
    assert "# Introduction" in content
    assert "## Details" in content
    assert "- First bullet item" in content
    assert "| Service | Type |" in content and "| S3 | Storage |" in content
    assert "```\naws s3 ls s3://my-bucket\n```" in content
    # Document order is preserved.
    assert content.index("Introduction") < content.index("| Service") < content.index("Closing")
    assert units[0].title == "Sample DOCX"
    assert units[0].metadata["table_count"] == 1


def test_corrupted_docx_raises(tmp_path: Path) -> None:
    bad = tmp_path / "bad.docx"
    bad.write_bytes(b"PK\x03\x04garbage")
    with pytest.raises(ExtractionError):
        run("docx", bad)


def test_text_and_encoding(tmp_path: Path) -> None:
    path = tmp_path / "latin.txt"
    path.write_bytes("Café au lait and crème brûlée are classic French treats.".encode("cp1252"))
    units, _ = run("txt", path)
    assert "Café au lait" in units[0].content


def test_text_splits_large_files_without_loss(tmp_path: Path) -> None:
    paragraphs = [f"Paragraph {i} " + "lorem ipsum " * 200 for i in range(40)]
    original = "\n\n".join(paragraphs) + "\n"
    path = tmp_path / "big.txt"
    path.write_bytes(original.encode("utf-8"))
    units, _ = run("txt", path, max_document_chars=20_000)
    assert len(units) > 1
    assert "".join(u.content for u in units) == original
    assert units[1].metadata["line_start"] == units[0].metadata["line_end"] + 1


def test_markdown_front_matter_and_headings(sample_dir: Path) -> None:
    units, _ = run("markdown", sample_dir / "sample.md")
    unit = units[0]
    assert "tags: [s3]" in unit.metadata["front_matter"]
    assert not unit.content.startswith("---")
    levels = [(h["level"], h["text"]) for h in unit.metadata["headings"]]
    assert levels == [(1, "S3 Notes"), (2, "Pricing")]  # '# not a heading' is inside a code fence
    assert unit.title == "S3 Notes"
    assert unit.metadata["line_start"] == 5


def test_markdown_without_front_matter_keeps_first_line(tmp_path: Path) -> None:
    path = tmp_path / "plain.md"
    path.write_text("# Title\n\nBody\n", encoding="utf-8")
    units, _ = run("markdown", path)
    assert units[0].content.startswith("# Title")
    assert units[0].metadata["line_start"] == 1


def test_csv_rows_mode_with_text_column(sample_dir: Path) -> None:
    units, _ = run("csv", sample_dir / "sample.csv")
    assert [u.content for u in units] == ["S3 is object storage.", "Objects are stored redundantly."]
    assert units[0].metadata["record"] == {"id": "1", "title": "Intro", "text": "S3 is object storage."}
    assert units[0].title == "Intro"
    assert units[1].metadata["row_number"] == 2


def test_csv_table_mode_detects_delimiter(sample_dir: Path) -> None:
    units, _ = run("csv", sample_dir / "table.csv")
    assert len(units) == 1
    assert units[0].metadata["delimiter"] == ";"
    assert "| service | category |" in units[0].content
    assert "| EC2 | Compute |" in units[0].content


def test_csv_missing_explicit_column(sample_dir: Path) -> None:
    with pytest.raises(ExtractionError, match="not found"):
        run("csv", sample_dir / "sample.csv", text_column="nope")


def test_xlsx_sheets(sample_dir: Path) -> None:
    units, _ = run("xlsx", sample_dir / "sample.xlsx")
    by_sheet = {u.metadata["sheet"]: u for u in units}
    assert "| S3 | Storage | 2006 |" in by_sheet["Services"].content
    assert by_sheet["Notes"].content == "S3 is designed for eleven nines of durability."
    assert by_sheet["Notes"].title == "Durability"


def test_json_records(sample_dir: Path) -> None:
    units, _ = run("json", sample_dir / "sample.json")
    assert [u.content for u in units] == ["First record about S3.", "Second record."]
    assert units[0].metadata["json_path"] == "$.data"
    assert units[0].metadata["record"]["label"] == "a"


def test_invalid_json_raises_with_position(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text('{"a": 1,,}', encoding="utf-8")
    with pytest.raises(ExtractionError, match="line 1"):
        run("json", path)


def test_jsonl_skips_bad_lines_with_warning(sample_dir: Path) -> None:
    units, warnings = run("jsonl", sample_dir / "sample.jsonl")
    assert len(units) == 2
    assert any("line 3" in w for w in warnings)


def test_html_structure_and_boilerplate(sample_dir: Path) -> None:
    units, _ = run("html", sample_dir / "sample.html")
    content = units[0].content
    assert content.startswith("# Getting started with S3")
    assert "Amazon S3 is an object storage service." in content
    assert "- Buckets\n- Objects\n  - Keys" in content
    assert "```bash\naws s3 mb s3://example\naws s3 ls\n```" in content
    assert "| Class | Use |" in content
    assert "$E = mc^2$" in content
    for junk in ("tracking", "color:red", "Home", "ACME Docs", "Copyright"):
        assert junk not in content
    assert units[0].metadata["title"] == "S3 Guide"
    assert units[0].metadata["declared_language"] == "en"


def test_html_keep_boilerplate_option(sample_dir: Path) -> None:
    extractor = HtmlExtractor(ExtractionOptions(html_remove_boilerplate=False))
    content = next(iter(extractor.extract(sample_dir / "sample.html"))).content
    assert "Copyright ACME" in content
    assert "tracking" not in content  # scripts are always removed


def test_split_long_text_is_lossless_and_respects_code_fences() -> None:
    text = "\n\n".join(["a" * 50] * 5 + ["```\ncode\n\nmore code\n```"] + ["b" * 50] * 5)
    parts = list(split_long_text(text, 120))
    assert "\n\n".join(parts) == text
    for part in parts:
        assert part.count("```") % 2 == 0


def test_document_ids_are_deterministic() -> None:
    assert make_document_id("f1", "pymupdf", 0) == make_document_id("f1", "pymupdf", 0)
    assert make_document_id("f1", "pymupdf", 0) != make_document_id("f1", "pymupdf", 1)
