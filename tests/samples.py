"""Generates small sample documents of every supported format for tests."""

from __future__ import annotations

import json
from pathlib import Path

import pymupdf
from docx import Document
from docx.shared import Pt
from openpyxl import Workbook

PDF_PAGE_1 = "CorpusForge PDF test document. Amazon S3 is an object storage service."
PDF_PAGE_2 = "Second page talks about durability and availability of stored objects."


def make_pdf(path: Path) -> Path:
    doc = pymupdf.open()
    for text in (PDF_PAGE_1, PDF_PAGE_2):
        page = doc.new_page()
        page.insert_text((72, 72), text, fontsize=11)
    doc.set_metadata({"title": "Sample PDF", "author": "Tests"})
    doc.save(path)
    doc.close()
    return path


def make_docx(path: Path) -> Path:
    doc = Document()
    doc.core_properties.title = "Sample DOCX"
    doc.add_heading("Introduction", level=1)
    doc.add_paragraph("Amazon S3 stores objects inside buckets.")
    doc.add_heading("Details", level=2)
    doc.add_paragraph("First bullet item", style="List Bullet")
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Service"
    table.cell(0, 1).text = "Type"
    table.cell(1, 0).text = "S3"
    table.cell(1, 1).text = "Storage"
    code = doc.add_paragraph()
    run = code.add_run("aws s3 ls s3://my-bucket")
    run.font.name = "Consolas"
    run.font.size = Pt(9)
    doc.add_paragraph("Closing paragraph.")
    doc.save(path)
    return path


def make_xlsx(path: Path) -> Path:
    wb = Workbook()
    ws = wb.active
    ws.title = "Services"
    ws.append(["service", "category", "launched"])
    ws.append(["S3", "Storage", 2006])
    ws.append(["EC2", "Compute", 2006])
    ws2 = wb.create_sheet("Notes")
    ws2.append(["title", "text"])
    ws2.append(["Durability", "S3 is designed for eleven nines of durability."])
    wb.save(path)
    return path


HTML = """<!doctype html>
<html lang="en"><head><title>S3 Guide</title><style>body{color:red}</style>
<script>console.log('tracking')</script></head>
<body>
<nav><a href="/">Home</a> | <a href="/docs">Docs</a></nav>
<header><div class="logo">ACME Docs</div></header>
<main>
  <h1>Getting started with S3</h1>
  <p>Amazon   S3 is an <b>object storage</b> service.</p>
  <ul><li>Buckets</li><li>Objects<ul><li>Keys</li></ul></li></ul>
  <pre><code class="language-bash">aws s3 mb s3://example
aws s3 ls</code></pre>
  <table><tr><th>Class</th><th>Use</th></tr><tr><td>Standard</td><td>Frequent access</td></tr></table>
  <p>Energy: <script type="math/tex">E = mc^2</script></p>
</main>
<footer>Copyright ACME</footer>
</body></html>
"""

MARKDOWN = """---
title: Notes
tags: [s3]
---
# S3 Notes

Some intro text about storage.

```python
# not a heading
print("hello")
```

## Pricing

Pay for what you use.
"""

CSV_TEXT = "id,title,text\n1,Intro,S3 is object storage.\n2,Durability,Objects are stored redundantly.\n"
CSV_TABLE = "service;category\nS3;Storage\nEC2;Compute\n"


def build_all(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    make_pdf(directory / "sample.pdf")
    make_docx(directory / "sample.docx")
    make_xlsx(directory / "sample.xlsx")
    (directory / "sample.html").write_text(HTML, encoding="utf-8")
    (directory / "sample.md").write_text(MARKDOWN, encoding="utf-8")
    (directory / "sample.txt").write_text("Plain text line one.\n\nSecond paragraph with café.\n", encoding="utf-8")
    (directory / "sample.csv").write_text(CSV_TEXT, encoding="utf-8")
    (directory / "table.csv").write_text(CSV_TABLE, encoding="utf-8")
    records = [{"text": "First record about S3.", "label": "a"}, {"text": "Second record.", "label": "b"}]
    (directory / "sample.json").write_text(json.dumps({"data": records}), encoding="utf-8")
    (directory / "sample.jsonl").write_text(
        "\n".join(json.dumps(r) for r in records) + "\n{broken json\n", encoding="utf-8"
    )
    return directory
