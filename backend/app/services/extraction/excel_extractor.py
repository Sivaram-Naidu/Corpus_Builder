"""XLSX extraction. Uses openpyxl in read-only (streaming) mode, which is the
engine pandas itself uses for .xlsx, so large workbooks are never fully loaded."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from openpyxl import load_workbook

from app.core.exceptions import ExtractionError
from app.services.extraction.base import BaseExtractor, ExtractedUnit
from app.services.extraction.records import cell_to_str, tabular_units


class ExcelExtractor(BaseExtractor):
    name = "openpyxl"
    version = "1.0.0"
    formats = ("xlsx",)

    def extract(self, path: Path) -> Iterator[ExtractedUnit]:
        try:
            workbook = load_workbook(path, read_only=True, data_only=True)
        except Exception as exc:
            raise ExtractionError(
                f"Could not open XLSX; the file appears to be corrupted ({type(exc).__name__}: {exc})."
            ) from exc

        try:
            sheet_count = len(workbook.worksheets)
            for sheet_index, sheet in enumerate(workbook.worksheets):
                rows = sheet.iter_rows(values_only=True)
                header: list[str] | None = None
                header_row = 0
                for number, values in enumerate(rows, start=1):
                    cells = _trim([cell_to_str(v) for v in values])
                    if any(c.strip() for c in cells):
                        header, header_row = cells, number
                        break
                if header is None:
                    continue  # empty sheet

                def data_rows(
                    rows_iter: Iterator[tuple[object, ...]] = rows, start: int = header_row + 1
                ) -> Iterator[tuple[int, list[str]]]:
                    for number, values in enumerate(rows_iter, start=start):
                        yield number, _trim([cell_to_str(v) for v in values])

                base_meta = {
                    "sheet": sheet.title,
                    "sheet_index": sheet_index,
                    "sheet_count": sheet_count,
                    "sheet_state": sheet.sheet_state,
                    "header_row": header_row,
                }
                yield from tabular_units(header, data_rows(), self.options, base_meta, title_prefix=sheet.title)
        finally:
            workbook.close()


def _trim(cells: list[str]) -> list[str]:
    end = len(cells)
    while end and not cells[end - 1].strip():
        end -= 1
    return cells[:end]
