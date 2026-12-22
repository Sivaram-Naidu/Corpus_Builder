"""CSV extraction with pandas, read in chunks (streaming). Delimiter and
encoding are detected; malformed rows are skipped and reported, not fatal."""

from __future__ import annotations

import csv
from collections.abc import Iterator
from pathlib import Path

import pandas as pd

from app.core.exceptions import ExtractionError
from app.services.extraction.base import BaseExtractor, ExtractedUnit
from app.services.extraction.records import cell_to_str, tabular_units
from app.utils.text import detect_encoding

SAMPLE_BYTES = 64 * 1024
CHUNK_ROWS = 5000


class CsvExtractor(BaseExtractor):
    name = "pandas-csv"
    version = "1.0.0"
    formats = ("csv",)

    def extract(self, path: Path) -> Iterator[ExtractedUnit]:
        with open(path, "rb") as fh:
            sample = fh.read(SAMPLE_BYTES)
        encoding = detect_encoding(sample)
        text_sample = sample.decode(encoding, errors="replace")
        try:
            delimiter = csv.Sniffer().sniff(text_sample[:20_000], delimiters=",;\t|").delimiter
        except csv.Error:
            delimiter = ","

        bad_lines: list[int] = []

        def on_bad_line(fields: list[str]) -> None:
            bad_lines.append(len(fields))
            return None

        try:
            reader = pd.read_csv(
                path,
                sep=delimiter,
                dtype=str,
                keep_default_na=False,
                encoding=encoding,
                encoding_errors="replace",
                chunksize=CHUNK_ROWS,
                engine="python",
                on_bad_lines=on_bad_line,
                skip_blank_lines=True,
            )
            chunks = iter(reader)
            first = next(chunks, None)
        except pd.errors.EmptyDataError as exc:
            raise ExtractionError("CSV file is empty.") from exc
        except (pd.errors.ParserError, UnicodeDecodeError, csv.Error) as exc:
            raise ExtractionError(f"Malformed CSV: {exc}") from exc

        if first is None:
            raise ExtractionError("CSV file has a header but no data rows.")
        header = [str(c) for c in first.columns]

        def rows() -> Iterator[tuple[int, list[str]]]:
            row_number = 0
            try:
                for chunk in _chain(first, chunks):
                    for values in chunk.itertuples(index=False, name=None):
                        row_number += 1
                        yield row_number, [cell_to_str(v) for v in values]
            except pd.errors.ParserError as exc:
                raise ExtractionError(f"Malformed CSV after row {row_number}: {exc}") from exc

        base_meta = {"delimiter": delimiter, "encoding": encoding}
        yield from tabular_units(header, rows(), self.options, base_meta)

        if bad_lines:
            self.warn(f"Skipped {len(bad_lines)} malformed row(s) with an unexpected number of fields.")


def _chain(first: pd.DataFrame, rest: Iterator[pd.DataFrame]) -> Iterator[pd.DataFrame]:
    yield first
    yield from rest
