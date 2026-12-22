from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pytest

from app.core.config import Settings
from app.core.exceptions import FileRejected, StorageError
from app.services.ingestion.validator import sniff_file, validate_declared_mime, validate_extension
from app.services.storage.local import LocalStorage
from app.utils.filenames import sanitize_display_filename


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(data_dir=tmp_path)


def test_extension_allow_list() -> None:
    assert validate_extension("Report.PDF") == (".pdf", "pdf")
    assert validate_extension("notes.markdown") == (".markdown", "markdown")
    for bad in ("malware.exe", "archive.zip", "noext", "old.doc"):
        with pytest.raises(FileRejected):
            validate_extension(bad)


def test_declared_mime() -> None:
    validate_declared_mime("csv", "application/vnd.ms-excel")
    validate_declared_mime("pdf", "application/octet-stream")
    validate_declared_mime("json", "application/json; charset=utf-8")
    with pytest.raises(FileRejected):
        validate_declared_mime("pdf", "application/x-msdownload")


def test_filename_sanitisation() -> None:
    assert sanitize_display_filename("../../etc/passwd.txt") == "passwd.txt"
    assert sanitize_display_filename("C:\\Users\\x\\doc.pdf") == "doc.pdf"
    assert sanitize_display_filename("bad\x00name.txt") == "badname.txt"
    with pytest.raises(FileRejected):
        sanitize_display_filename("..")
    assert len(sanitize_display_filename("a" * 400 + ".txt")) == 255


def test_sniff_rejects_disguised_binary(tmp_path: Path, settings: Settings) -> None:
    exe = tmp_path / "x.txt"
    exe.write_bytes(b"MZ\x90\x00" + b"\x00" * 100)
    with pytest.raises(FileRejected):
        sniff_file(exe, "txt", settings)
    png = tmp_path / "y.md"
    png.write_bytes(b"\x89PNG\r\n\x1a\n")
    with pytest.raises(FileRejected, match="PNG"):
        sniff_file(png, "markdown", settings)


def test_sniff_empty_and_fake_pdf(tmp_path: Path, settings: Settings) -> None:
    empty = tmp_path / "e.txt"
    empty.write_bytes(b"")
    with pytest.raises(FileRejected, match="empty"):
        sniff_file(empty, "txt", settings)
    fake = tmp_path / "f.pdf"
    fake.write_text("hello", encoding="utf-8")
    with pytest.raises(FileRejected, match="PDF"):
        sniff_file(fake, "pdf", settings)


def test_sniff_utf16_text_is_accepted(tmp_path: Path, settings: Settings) -> None:
    path = tmp_path / "u.txt"
    path.write_bytes("hello world".encode("utf-16"))
    assert sniff_file(path, "txt", settings).encoding == "utf-16"


def _zip_bytes(members: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return buffer.getvalue()


def test_sniff_ooxml(tmp_path: Path, settings: Settings) -> None:
    not_docx = tmp_path / "a.docx"
    not_docx.write_bytes(_zip_bytes({"hello.txt": b"hi"}))
    with pytest.raises(FileRejected, match="word/document.xml"):
        sniff_file(not_docx, "docx", settings)

    legacy = tmp_path / "b.docx"
    legacy.write_bytes(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 100)
    with pytest.raises(FileRejected, match="password-protected|legacy"):
        sniff_file(legacy, "docx", settings)


def test_zip_bomb_guard(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path, max_zip_compression_ratio=50)
    bomb = tmp_path / "bomb.xlsx"
    bomb.write_bytes(_zip_bytes({"xl/workbook.xml": b"<x/>", "xl/big.xml": b"\x00" * (20 * 1024**2)}))
    with pytest.raises(FileRejected, match="zip bomb"):
        sniff_file(bomb, "xlsx", settings)


def test_storage_blocks_traversal_and_overwrite(tmp_path: Path) -> None:
    storage = LocalStorage(tmp_path / "store")
    for key in ("../escape.txt", "/abs/path", "a/../../b", "a\\b", "", "a//b"):
        with pytest.raises(StorageError):
            storage.exists(key)

    src = tmp_path / "src.txt"
    src.write_text("data", encoding="utf-8")
    storage.put_file("projects/p/raw/f.txt", src, read_only=True)
    again = tmp_path / "again.txt"
    again.write_text("other", encoding="utf-8")
    with pytest.raises(StorageError, match="overwrite"):
        storage.put_file("projects/p/raw/f.txt", again)


def test_atomic_write_discards_on_error(tmp_path: Path) -> None:
    storage = LocalStorage(tmp_path / "store")
    with storage.open_write("out/a.jsonl") as fh:
        fh.write(b"v1")
    with pytest.raises(RuntimeError):
        with storage.open_write("out/a.jsonl") as fh:
            fh.write(b"partial")
            raise RuntimeError("boom")
    with storage.open_read("out/a.jsonl") as fh:
        assert fh.read() == b"v1"
    assert list(storage.iter_keys("out")) == ["out/a.jsonl"]
