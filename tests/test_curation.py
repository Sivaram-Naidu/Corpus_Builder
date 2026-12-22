"""Phase 2 curation tests: cleaning -> deduplication -> filtering.

* Cleaning and the native engine run everywhere.
* `dpk` tests run the real IBM Data Prep Kit engine and are skipped unless
  backend/engines/dpk is installed (python scripts/setup_engine.py dpk --prefetch-models).
  They include the acceptance demo in corpusforge_workflow_demo.md.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest

from app.core.config import get_settings
from app.integrations import dpk_adapter as dpk_mod
from app.integrations.dpk_adapter import DpkAdapter
from app.schemas.curation import CleaningOptions, CurationRequest, FilterOptions
from app.services.cleaning import clean_text
from app.services.curation.rules import build_rules
from app.services.curation.runner import normalized_hash
from tests.conftest import REAL_ENGINES_DIR

REAL_DPK = (REAL_ENGINES_DIR / "dpk" / ".venv").exists() and (
    REAL_ENGINES_DIR / "dpk" / "models" / "lid.176.ftz"
).is_file()
dpk_only = pytest.mark.skipif(not REAL_DPK, reason="IBM Data Prep Kit engine not installed")

# The acceptance demo (corpusforge_workflow_demo.md).
AWS_S3 = """AWS S3

Amazon S3 is an object storage service.
It allows users to store and retrieve data using buckets and objects.

Home | AWS | Products
Cookie Policy
"""
AWS_S3_DUPLICATE = """Amazon S3 is an object storage service.
It allows users to store and retrieve data using buckets and objects.
"""
AWS_EC2 = """AWS EC2

Amazon Elastic Compute Cloud (EC2) provides resizable compute capacity
in the cloud. Users can launch virtual servers called instances.

Footer: Privacy | Terms | Contact
"""
S3_CLEAN = ("AWS S3\n\nAmazon S3 is an object storage service.\n"
            "It allows users to store and retrieve data using buckets and objects.")
EC2_CLEAN = ("AWS EC2\n\nAmazon Elastic Compute Cloud (EC2) provides resizable compute capacity\n"
             "in the cloud. Users can launch virtual servers called instances.")


# --------------------------------------------------------------------------- #
# Cleaning
# --------------------------------------------------------------------------- #

def test_demo_cleaning_removes_navigation_and_footer() -> None:
    s3 = clean_text(AWS_S3, CleaningOptions())
    assert s3.text == S3_CLEAN
    assert s3.removed_by_rule == {"navigation": 1, "boilerplate_phrase": 1}
    assert s3.removed_samples == ["Home | AWS | Products", "Cookie Policy"]
    assert clean_text(AWS_EC2, CleaningOptions()).text == EC2_CLEAN


def test_cleaning_keeps_technical_content() -> None:
    text = (
        "Run this:\n```bash\ncat a  |  grep b | wc -l\n\n\n\necho done\n```\n"
        "cat logs.txt | grep ERROR | wc -l\n"
        "| Service | Type |\n| --- | --- |\n| Home | Products |\n"
        "## Privacy Policy\n"
        "The privacy policy of a bucket controls access.\n"
        "    aligned   = 1  # indented code keeps spacing\n"
        "Read | Write | Execute permissions apply."
    )
    result = clean_text(text, CleaningOptions())
    assert result.text == text  # nothing here is boilerplate
    assert result.lines_removed == 0


def test_cleaning_fixes_unicode_whitespace_and_page_furniture() -> None:
    text = "  Caf\u00c3\u00a9   menu\u200b\x07\n\n\n\nPage 3 of 10\n\u00a9 2024 Example Corp. All rights reserved.\nEnd  "
    result = clean_text(text, CleaningOptions())
    assert result.text == "  Caf\u00e9 menu\n\nEnd"  # leading indentation is kept (may be markdown/code)
    assert result.removed_by_rule == {"page_number": 1, "boilerplate_phrase": 1}


def test_cleaning_options_can_be_turned_off_and_custom_patterns_apply() -> None:
    off = CleaningOptions(remove_boilerplate=False, normalize_whitespace=False)
    assert "Cookie Policy" in clean_text(AWS_S3, off).text
    custom = CleaningOptions(custom_patterns=[r"amazon s3 is .*"])
    result = clean_text(AWS_S3, custom)
    assert "object storage" not in result.text and result.removed_by_rule["custom_pattern"] == 1


def test_invalid_custom_pattern_is_rejected() -> None:
    with pytest.raises(ValueError, match="Invalid regular expression"):
        CleaningOptions(custom_patterns=["(unclosed"])


# --------------------------------------------------------------------------- #
# Rules and hashing
# --------------------------------------------------------------------------- #

def test_rules_build_sql_and_native_checks() -> None:
    rules = {r.id: r for r in build_rules(FilterOptions(languages=["en", "pt-BR"], min_language_score=0.5))}
    assert rules["min_words"].sql == "docq_total_words >= 5" and rules["min_words"].native
    assert rules["language"].sql == "lang IN ('en', 'pt-BR')"
    assert rules["symbol_ratio"].native is None  # DPK-only
    assert rules["extraction_damage"].cleaning
    with pytest.raises(ValueError):
        FilterOptions(languages=["en'); DROP TABLE x; --"])


def test_native_hash_matches_dpk_normalisation() -> None:
    assert normalized_hash("Hello, World!\nOK") == normalized_hash("hello world ok")
    assert normalized_hash("a b") != normalized_hash("a c")


# --------------------------------------------------------------------------- #
# Native engine through the API (DPK not installed in the test env)
# --------------------------------------------------------------------------- #

def _project_with_texts(client: Any, texts: dict[str, str], name: str = "Curation") -> str:
    pid = client.post("/api/projects", json={"name": name, "training_objective": "cpt"}).json()["id"]
    files = [("files", (fname, body.encode("utf-8"), "text/plain")) for fname, body in texts.items()]
    upload = client.post(f"/api/projects/{pid}/upload", files=files).json()
    assert len(upload["accepted"]) == len(texts), upload
    job = client.post(f"/api/projects/{pid}/process", json={}).json()
    assert job["status"] == "completed", job
    return pid


def _docs_by_file(client: Any, pid: str, **params: Any) -> dict[str, dict[str, Any]]:
    items = client.get(f"/api/projects/{pid}/documents", params={"limit": 100, **params}).json()["items"]
    return {d["source_file"]: d for d in items}


def test_curate_requires_extracted_documents(client: Any) -> None:
    pid = client.post("/api/projects", json={"name": "empty", "training_objective": "cpt"}).json()["id"]
    response = client.post(f"/api/projects/{pid}/curate", json={})
    assert response.status_code == 422 and "extraction" in response.json()["detail"]


def test_explicit_dpk_without_install_is_rejected(client: Any) -> None:
    pid = _project_with_texts(client, {"a.txt": AWS_S3})
    response = client.post(f"/api/projects/{pid}/curate", json={"engine": "dpk"})
    assert response.status_code == 422 and "setup_engine.py dpk" in response.json()["detail"]


def test_native_curation_end_to_end(client: Any) -> None:
    pid = _project_with_texts(client, {
        "aws_s3.txt": AWS_S3,
        "aws_s3_duplicate.txt": AWS_S3_DUPLICATE,
        "aws_ec2.txt": AWS_EC2,
        "aws_ec2_copy.txt": AWS_EC2.replace("compute capacity\nin", "COMPUTE capacity in"),
        "short.txt": "Just two",
    })
    job = client.post(f"/api/projects/{pid}/curate", json={}).json()
    assert job["status"] == "completed", job
    assert job["config"]["engine"] == "native"  # auto resolved & recorded
    skipped = {s["id"] for s in job["config"]["skipped"]}
    assert {"fuzzy_dedup", "symbol_ratio", "repeated_lines"} <= skipped
    stages = {s["name"]: s for s in job["stages"]}
    assert stages["cleaning"]["stats"]["lines_removed"] == 4  # s3: nav + cookie; ec2 + copy: footer
    assert stages["deduplication"]["stats"]["exact_duplicates"] == 1
    assert stages["filtering"]["stats"]["rejected_by_rule"] == {"min_words": 1}

    docs = _docs_by_file(client, pid)
    assert docs["aws_ec2_copy.txt"]["curation"]["status"] == "duplicate"
    assert docs["aws_ec2_copy.txt"]["curation"]["duplicate_of"] == docs["aws_ec2.txt"]["id"]
    assert docs["aws_ec2_copy.txt"]["curation"]["dedup_method"] == "exact"
    # Not an exact duplicate (the original has the "AWS S3" title): only fuzzy dedup catches it.
    assert docs["aws_s3_duplicate.txt"]["curation"]["status"] == "kept"
    short = docs["short.txt"]["curation"]
    assert short["status"] == "rejected" and short["reasons"] == ["min_words"]
    assert short["reason_labels"] == ["Fewer than 5 words"]

    detail = client.get(f"/api/documents/{docs['aws_s3.txt']['id']}").json()
    assert detail["cleaned_content"] == S3_CLEAN
    assert "Cookie Policy" in detail["content"]  # the extracted original is untouched
    assert detail["curation_details"]["removed_samples"] == ["Home | AWS | Products", "Cookie Policy"]

    summary = client.get(f"/api/projects/{pid}/curation").json()
    assert summary["curated"] and summary["engine"] == "native"
    assert (summary["kept"], summary["duplicates"], summary["rejected"]) == (3, 1, 1)
    assert summary["rejected_by_rule"] == [{"id": "min_words", "label": "Fewer than 5 words", "count": 1}]
    assert summary["not_curated"] == 0

    kept = _docs_by_file(client, pid, curation="kept")
    assert set(kept) == {"aws_s3.txt", "aws_s3_duplicate.txt", "aws_ec2.txt"}

    # Re-curating with other options replaces the previous verdicts and artifact.
    job2 = client.post(f"/api/projects/{pid}/curate", json={"dedup": {"exact": False}, "filtering": {"min_words": None}}).json()
    assert job2["status"] == "completed", job2
    summary = client.get(f"/api/projects/{pid}/curation").json()
    assert (summary["kept"], summary["duplicates"], summary["rejected"], summary["job_id"]) == (5, 0, 0, job2["id"])
    curated_dir = get_settings().storage_root / "projects" / pid / "curated"
    assert [p.name for p in curated_dir.iterdir()] == [f"{job2['id']}.jsonl"]

    # Re-extracting files makes their documents "not curated" (verdicts are dropped).
    redo = client.post(f"/api/projects/{pid}/process", json={"reprocess": True}).json()
    assert redo["status"] == "completed", redo
    summary = client.get(f"/api/projects/{pid}/curation").json()
    assert summary["not_curated"] == 5 and summary["curated_documents"] == 0
    assert len(_docs_by_file(client, pid, curation="uncurated")) == 5


def test_document_empty_after_cleaning_is_rejected(client: Any) -> None:
    pid = _project_with_texts(client, {"nav.txt": "Home | About Us | Products | Contact\nCookie Policy\n",
                                       "real.txt": AWS_EC2})
    job = client.post(f"/api/projects/{pid}/curate", json={}).json()
    assert job["status"] == "completed", job
    docs = _docs_by_file(client, pid)
    assert docs["nav.txt"]["curation"]["reasons"] == ["empty_after_cleaning"]
    assert docs["nav.txt"]["curation"]["reason_labels"] == ["Empty after cleaning"]
    assert docs["real.txt"]["curation"]["status"] == "kept"


def test_curation_defaults_in_system_info(client: Any) -> None:
    info = client.get("/api/system/info").json()
    assert info["capabilities"]["dpk"] is False
    assert info["curation_defaults"] == CurationRequest().model_dump(mode="json")


# --------------------------------------------------------------------------- #
# Real IBM Data Prep Kit (opt-in by installation)
# --------------------------------------------------------------------------- #

@pytest.fixture
def real_dpk(monkeypatch: pytest.MonkeyPatch) -> Iterator[DpkAdapter]:
    monkeypatch.setattr(get_settings(), "engines_dir", REAL_ENGINES_DIR)
    dpk_mod.get_dpk_adapter.cache_clear()
    yield dpk_mod.get_dpk_adapter()
    dpk_mod.get_dpk_adapter.cache_clear()


@dpk_only
@pytest.mark.dpk
def test_real_dpk_status(real_dpk: DpkAdapter) -> None:
    status = real_dpk.status(refresh=True)
    assert status.available and status.integrated and status.version == "1.1.8"
    assert all(t["importable"] for t in status.details["transforms"].values())
    assert status.details["langid_model"] and status.details["nltk_data"]


@dpk_only
@pytest.mark.dpk
def test_real_dpk_acceptance_demo(real_dpk: DpkAdapter, client: Any) -> None:
    """corpusforge_workflow_demo.md: 3 files -> 3 extracted -> cleaned ->
    1 duplicate removed -> 2 accepted, with provenance of the duplicate kept."""
    pid = _project_with_texts(client, {
        "aws_s3.txt": AWS_S3, "aws_s3_duplicate.txt": AWS_S3_DUPLICATE, "aws_ec2.txt": AWS_EC2,
    }, name="AWS Corpus Demo")
    job = client.post(f"/api/projects/{pid}/curate", json={}).json()
    assert job["status"] == "completed", job
    assert job["config"]["engine"] == "dpk" and job["config"]["skipped"] == []
    assert job["config"]["engines"]["deduplication"] == "ibm-dpk 1.1.8"
    stages = {s["name"]: s for s in job["stages"]}
    assert stages["cleaning"]["stats"]["lines_removed"] == 3
    assert stages["deduplication"]["stats"] == {
        "documents_before": 3, "exact_duplicates": 0, "near_duplicates": 1, "unique_documents": 2,
        "fuzzy_threshold": 0.8, "framework": "IBM Data Prep Kit",
    }
    assert stages["filtering"]["stats"]["checked"] == 2 and stages["filtering"]["stats"]["accepted"] == 2
    report = job["result"]
    assert (report["documents_in"], report["duplicates_removed"], report["documents_filtered_out"],
            report["documents_kept"]) == (3, 1, 0, 2)

    docs = _docs_by_file(client, pid)
    dup = docs["aws_s3_duplicate.txt"]["curation"]
    assert dup["status"] == "duplicate" and dup["dedup_method"] == "fuzzy"
    assert dup["duplicate_of"] == docs["aws_s3.txt"]["id"]  # provenance kept, not silently lost
    for name, expected in (("aws_s3.txt", S3_CLEAN), ("aws_ec2.txt", EC2_CLEAN)):
        detail = client.get(f"/api/documents/{docs[name]['id']}").json()
        assert detail["curation"]["status"] == "kept" and detail["curation"]["language"] == "en"
        assert detail["cleaned_content"] == expected
        assert detail["curation_details"]["signals"]["docq_total_words"] > 10


@dpk_only
@pytest.mark.dpk
def test_real_dpk_quality_language_and_exact_rules(real_dpk: DpkAdapter, client: Any) -> None:
    pid = _project_with_texts(client, {
        "ec2.txt": AWS_EC2,
        "ec2_copy.txt": AWS_EC2.upper(),
        "french.txt": "Amazon S3 est un service de stockage d'objets. Il permet aux utilisateurs "
                      "de stocker et de récupérer des données dans des compartiments.",
        "junk.txt": "# # # ... ... ... ### ... ... # # #",
        "spam.txt": "Buy now! Buy now! Buy now!\n" * 6,
        "lorem.txt": "Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod tempor.",
    }, name="DPK rules")
    job = client.post(f"/api/projects/{pid}/curate", json={
        "engine": "dpk", "filtering": {"languages": ["en"]},
    }).json()
    assert job["status"] == "completed", job
    docs = {name: d["curation"] for name, d in _docs_by_file(client, pid).items()}
    assert docs["ec2.txt"]["status"] == "kept"
    assert docs["ec2_copy.txt"]["status"] == "duplicate" and docs["ec2_copy.txt"]["dedup_method"] == "exact"
    assert docs["french.txt"]["reasons"] == ["language"] and docs["french.txt"]["language"] == "fr"
    assert "symbol_ratio" in docs["junk.txt"]["reasons"]
    assert "repeated_lines" in docs["spam.txt"]["reasons"]
    assert "lorem_ipsum" in docs["lorem.txt"]["reasons"]
    by_rule = job["stages"][2]["stats"]["rejected_by_rule"]
    assert by_rule["language"] >= 1 and by_rule["lorem_ipsum"] == 1
