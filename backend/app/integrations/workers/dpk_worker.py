"""IBM Data Prep Kit worker. Runs inside the isolated `dpk` environment:

    <engines>/dpk/.venv/Scripts/python.exe -I dpk_worker.py request.json

Standalone on purpose (no `app` imports). Protocol: JSON request file in; one
JSON event per line on stdout; library logs on stderr. CorpusForge hands over
plain JSONL ({"document_id", "contents"} per line, already cleaned) and gets
JSONL back (one verdict per document), so Parquet and DPK column names never
leave this environment.

Steps, all optional, in this order (each runs on the survivors of the previous):
  exact_dedup  - dpk_ededup EdedupTransform (normalised SHA-256)
  fuzzy_dedup  - dpk_fdedup MinHash/LSH: signature -> cluster -> duplicate list
  doc_quality  - dpk_doc_quality (C4/Gopher statistics)          } annotate
  repetition   - dpk_gopher_repetition_annotator                 } only;
  lang_id      - dpk_lang_id (fastText)                          } no removal
  filter       - dpk_filter (DuckDB SQL keep-conditions over the annotations)

Windows workarounds for DPK 1.1.8 (verified, see docs/ARCHITECTURE.md):
  * fdedup serialises folder paths without escaping, so the backslashes that
    os.path.join adds on Windows are read as escape codes (`\\b` in `\\bands`
    becomes a backspace). The orchestrator subclass below rewrites them to `/`.
  * fdedup's cluster step hard-codes the integer id column name
    `int_id_column`, so that exact name is used.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any

os.environ.setdefault("DPK_LOG_LEVEL", "WARNING")  # read when DPK creates its logger

# Library output must never corrupt the event stream on stdout.
_EVENTS = sys.stdout
sys.stdout = sys.stderr

ID = "document_id"
TEXT = "contents"
INT_ID = "int_id_column"  # name required by dpk_fdedup's cluster analysis


def emit(event: str, **payload: Any) -> None:
    _EVENTS.write(json.dumps({"event": event, **payload}, ensure_ascii=False, default=str) + "\n")
    _EVENTS.flush()


def load_table(path: Path) -> Any:
    import pyarrow as pa

    ids: list[str] = []
    texts: list[str] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                ids.append(str(row[ID]))
                texts.append(str(row[TEXT]))
    return pa.table({ID: ids, INT_ID: list(range(len(ids))), TEXT: texts})


def exact_dedup(table: Any) -> tuple[Any, dict[str, str], dict[str, Any]]:
    from data_processing.utils import TransformUtils
    from dpk_ededup.transform_base import EdedupTransform, HashFilter

    transform = EdedupTransform({"doc_column": TEXT, "doc_id_column": ID, "filter": HashFilter({})})
    tables, stats = transform.transform(table)
    out = tables[0]
    removed = {str(r) for r in stats.get("removed_documents", [])}
    # Attribute each removed document to the first kept document with the same
    # hash, using DPK's own normalisation, so provenance is never lost.
    first_by_hash: dict[str, str] = {}
    duplicate_of: dict[str, str] = {}
    for doc_id, text in zip(table[ID].to_pylist(), table[TEXT].to_pylist(), strict=True):
        h = TransformUtils.str_to_hash(TransformUtils.normalize_string(str(text)))
        if doc_id in removed:
            duplicate_of[doc_id] = first_by_hash.get(h, "")
        else:
            first_by_hash.setdefault(h, doc_id)
    return out, duplicate_of, {
        "documents_in": table.num_rows,
        "documents_out": out.num_rows,
        "duplicates": len(removed),
    }


def fuzzy_dedup(table: Any, work: Path, cfg: dict[str, Any]) -> tuple[Any, dict[str, str], dict[str, Any]]:
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from data_processing.utils import ParamsUtils
    from dpk_fdedup import transform_python as fdt

    class PosixPathOrchestrator(fdt.ServiceOrchestrator):
        def get_arguments(self, in_args: Any, service_name: str) -> list[str]:
            argv = super().get_arguments(in_args, service_name)
            for flag in ("--data_local_config", "--data_s3_config"):
                if flag in argv:
                    i = argv.index(flag) + 1
                    argv[i] = argv[i].replace("\\", "/")
            return argv

    stats: dict[str, Any] = {"documents_in": table.num_rows}
    if table.num_rows < 2:
        return table, {}, {**stats, "documents_out": table.num_rows, "duplicates": 0}

    in_dir = work / "fdedup_in"
    out_dir = work / "fdedup_out"
    shutil.rmtree(in_dir, ignore_errors=True)
    shutil.rmtree(out_dir, ignore_errors=True)
    in_dir.mkdir(parents=True)
    # Re-number contiguously so the integer ids map back unambiguously.
    table = table.set_column(
        table.schema.get_field_index(INT_ID), INT_ID, pa.array(range(table.num_rows), type="int64")
    )
    pq.write_table(table.select([ID, INT_ID, TEXT]), in_dir / "part.parquet")

    bands = int(cfg.get("num_bands", 14))
    per_band = int(cfg.get("num_minhashes_per_band", 8))
    params = {
        "input_folder": in_dir.as_posix(),
        "output_folder": out_dir.as_posix(),
        "contents_column": TEXT,
        "document_id_column": INT_ID,
        "operation_mode": "annotate",
        "seed": int(cfg.get("seed", 42)),
        "num_permutations": bands * per_band,
        "num_bands": bands,
        "num_minhashes_per_band": per_band,
        "word_shingle_size": int(cfg.get("word_shingle_size", 5)),
        "jaccard_similarity_threshold": float(cfg.get("threshold", 0.8)),
        # DataCleaning is not needed: the duplicate list is the result.
        "services": "SignatureCalculation,ClusterAnalysis,GetDuplicateList",
    }
    saved_argv = sys.argv
    try:
        sys.argv = ParamsUtils.dict_to_req(d=params)
        status = PosixPathOrchestrator(global_params=fdt.parse_args()).orchestrate()
    finally:
        sys.argv = saved_argv
    if status != 0:
        raise RuntimeError(f"DPK fuzzy dedup failed (status {status}); see the worker log.")

    removed_file = out_dir / "docs_to_remove_consolidated" / "docs_to_remove_consolidated.parquet"
    removed_ints: set[int] = set()
    if removed_file.is_file():
        removed_ints = {int(v) for v in pq.read_table(removed_file).column("docs_to_remove").to_pylist()}
    # (kept candidate -> removed) pairs from the per-band cluster analysis.
    kept_for: dict[int, list[int]] = {}
    for f in sorted((out_dir / "docs_to_remove").glob("*.parquet")):
        for row in pq.read_table(f).to_pylist():
            removed = row["docs_to_remove"]
            for r in removed if isinstance(removed, list) else [removed]:
                kept_for.setdefault(int(r), []).append(int(row["first_doc"]))

    ids = table[ID].to_pylist()

    def survivor(i: int) -> int | None:
        seen: set[int] = set()
        frontier = [i]
        while frontier:
            current = frontier.pop(0)
            for candidate in sorted(kept_for.get(current, [])):
                if candidate not in removed_ints:
                    return candidate
                if candidate not in seen:
                    seen.add(candidate)
                    frontier.append(candidate)
        return None

    duplicate_of = {}
    for i in sorted(removed_ints):
        keeper = survivor(i)
        duplicate_of[ids[i]] = ids[keeper] if keeper is not None else ""
    mask = pc.invert(pc.is_in(table[INT_ID], value_set=pa.array(sorted(removed_ints), type="int64")))
    out = table.filter(mask)
    return out, duplicate_of, {**stats, "documents_out": out.num_rows, "duplicates": len(removed_ints),
                               "threshold": params["jaccard_similarity_threshold"]}


def doc_quality(table: Any, cfg: dict[str, Any]) -> Any:
    import dpk_doc_quality
    from dpk_doc_quality.transform import DocQualityTransform

    lang = cfg.get("text_lang", "en")
    bad_words = Path(dpk_doc_quality.__file__).parent / "ldnoobw" / lang
    config: dict[str, Any] = {"text_lang": lang, "doc_content_column": TEXT}
    config["bad_word_filepath"] = str(bad_words if bad_words.is_file() else bad_words.with_name("en"))
    tables, _ = DocQualityTransform(config).transform(table)
    return tables[0]


def repetition(table: Any) -> Any:
    from dpk_gopher_repetition_annotator.transform import GopherRepetitionAnnotatorTransform

    tables, _ = GopherRepetitionAnnotatorTransform({"contents_column_name": TEXT}).transform(table)
    return tables[0]


def lang_id(table: Any, cfg: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    from dpk_lang_id.transform import LangIdentificationTransform

    model = cfg["model_path"]
    if not Path(model).is_file():
        raise FileNotFoundError(f"Language-ID model not found at {model}. Run: python scripts/setup_engine.py dpk --prefetch-models")
    tables, stats = LangIdentificationTransform({
        "model_url": model, "model_kind": "fasttext", "content_column_name": TEXT,
        "output_lang_column_name": "lang", "output_score_column_name": "lang_score",
    }).transform(table)
    return tables[0], {k: v for k, v in stats.items() if isinstance(v, (int, float))}


def run_filter(table: Any, rules: list[dict[str, str]]) -> tuple[set[str], dict[str, list[str]], dict[str, Any]]:
    """Returns (kept ids, failed rule ids per document, stats). The decision is
    DPK's AND-filter over all rules; each rule is also run alone so every
    rejected document says which rules it failed."""
    from dpk_filter.transform import FilterTransform

    def keep_ids(criteria: list[str]) -> set[str]:
        tables, _ = FilterTransform({
            "criteria_list": criteria, "logical_operator": "AND",
            "columns_to_drop": [], "doc_id_column_name": ID,
        }).transform(table)
        return set(tables[0][ID].to_pylist())

    all_ids = table[ID].to_pylist()
    if not rules:
        return set(all_ids), {}, {"rules": 0}
    kept = keep_ids([r["sql"] for r in rules])
    failed: dict[str, list[str]] = {}
    by_rule: dict[str, int] = {}
    for rule in rules:
        passing = keep_ids([rule["sql"]])
        failing = [d for d in all_ids if d not in passing]
        by_rule[rule["id"]] = len(failing)
        for d in failing:
            failed.setdefault(d, []).append(rule["id"])
    # The per-rule results must agree with DPK's combined decision.
    mismatch = [d for d in all_ids if (d in kept) == bool(failed.get(d))]
    for d in mismatch:  # e.g. NULL handling: trust the combined filter
        if d in kept:
            failed.pop(d, None)
        else:
            failed.setdefault(d, ["combined_filter"])
    return kept, failed, {"rules": len(rules), "rejected_by_rule": by_rule, "consistency_fixes": len(mismatch)}


SIGNAL_PREFIXES = ("docq_", "dup_", "top_")


def main() -> None:
    request = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    steps: dict[str, Any] = request.get("steps", {})
    work = Path(request["work_dir"])
    work.mkdir(parents=True, exist_ok=True)

    emit("loading")
    t0 = time.monotonic()
    import pyarrow as pa  # noqa: F401  (fail early if the env is broken)

    table = load_table(Path(request["input_path"]))
    all_ids = table[ID].to_pylist()
    verdict: dict[str, dict[str, Any]] = {d: {"status": "kept"} for d in all_ids}
    emit("loaded", documents=len(all_ids), seconds=round(time.monotonic() - t0, 2))

    def step(name: str, fn: Any) -> Any:
        emit("step_start", step=name, documents=table.num_rows)
        started = time.monotonic()
        result = fn()
        return result, round(time.monotonic() - started, 2)

    if steps.get("exact_dedup"):
        (table, dups, stats), secs = step("exact_dedup", lambda: exact_dedup(table))
        for d, keeper in dups.items():
            verdict[d] = {"status": "duplicate", "duplicate_of": keeper or None, "dedup_method": "exact"}
        emit("step_done", step="exact_dedup", stats=stats, seconds=secs)

    if steps.get("fuzzy_dedup"):
        (table, dups, stats), secs = step("fuzzy_dedup", lambda: fuzzy_dedup(table, work, steps["fuzzy_dedup"]))
        for d, keeper in dups.items():
            verdict[d] = {"status": "duplicate", "duplicate_of": keeper or None, "dedup_method": "fuzzy"}
        emit("step_done", step="fuzzy_dedup", stats=stats, seconds=secs)

    if steps.get("doc_quality") and table.num_rows:
        table, secs = step("doc_quality", lambda: doc_quality(table, steps["doc_quality"]))
        emit("step_done", step="doc_quality", stats={"documents": table.num_rows}, seconds=secs)

    if steps.get("repetition") and table.num_rows:
        table, secs = step("repetition", lambda: repetition(table))
        emit("step_done", step="repetition", stats={"documents": table.num_rows}, seconds=secs)

    if steps.get("lang_id") and table.num_rows:
        (table, stats), secs = step("lang_id", lambda: lang_id(table, steps["lang_id"]))
        emit("step_done", step="lang_id", stats=stats, seconds=secs)

    rules = (steps.get("filter") or {}).get("rules", [])
    if steps.get("filter") is not None and table.num_rows:
        (kept, failed, stats), secs = step("filter", lambda: run_filter(table, rules))
        for d, rule_ids in failed.items():
            verdict[d] = {"status": "rejected", "rejected_by": rule_ids}
        stats.update(checked=table.num_rows, accepted=len(kept), rejected=len(failed))
        emit("step_done", step="filter", stats=stats, seconds=secs)

    # Signals (quality statistics, language) for every document that reached annotation.
    signal_cols = [c for c in table.column_names if c.startswith(SIGNAL_PREFIXES)]
    lang_cols = [c for c in ("lang", "lang_score") if c in table.column_names]
    signals: dict[str, dict[str, Any]] = {}
    if signal_cols or lang_cols:
        for row in table.select([ID, *signal_cols, *lang_cols]).to_pylist():
            doc = row.pop(ID)
            signals[doc] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}

    out = Path(request["output_path"])
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for d in all_ids:
            fh.write(json.dumps({ID: d, **verdict[d], "signals": signals.get(d, {})}, ensure_ascii=False) + "\n")
    counts: dict[str, int] = {}
    for v in verdict.values():
        counts[v["status"]] = counts.get(v["status"], 0) + 1
    emit("finished", counts=counts, seconds=round(time.monotonic() - t0, 2))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # report, then exit non-zero
        traceback.print_exc()
        emit("fatal", error=f"{type(exc).__name__}: {exc}")
        sys.exit(1)
