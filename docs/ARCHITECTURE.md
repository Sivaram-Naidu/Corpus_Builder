# CorpusForge architecture: framework-orchestration upgrade

This document is the assessment requested before the upgrade (Dec 2026). It compares the
existing implementation with the updated architecture, in which CorpusForge orchestrates
Docling, IBM Data Prep Kit, Hugging Face Datasets, Meta Synthetic Data Kit, DataTrove and
Unsloth instead of re-implementing them. Facts about each framework come from its official
docs and PyPI metadata, and Docling's API was checked against the installed package.

**Machine this was assessed on:** Windows 11, Ryzen 5 5500U, **7.4 GB RAM**, integrated AMD
Radeon GPU (no CUDA), Python 3.12, `uv` available. Hugging Face downloads ran at roughly
8–64 KB/s during setup.

---

## 1. Current architecture (before this upgrade)

- **Backend:** FastAPI + Pydantic v2 + SQLAlchemy 2 on SQLite (WAL). Modular services:
  `ingestion` (streamed upload, extension/MIME/magic-byte/ZIP validation, read-only raw
  storage, SHA-256), `extraction` (one extractor per format behind a common
  `BaseExtractor` interface), `pipeline` (job runner + per-stage tracker), and `storage`
  (local backend behind an S3-ready interface).
- **Jobs:** thread-pool queue behind a `JobQueue` interface. Each job stores its full
  config, a config hash and per-stage status/stats.
- **Common schema:** every extractor yields neutral units, and these are written as
  `{document_id, source_file, content, format, metadata, provenance}` JSONL (one artifact per
  source file) plus SQLite index rows addressed by byte offset.
- **Frontend:** React 19 + Vite 7 + TypeScript + Tailwind 4: dashboard, projects, new
  project + upload, project detail (upload, options, pipeline status, files, document
  explorer), and job history.
- **Docling:** an optional in-process extractor existed but had never been installed or
  tested.

## 2. Reusable as-is

| Component | Why it stays |
|---|---|
| Upload, validation, raw storage, SHA-256 integrity | Framework-independent and already hardened (path traversal, zip bombs, disguised binaries) |
| SQLite models, storage abstraction, job queue + tracker | Every framework plugs in as a stage; no change needed |
| Common internal schema + provenance | This is the "framework-neutral" contract the upgrade requires |
| Native extractors (TXT/MD, CSV, XLSX, JSON/JSONL, HTML) | The upgrade explicitly keeps native parsers for simple formats |
| PyMuPDF / python-docx extractors | Kept as lightweight fallbacks when Docling is absent, and as an explicit per-job choice |
| Frontend shell, pages, components | Extended, not rewritten |
| Test suite (36 tests) | All still pass unchanged |

## 3. Components modified in Phase 1

| Component | Change |
|---|---|
| `services/extraction/docling_extractor.py` | **Removed.** Replaced by `integrations/docling_adapter.py` + an isolated worker |
| `schemas/pipeline.py` (`ExtractionOptions`) | `pdf_engine` / `docx_engine` now `auto \| docling \| native`; OCR engine, Docling table mode and per-document timeout added |
| `services/extraction/registry.py` | Engine resolution: `auto` becomes a concrete engine **when the job is created** (stored in the job config for reproducibility) |
| `services/pipeline/runner.py` | The extraction stage runs one Docling batch for all PDF/DOCX files, then the common indexing path. It records the frameworks used per stage |
| `services/extraction/service.py` | Accepts a prepared extractor; adds `metadata.source_type` |
| API | `GET /api/integrations`; Docling version and OCR engines in `/api/system/info` |
| Frontend | Engine and OCR selectors, framework label per pipeline stage, new **Integrations** page |

## 4. New dependencies

| Framework | Package (verified on PyPI) | Where it runs | When |
|---|---|---|---|
| Docling | `docling` 2.159.1 (+ docling-core, docling-parse, torch 2.16 CPU, rapidocr) | Isolated env `backend/engines/docling` (~1.2 GB) plus ~0.4 GB of models | **Phase 1 (installed)** |
| IBM Data Prep Kit | `data-prep-toolkit-transforms` 1.1.8 with per-transform extras (`ededup`, `fdedup`, `doc-quality`, `lang-id`, `pii-redactor`, `tokenization`, `filter`, `doc-id`) | Isolated env (Python 3.10–3.13) | Phase 2 |
| Hugging Face Datasets | `datasets` 5.2.0 | Main env (pure Python + pyarrow) | **Phase 3 (installed)** |
| Meta Synthetic Data Kit | `synthetic-data-kit` 0.0.5 (CLI: `ingest`, `create`, `curate`, `save-as`) | Isolated env + an LLM endpoint | Phase 4 |
| DataTrove | `datatrove` 0.11.0 (Python ≥ 3.11) | Optional isolated env | Phase 6 |
| Unsloth | `unsloth` | Separate NVIDIA GPU machine (local or cloud) | Phase 7 |
| MLX LM | `mlx-lm` 0.32.2 (Python ≥ 3.11) | Apple Silicon Mac only (e.g. M-series); never installed on Windows | Phase 7 (export from Phase 3) |

Nothing beyond Docling was installed in Phase 1.

## 5. Dependency conflicts and risks

1. **Docling pulls in PyTorch, transformers and OpenCV** (~1.2 GB). Isolating it keeps the API
   environment small (pandas 3, SQLAlchemy 2.1). Running it as a child process returns
   model memory to the OS after each job, which matters at 7.4 GB RAM. Batches are serialised
   (one Docling process at a time).
2. **Docling API drift:** in 2.159 the OCR options use `mode=OcrMode.FULL_PAGE`, and the older
   `force_full_page_ocr` field no longer exists. The worker was written against the
   installed API, not the docs.
3. **Docling's DOCX backend does not fence monospace code paragraphs** (the python-docx
   extractor does). Users who need code blocks preserved from Word can pick `python-docx`
   per job.
4. **IBM DPK on Windows is not officially documented.** Specific risks:
   - `lang_id` builds fastText, and the docs mention gcc on Linux, so Windows may need the MSVC Build Tools.
   - `rep_removal` needs Rust + gcc.
   - `pii_redactor` uses Presidio and Flair, which pull in PyTorch.
   - The tokenization examples recommend 64 GB RAM.

   DPK works on **Parquet with a `contents` column**, and it has **no general text
   normalisation or cleaning transform**. Phase 2 will therefore keep cleaning custom
   (ftfy + rules) and use DPK for `ededup`, `fdedup`, `doc_quality`, `lang_id`, `filter`, and
   (if it installs cleanly) `pii_redactor`. Each transform is verified on this machine before
   it is wired in. If one won't run on Windows, the README will say so and a fallback will be
   named.
5. **The documented Python API for DPK is unclear.** The READMEs document CLI/launcher
   invocation (`python -m dpk_<name>.transform_python --data_local_config ...`), and the
   simplified Python classes are not confirmed. The adapter will use the documented CLI form
   in the isolated env.
6. **Synthetic Data Kit is early (0.0.5) and CLI-only.** Its providers are `vllm` (which doesn't
   run natively on Windows) and `api-endpoint` (OpenAI-compatible). Local inference on Windows
   therefore means an OpenAI-compatible local server. Its storage format (Lance vs JSON) is
   inconsistent in its own README and must be verified in Phase 4.
7. **DataTrove overlaps DPK** (MinHash dedup, quality filters). It stays optional, per the brief.
8. **Unsloth requires an NVIDIA GPU with CUDA on Windows.** This machine has none, so training
   cannot run here. Phase 7 will produce Unsloth-compatible datasets (`text`; `messages`
   ChatML or ShareGPT `conversations`; DPO `prompt/chosen/rejected`) and a training-config
   export. Actual training needs a CUDA machine or WSL with an NVIDIA GPU.
   **Apple Silicon alternative (added 2026-12-22):** `mlx-lm` fine-tunes on a Mac's
   unified memory without NVIDIA. Verified against its LORA.md (v0.32.2): a data folder with
   `train.jsonl` plus optional `valid.jsonl` / `test.jsonl`; row formats `text`, `messages`
   (chat), `prompt`/`completion` and tools; fine-tune types `lora`, `dora`, `full`; QLoRA when
   the base model is quantized; `--mask-prompt` for chat/completions. Core mlx-lm has **no
   DPO**, so DPO data stays an Unsloth/TRL or managed-API route. GGUF export after fusing is
   limited to some model families (Llama, Mistral, Mixtral).
9. **The network to Hugging Face was very slow during setup**, which affects first-run model
   downloads. `python scripts/setup_engine.py docling --prefetch-models` downloads them up
   front, and conversion afterwards is fully offline.

## 6. Recommended integration order

1. **Docling** (done): highest value, self-contained, independent of the other frameworks.
2. **IBM DPK + custom cleaning:** dedup and quality need clean text. Introduce a Parquet
   hand-off format (`document_id`, `contents`, provenance columns) between CorpusForge
   and DPK, so DPK output never becomes the app's internal format.
3. **HF Datasets:** CPT/SFT formatting, validation, splits, JSONL/Parquet export. This unlocks
   usable output early. Export **presets per training target**:
   - *MLX LM (Apple Silicon):* a folder with `train.jsonl`, `valid.jsonl` and `test.jsonl`, in
     `text` (CPT), `messages` or `prompt`/`completion` (SFT) rows, ready for
     `mlx_lm.lora --data <folder>`.
   - *Unsloth / TRL (NVIDIA, local or cloud):* `text`, `messages` and Alpaca JSONL/Parquet.
   - *Managed fine-tuning APIs:* chat `messages` JSONL.
   Every preset gets a README with the matching training command.
4. **Synthetic Data Kit + review queue:** depends on (3) for record storage and on the review UI.
5. **DPO + evaluation datasets:** import and manual review, built on (3) and (4).
6. **DataTrove (optional):** only where it beats the DPK transforms at scale.
7. **Training hand-off:**
   - *Unsloth:* config/notebook export for an NVIDIA GPU, local or Colab/Kaggle/rented.
   - *MLX LM:* generated `mlx_lm.lora` YAML config and commands for a Mac, with suggested
     model size by unified memory, plus fuse/convert steps to run the result in Ollama or LM Studio.
   - Training itself never runs inside CorpusForge on this Windows machine.
8. Hardening, docs, and the quality dashboard.

## Integration layer (implemented)

```
backend/app/integrations/
  base.py               FrameworkAdapter interface + FrameworkStatus (availability, version, mode)
  environments.py       IsolatedEnvironment: per-engine venv, subprocess JSON-lines protocol
  docling_adapter.py    Docling: status probe, batch conversion, per-file results, crash recovery
  registry.py           Status of every framework (planned ones are reported, never faked)
  workers/docling_worker.py   Standalone; runs inside the Docling env
backend/engines/<name>/requirements.txt   Pinned requirements per isolated engine
backend/scripts/setup_engine.py           Creates/updates an engine env (uv or venv+pip)
```

Worker protocol: a JSON request file goes in, one JSON event per line comes out on stdout
(`loading`, `file_start`, `file_done`, `finished`, `fatal`), and logs go to stderr. If the
worker dies mid-batch (out of memory, timeout), files that already finished keep their results
and the rest fail with the worker's last error output.

---

## Phase 2: IBM Data Prep Kit + custom cleaning (implemented, Dec 2026)

### What runs where

| Step | Engine | Notes |
|---|---|---|
| Cleaning and normalisation | CorpusForge (`services/cleaning`, ftfy) | DPK has no cleaning transform. Code fences are verbatim; tables, headings and indented code are protected; navigation lines must look like a menu (3 or more short, capitalised items); boilerplate phrases must make up the whole line |
| Exact dedup | `dpk_ededup.EdedupTransform` (table API) | DPK normalisation (case, spaces, newlines, punctuation) + SHA-256. The duplicate is linked to the first kept document with the same hash |
| Fuzzy dedup | `dpk_fdedup` orchestrator (signature → cluster → duplicate list) | Defaults: 14 bands × 8 minhashes, 5-word shingles, Jaccard 0.8. DPK keeps the longest document in a cluster. The duplicate is linked to a surviving cluster member |
| Quality signals | `dpk_doc_quality`, `dpk_gopher_repetition_annotator` | Annotate only |
| Language ID | `dpk_lang_id` with the local fastText `lid.176.ftz` | DPK's default is the 1.2 GB HF `model.bin`, which is impractical on this connection. `lid.176.ftz` is 0.9 MB, has the same label family, and loads through DPK's local-path loader |
| Filtering | `dpk_filter.FilterTransform` (DuckDB keep-conditions) | The decision is DPK's AND-filter. Each rule is also run alone to record the reasons, and a consistency check against the combined result is reported |
| Fallback (no DPK) | Native | Exact dedup with the same normalisation; word-count, language and extraction-damage rules. Fuzzy dedup and DPK-only rules are skipped, and the skip is listed in the job config and the UI |

One curation job covers **all** extracted documents of a project, so duplicates are found across files. It produces one JSONL artifact (cleaned content + `metadata.curation` + curation provenance) and one `document_curation` row per document. It deletes nothing: a duplicate keeps a pointer to its original, and a rejected document keeps its failed rule ids. The previous verdicts are replaced in one transaction only after the run succeeds. Rows cascade-delete with their document, so re-extraction marks those documents as not curated.

Hand-off: the app writes JSONL `{document_id, contents}` and the worker returns JSONL verdicts. Parquet, pyarrow and DPK column names stay inside the isolated env, so the API env gained **no new dependencies**.

### Verified on this machine (Windows 11, Python 3.12, 7.4 GB RAM)

- Clean install from `engines/dpk/requirements.txt` via `setup_engine.py dpk --prefetch-models`: 66 packages, 0.7 GB, no compiler needed. `lang_id` now uses `fasttext-predict` wheels, so the build risk noted in section 5 no longer applies.
- Acceptance demo (`corpusforge_workflow_demo.md`), through the live API with real DPK: 3 extracted → 3 lines cleaned → 1 duplicate (fuzzy) → 2 accepted, with exactly the expected cleaned text. Note: the demo's "SHA-256 exact duplicate" claim does not hold, because `aws_s3.txt` keeps its "AWS S3" title, so the texts differ. Fuzzy dedup is what catches it.
- Rules on real DPK: French rejected by `language`, symbol junk by `symbol_ratio`, spam by `repeated_lines`, lorem ipsum by `lorem_ipsum`, upper-cased copy by exact dedup.
- Timing for a handful of documents: about 20 s, mostly fixed start-up (imports, fdedup launcher ~10 s, NLTK tokenizer ~5 s).

### DPK 1.1.8 problems found and worked around

1. **NumPy / pyarrow conflict:** fdedup pins `numpy<=1.26.4`, and the resolver picked pyarrow 27, which requires NumPy 2 (`ImportError` at import). Fixed by pinning `pyarrow==25.0.1` (the newest release that works with NumPy 1.26).
2. **Windows paths in fdedup:** `ParamsUtils.convert_to_ast` builds dict literals without escaping, so the backslash that `os.path.join` inserts is read as an escape code (`fd\bands` became `fd<backspace>ands`), and every band folder looked empty. Fixed in the worker with an orchestrator subclass that rewrites the serialised paths to `/`.
3. **fdedup hard-codes `int_id_column`:** the cluster step reads that key regardless of `document_id_column`. The worker names its integer id column exactly that.
4. **fdedup DataCleaning** resolves its default duplicate-list path relative to the CWD. It isn't needed (the duplicate list is the result), so the worker runs only SignatureCalculation, ClusterAnalysis and GetDuplicateList.
5. **Filter config keys** are `criteria_list`, `logical_operator` and `columns_to_drop` (not the CLI `filter_*` names). With the wrong keys the filter silently keeps everything. Covered by tests.

### Deferred

- **PII redaction (`pii_redactor`)**: pulls in Flair + PyTorch and downloads NER models from Hugging Face (hundreds of MB). At the measured 20–60 KB/s that takes hours. Not installed. Revisit when bandwidth allows, or offer Presidio's regex recognisers alone as a light option.
- **Tokenization transform**: belongs with dataset export (Phase 3), where the target tokenizer is known.

### Review fixes before Phase 3 (2026-12-22)

Two independent reviews (backend, frontend) of Phases 1–2. Fixed, each with a regression test in `tests/test_hardening.py` where testable:

- **Custom cleaning patterns could hang a job forever** (ReDoS). For example, `(a|aa)+b` on a line of 30 "a"s runs for minutes. Python's `re` cannot time out. User patterns now run with the `regex` package and a 0.1 s limit per line. They are also trial-run on hostile inputs when submitted, which gives a 422 with an explanation.
- **One active job per project** was check-then-insert. It is now serialised by a lock and backed by a partial unique index (`uq_jobs_one_active_per_project`), created at startup so existing databases get it too.
- **Windows file locking:**
  - Removing old curated files no longer fails an already-successful job. The clean-up is best-effort and runs after completion.
  - Storage replace and delete retry briefly while a reader holds the file.
  - Extraction now writes one artifact per run (`<file_id>.<job_id>.jsonl`) and removes older ones after the commit, so index rows never point into a file that is being rewritten.
- **Re-extracting a "keeper" document** now also clears the verdicts of documents marked as its duplicates. Before, they stayed excluded from the kept set.
- **Native language rules** detect language on the cleaned text. Before, they used the extraction-time value, which is missing when detection was off, so every document was rejected.
- **Worker subprocesses** are killed if event handling fails, instead of running on without a time limit.
- **Files stuck in PROCESSING** after a failed job are reset. Stale work folders and temp files are swept at startup.
- **Uploads** do their database and storage work off the event loop, and the same-content duplicate check is serialised.
- **A missing curated record** no longer breaks `GET /documents/{id}`.
- **Frontend:**
  - Polls no longer overlap or starve.
  - Summaries refresh after a job ends.
  - Number fields can't send values the API rejects; a cleared rule field no longer switches the rule off.
  - Language codes are normalised.
  - The page no longer strands you on an empty results page.
  - A failed `/system/info` request shows an error.
  - The document dialog manages focus, and never shows the previous document.
  - Other small display fixes.

**Kept by design: dedup runs before quality filtering.** This is the order in the workflow spec and in DPK's own recipes. The consequence: if the document kept from a near-duplicate cluster is then rejected by a quality or language rule, its near-duplicates stay "duplicate" (linked to it) and are not re-judged. Exact duplicates have identical normalised text, so they would fail the same rules anyway. For fuzzy (≥ 0.8 similarity) clusters this is rare, and the link shows what happened.

---

## Phase 3: Hugging Face Datasets (implemented, Dec 2026)

**Installed** `datasets==5.2.0` in the API environment. This added 10 packages (pyarrow 27, huggingface-hub 2.8, fsspec, dill, multiprocess, xxhash, tqdm, filelock, hf-xet) and changed nothing already installed (numpy 2.5, pandas 3.1). No isolated environment is needed.

**Flow:** `POST /api/projects/{id}/datasets` starts a `dataset` job with stages transformation → dataset_validation → export. Only one job runs per project.

| Step | What happens |
|---|---|
| Source | Documents kept by the latest curation, read from the curated artifact (cleaned text plus the original structured record). Optionally, every extracted document. |
| CPT | One `text` row per document. Long documents are split with the same paragraph-boundary splitter as extraction (never inside code fences), so joining the chunks restores the text. |
| SFT | From `metadata.record` (CSV/XLSX rows in "rows" mode, JSON/JSONL records). Existing chats (`messages`, ShareGPT `conversations`) are used as-is if roles alternate and the last turn is the assistant's. Otherwise a prompt field + optional context + a response field are detected (question/answer, instruction/input/output, prompt/response...) or mapped by the user. Field values get encoding and whitespace repair, but no boilerplate-line removal. Each document that yields no row is counted with a reason. |
| Validation | Exact-copy rows dropped. Rows are split by **source document** with a seeded shuffle, so chunks of one document never land in both train and validation; with fewer than 3 documents it falls back to a row split, with a warning. Each split becomes a `datasets.Dataset` with an explicit `Features` schema per format. Length statistics include an estimated token count (~4 chars/token) and flag rows over ~2048 tokens (MLX's default `--max-seq-length`). |
| Export | Written by Datasets itself (`to_json(lines=True, force_ascii=False)`, `to_parquet`) into a folder laid out per trainer, plus `README.md` with commands, `dataset_report.json` and `provenance/<split>.jsonl` (line → document, source file, chunk). Training files contain only the format's keys, because managed APIs reject unknown keys. The folder is stored under `datasets/<id>/` with an `export.zip`. |

**Targets and formats (checked against each trainer's own code and docs):**

| Target | Files | Formats |
|---|---|---|
| MLX LM | `train.jsonl`, `valid.jsonl`, `test.jsonl` (`mlx_lm/tuner/datasets.py::load_local_dataset` reads exactly these names) | `text`, `messages`, `prompt`/`completion`. `create_dataset` picks the loader from the first row's keys. Alpaca is refused: MLX does not read it. `--mask-prompt` is added only for SFT, because MLX raises an error for text data. |
| Hugging Face / TRL / Unsloth | `data/<split>.parquet` + `.jsonl` | All four. The README notes that Alpaca needs mapping for TRL. |
| Managed fine-tuning API | `train.jsonl`, `validation.jsonl` | `messages` only |

**Verified:**
- `tests/test_datasets.py` (11 tests) covers formatting, splitting, every export layout, and that the Parquet export loads with `load_dataset`.
- A live browser run built a 5-row MLX chat dataset from a question/answer CSV: preview, README, zip download, phone layout and console all clean.
- 83 tests pass in total.

**Notes:**
- On this Windows console, printing non-ASCII text showed it garbled, but the files `to_json` writes are correct UTF-8 (checked at byte level).
- `Dataset.from_list` raises a bare `AttributeError` on a malformed nested row, so rows are checked before they reach Datasets.

**Extraction change:** in `auto` mode, CSV/XLSX files with prompt/response-style columns (e.g. `question,answer`) are kept as one record per row instead of markdown tables, so they can become SFT data.

**Not in Phase 3:**
- Exact token counts: these need the target model's tokenizer, which comes with the Phase 7 training hand-off.
- Pushing to the Hugging Face Hub.
- DPO and evaluation datasets (Phase 5, done: see below).

---

## Phase 4: Meta Synthetic Data Kit (implemented, Dec 2026)

**Installed** `synthetic-data-kit==0.0.5` (the latest stable; 0.1.0a1 is an alpha) in an isolated `sdk` environment (`python scripts/setup_engine.py sdk`, 15 s). It is pure Python (openai, pyyaml, rich, pdfminer, docx/pptx parsers, flask for its own UI) and installed cleanly on Windows / Python 3.12.

**Model connection** (Settings → Language model, table `llm_settings`). The kit's `api-endpoint` provider is used for both modes, because every option speaks the OpenAI chat-completions API; its `vllm` provider is not used, since vLLM needs Linux and an NVIDIA GPU.

| Mode | Default | Notes |
|---|---|---|
| Cloud API (**default**, per the user) | OpenAI `gpt-4o-mini`; presets for Groq, OpenRouter, Together, custom | https required for remote URLs; credentials in URLs refused. The key is write-only (the API returns only the last 4 characters), stored in the local DB, can come from `CORPUSFORGE_LLM_API_KEY`, and reaches the worker only through the `API_ENDPOINT_KEY` environment variable (the kit's convention), never in the request file or job config. Switching provider clears the key. A queued job only sends the key to the URL it was queued with. |
| Local | Ollama `http://127.0.0.1:11434/v1`, `qwen2.5:3b` | Ollama 0.40.25 for Windows installed (publisher signature checked) and `qwen2.5:3b` (1.9 GB) pulled on this laptop. Requests go one at a time (batch size 1): a CPU server answers one request at a time, so a batch only queues requests until they time out. |

**Flow:** `POST /api/projects/{id}/synthetic` starts a `synthetic` job with stages synthetic_generation → synthetic_judging.
- **Documents:** kept-by-curation (or all extracted) documents above a minimum length, longest first, up to `max_documents`. By default, documents that already have pairs are skipped.
- **Hand-off:** documents go to `workers/sdk_worker.py` as JSONL of cleaned text.
- **Worker:** writes a kit config with the connection, generation settings and prompts. It sends one test request first, so a bad URL, key or model fails in seconds. Then per document it runs `QAGenerator.generate_qa_pairs` or `COTGenerator.generate_cot_examples`, and optionally the judge. It reports progress per document.
- **Storage:** pairs are stored as `SyntheticPair` rows (`pending`). Pairs the judge scored below the threshold start as `rejected` with the score as the note, and stay restorable. A question the same document already has is skipped.

**Deviations from the kit's defaults, and why:**
- **Prompts:** the kit's QA and CoT prompts ask for "pairs" without saying how many (the generators pass `num_pairs`/`num_examples`, but the templates don't use them). Small models then return anything from 1 to 30 pairs. The prompts keep the kit's wording and add the count plus "the question must make sense without the text".
- **Judge:** the kit's `curate` keeps only pairs above the threshold, and its `rate_qa_pairs` can't map scores back to pairs. The worker uses the kit's `qa_rating` prompt and `parse_ratings` directly, matching scores to pairs by question text (or by position when the count matches), so every pair keeps its score for the reviewer.
- **Errors:** the kit catches request errors inside its batch loops and carries on silently, which would turn a revoked key into "0 pairs". The worker wraps the kit's client to count failed calls and report the last error for each document. A run fails only when no document produced pairs and there were errors.
- **Summary call:** the kit's summary call is skipped. The default prompts don't use it, and it costs one model call per document.

**Review and datasets:**
- **Review queue:** filter by status, search; approve, reject, restore, edit (edits are marked) or delete; bulk-approve pending pairs at or above a score, or reject those below the threshold.
- **In datasets:** dataset builds take `synthetic: none | include | only`, for instruction-tuning formats only.
  - Approved pairs become rows in the chosen format; a CoT pair's response is the reasoning, then "Answer: …".
  - Their provenance carries `synthetic_pair_id`, and they keep their source document as their split group, so they never land in a different split from that document's own rows.
- **Re-extraction:** pairs survive re-extraction. The document link is cleared (`ON DELETE SET NULL`), but the source file, title and review state are kept.

**Verified:**
- **Tests:** `tests/test_synthetic.py` (9 tests; 3 run the real kit against a fake OpenAI-compatible server) covers:
  - settings, key handling and URL rules
  - the connection test
  - generation with judge thresholds and the count in the prompt
  - review and bulk review
  - CoT in prompt/completion form
  - the API key reaching only the API, and never being stored in the job
  - a rejecting model failing clearly
  - pairs surviving re-extraction, and synthetic-only and mixed datasets
- **Live:** a run with the real local model in the browser.
  - **Generation:** 2 AWS text documents gave 6 pairs in 98 s on the CPU (5 model calls, 0 failed). All 6 answers were correct.
  - **Judge:** the 3B judge scored 3 correct S3 pairs 1–3. That is why rejected pairs stay visible and restorable, and why the UI says small local models are unreliable judges.
  - **Review and build:** restore, edit and bulk approve worked, and an MLX chat dataset was built from the approved pairs.
  - **Clean:** no console errors, no overflow at phone width.
- **Suite:** 92 tests pass in total.

**Not in Phase 4:**
- **Cancelling a running generation:** there is no job-cancel mechanism yet. A long local run holds the project's job slot until it ends; `max_documents` bounds it.
- **Partial results after a crash:** pairs are stored when the run finishes, so a crash mid-run loses that run's pairs.
- **The kit's own ingest/save-as stages:** not used, because CorpusForge already extracts, and the export is Phase 3's.
- **VQA:** not used.
- **Multi-turn generation:** not used.


## Phase 5: preference (DPO) and evaluation datasets (implemented, Dec 2026)

No new framework: Phase 5 adds formats to the Phase 3 dataset builder (Hugging Face Datasets) and uses the Phase 4 review queue as a source of real preferences.

**Formats** (checked against TRL's `dataset_formats` page, Dec 2026):
- `dpo_standard`: `prompt` / `chosen` / `rejected` strings. `dpo_conversational`: the same keys as `{role, content}` lists, `chosen`/`rejected` holding the assistant reply. Both use an explicit prompt, which TRL recommends; implicit-prompt sources are converted on import.
- `eval_qa`: `id` / `input` / `expected_output`, exported as a single `test` split.
- Hugging Face target only. mlx-lm has no DPO trainer. OpenAI's preference-tuning format is no longer documented: its docs say self-serve fine-tuning shut down on 15 Dec 2026, so no managed-API preference export was built.

**Where preferences come from: real sources only.**
- Imported records that already hold a preference: explicit `prompt`+`chosen`+`rejected` (aliases such as `preferred`/`non_preferred`, `better`/`worse`), message lists, ShareGPT turns, Anthropic HH transcripts (the prompt is cut after the last shared `Assistant:`), or chosen/rejected conversations with a shared beginning. CSV/XLSX tables with chosen/rejected columns are kept as one record per row.
- Synthetic pairs a reviewer corrected. On the first edit of the answer or reasoning, the model's text is kept in `original_answer`/`original_reasoning`; the reviewer's version is `chosen`, the model's `rejected`. Approved pairs that were never edited are skipped (`not_edited`).
- Nothing asks a model to invent a worse answer or pick a winner. Records with identical chosen and rejected, or no recoverable prompt, are skipped and counted.

**Evaluation hold-out.**
- An evaluation set's report stores the document ids and synthetic pair ids it used.
- Later training builds of the project leave those out (`exclude_held_out`, default on), and count them as `held_out` skips. The UI shows what each evaluation set holds out and how many evaluation sets exist.
- Deleting the evaluation set releases its items. Datasets built before an evaluation set are not changed; the evaluation README says to rebuild them.
- Splitting is by document, so held-out items cannot reach training through another chunk of the same document.

**Schema change for existing databases:** `create_all` never alters tables, so `init_db` now adds missing nullable columns (`synthetic_pairs.original_answer`, `original_reasoning`) with `ALTER TABLE ... ADD COLUMN`. It is idempotent and covered by a test.

**Verified:**
- **Tests:** `tests/test_preference_eval.py` (11 tests) covers explicit, implicit, HH and hand-mapped preference records; skipping non-preferences; evaluation rows from Q&A and chats; corrected-only synthetic preferences (the model's original kept from the first edit); TRL column layout loaded back with `load_dataset`; MLX/API targets refusing DPO; full and partial hold-out, opt-out and release on delete; and the column migration. Full suite: 103 pass.
- **Live (browser, scratch data folder):** a JSONL file with 3 explicit-prompt records and 1 HH transcript gave 4 DPO rows (3 train, 1 validation); MLX offers no DPO formats and the API target only chat messages; a 6-row Q&A CSV gave a 6-item evaluation set holding out 6 documents; an SFT build then failed with "6 × Held out for one of this project's evaluation sets", and succeeded with the hold-out switched off. No console errors and no overflow at phone width.

**Not in Phase 5:**
- Side-by-side preference annotation (a person picking between two model answers). Corrections in the review queue are the in-app source for now.
- Running an evaluation (generating answers and scoring them) belongs with training in Phase 7.
- Rebuilding older training datasets automatically when an evaluation set is added.


## Phase 6: DataTrove (deferred on purpose, Dec 2026)

The user chose to skip DataTrove on this laptop. IBM DPK's pure-Python runtime handles corpora of a few GB comfortably; DataTrove (streaming, sharded, multi-machine) only pays off well beyond that. Instead of installing it up front, CorpusForge watches each project (`services/scale`):

- **Thresholds** (settings `CORPUSFORGE_SCALE_SUGGEST_*`): 2 GB of extracted text, 500,000 documents, or a last curation longer than 1 hour. At half a size threshold the project page shows an early "growing corpus" note.
- **Where it shows:** a notice on the project page, a list on the dashboard (`DashboardStats.scale_suggestions`), and the curation job's message and report (`scale_advice`). `GET /api/projects/{id}/scale` has the numbers.
- **When it fires:** ask for Phase 6. It would add DataTrove as another curation engine behind the existing adapter layer, so nothing else changes.

## Phase 7: training hand-off (implemented, Dec 2026)

CorpusForge stops at the data: it does not train (this laptop has no usable GPU). It writes a **training kit** per dataset, planned from the dataset's statistics.

**Facts checked before writing the generators:**
- **mlx-lm 0.32.2**, from the released wheel's source:
  - The config keys are `CONFIG_DEFAULTS` in `lora.py`. `lora_parameters` can only be set in the file.
  - A missing validation set only warns.
  - `val_batches: -1` means the whole set, and `num_layers: -1` means all layers.
  - Every split must hold at least `batch_size` rows.
  - `generate(..., max_tokens=)`.
  - `mlx_lm.fuse --export-gguf` supports llama/mistral/mixtral only and writes inside `--save-path`.
  - PyYAML reads `1e-05` as a string, so the kit writes `1.0e-05`.
- **TRL 1.20.0:**
  - `SFTConfig(max_length=...)`; `max_seq_length` is gone.
  - `DPOConfig(beta, max_length)`; `max_prompt_length` is gone.
  - Trainers take `processing_class`.
  - Unsloth 2026.12 pins `trl<=1.20.0` and `transformers<=5.18.0`.
- **Unsloth:**
  - `FastLanguageModel.from_pretrained` / `get_peft_model` / `save_pretrained_gguf(quantization_method="q4_k_m")`.
  - `PatchDPOTrainer` is called only if present, since its docs page uses pre-1.0 TRL arguments.
- **Models:** every preset id exists on the Hub and is not gated. The licenses are noted in the kit.

**Kits:**
- **MLX** (Apple Silicon; dataset target `mlx`; CPT or SFT): `lora_config.yaml`, `train.sh`, `export.sh`, optional `evaluate.sh`.
  - Memory tiers: 8 GB → batch 1, 4 layers, checkpointing; 16 GB → batch 2, 8 layers; 32 GB → batch 4, 16 layers; more → all layers.
  - Export: Llama/Mistral export via `mlx_lm.fuse --export-gguf`; other families through llama.cpp's `convert_hf_to_gguf.py`. Then `ollama create --quantize q4_K_M`.
- **Unsloth** (dataset target `hf`; CPT, SFT or DPO): `train.py`, `kit_config.json`, `requirements.txt` (unsloth), `requirements-hf.txt`, `colab.ipynb`, optional `evaluate.py`.
  - `train.py` uses Unsloth on NVIDIA. Otherwise it uses TRL + PEFT with the preset's full-precision twin (`hf_model`), because 4-bit bitsandbytes checkpoints only load on NVIDIA.
  - `bf16`/`fp16` are set from the hardware.
- **Not offered:** evaluation sets, managed-API datasets and Alpaca rows get no kit, and the kit says why.
- **Evaluation:** `evaluate.py` scores the base model and the adapter on an evaluation set: normalised exact match, contains-reference and token F1. Qwen3 "thinking" is turned off and stripped.
- **Safety:** model ids and Ollama names are validated against strict patterns before they reach shell scripts or YAML. Scripts are written with LF line endings and marked executable in the zip.

**Verified:**
- **Tests:** `tests/test_training_kit.py` (5 tests) covers:
  - MLX and Unsloth kits end to end through the API
  - YAML keys checked against mlx-lm's `CONFIG_DEFAULTS`
  - float learning rate
  - batch ≤ smallest split
  - GGUF route per family
  - DPO + evaluation kit
  - refusals and validation messages
  - templates compile and the scoring functions
  - the Phase 6 suggestion (approaching, suggest, dashboard, curation message)
  - Full suite: 108 pass.
- **Real training on this laptop** (temporary TRL env from the kit's `requirements-hf.txt`: torch 2.16 CPU, transformers 5.18.0, TRL 1.20.0, PEFT 0.22.0, with SmolLM2-135M-Instruct):
  - SFT kit: 3 steps, validation loss reported, adapter and merged model saved.
  - DPO kit: 2 steps, preference metrics, adapter saved.
  - `evaluate.py` scored the adapter.
- **On a Mac:** the `training-kits` job in `.github/workflows/macos.yml`:
  - Builds sample kits (`scripts/make_sample_kit.py`).
  - MLX kit: trains 6 iterations, then runs `mlx_lm.generate` with the adapter, `evaluate.sh` and `export.sh` (GGUF + Modelfile).
  - TRL route: runs on the Mac.
- **Browser:**
  - The Train button appears only on trainable datasets.
  - The plan updates as you change options (24 GB → Qwen3 14B).
  - The evaluation set is preselected, and the kit downloads.
  - A bad model id gets a plain-English error.
  - No overflow at phone width.
  - The Phase 6 notice appears on the dashboard and the project page with a lowered threshold.
- **Not verified here:** the Unsloth code path itself (needs an NVIDIA GPU; run the Colab notebook's 5-step smoke test first).


## Phase 8: quality overview, processing report, hardening (Dec 2026)

- **Quality overview** (`services/quality.py`, `GET /projects/{id}/quality`, Quality card on the project page):
  - Computed only from stored results; nothing is re-run.
  - Charts: pipeline funnel, kept-document length histogram, languages with mean detection confidence, rejections by rule, quality-signal quantiles (kept vs rejected; signals sampled up to 20,000 rows), synthetic judge-score histogram.
  - Findings come from fixed thresholds, listed at the top of the module. Examples: half the documents rejected, one rule rejecting 30%, uncertain language on 20%, datasets older than the last curation or the evaluation set, pairs awaiting review, a DataTrove-sized corpus.
  - Chart styling: single-series charts in indigo-600, checked with the dataviz palette validator on white. Values are in text colours, every chart has a table view, and the hover readout is also exposed to screen readers.
- **Processing report** (`services/report.py`, `GET /projects/{id}/report?format=md|json`):
  - Contents: sources with SHA-256; every job with type, status, timing, app version, config hash, full config and stages; engines and versions; datasets with config hashes, warnings, skips and hold-outs; synthetic models used; the quality overview.
  - Credentials: job configs never store API keys. As a second guard, any config key that looks like a credential is replaced with `[redacted]`, and a test plants a key to prove it never appears.
- **Job cancel** (`POST /jobs/{id}/cancel`, Cancel button on the running job):
  - Mechanism: a `cancel_requested` flag. `JobTracker` checks it at every progress/stage checkpoint and raises `JobCancelled`, which kills an engine subprocess through `run_worker`'s existing cleanup.
  - Extraction stops before the next file. Files already extracted keep their results; none is left `processing`.
  - Synthetic generation stops when the current document finishes and stores the pairs already written. The worker flushes them per document, and a cut-off last line is ignored. One request for the next document may already be out when the stop lands.
  - Cancelled jobs are `failed` with `cancel_requested`, and the UI shows them as "Cancelled".
- **Training kits on the Integrations page:** the old "Unsloth: planned" entry was wrong after Phase 7. It is now "Training kits: MLX LM & Unsloth/TRL" (mode `generated-kit`), saying where the kits can run.

### Fixes from the Phase 5–7 review

A separate review of `b24fe0c..f823c48` reported 9 issues. Each was checked against the code before changing anything.

**Fixed:**

| Issue | Fix |
|---|---|
| An evaluation set built from synthetic pairs held out their whole source documents, dropping unrelated training rows. | Only the pairs are held out now. |
| UltraFeedback-style rows (explicit `prompt` plus full chosen/rejected conversations) were all skipped. | The shared opening turns are always removed. |
| Anthropic HH transcripts became one flattened user message in the conversational format, and a shared "Assistant:" inside an answer could move the cut. | Transcripts are parsed into turns. The standard format keeps the original prompt text. |
| A training kit could bundle an evaluation set its dataset overlaps. | The plan warns. |
| The corrected-pair count read one 200-pair page. | `corrected_approved` is counted on the server. |
| The kit dialog kept a stale plan when switching to a custom model. | Cleared. |
| An interrupted first `mlx-lm` install was never retried. | Scripts check for the program, not the folder. |
| The DataTrove duration reason described the previous curation. | Uses this run. Runs completed with errors now count. |
| The dashboard ran per-project queries. | Grouped pre-filter. |

**Not changed:**
- **"MLX needs a validation set": wrong for mlx-lm 0.32.2.** A missing set only warns, and the training loop skips evaluation on an empty one (checked in its source).
- **"Hold-out lost on re-extraction": can't happen.** Document ids are stable across re-processing, which `test_api` proves, and identical re-uploads are rejected. Hold-outs are now also matched by source SHA-256 + position as a safeguard.

### GGUF export on the Mac (found by the macOS CI job)

- **Problem:** the first macOS run of the MLX kit failed in `export.sh`. llama.cpp's converter requirements pin `transformers==4.57.6`, but mlx-lm 0.32.2 needs `transformers>=5.7`. Installing them into the kit's `.venv` downgraded mlx-lm's dependency, and the converter then failed reading the tokenizer that `mlx_lm.fuse` had re-saved.
- **Fix:**
  - The converter gets its own environment (`.convert-venv`).
  - llama.cpp is pinned to release `v1.2.0` (`LLAMA_CPP_REF`).
  - The base model's own tokenizer files are copied into `fused_model` before converting.
  - The Unsloth kit's manual conversion advice says the same.
- **CI:** the job now runs each MLX step separately and reports the last 25 log lines on failure. Its sample model is `mlx-community/Qwen3-0.6B-4bit`, which takes the llama.cpp route that the Qwen presets use. Llama/Mistral presets use `mlx_lm.fuse --export-gguf`, which did not change.
