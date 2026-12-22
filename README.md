# CorpusForge

Automated LLM corpus builder and dataset preparation platform. CorpusForge is an **orchestration layer**: it connects established open-source frameworks behind one UI and one framework-neutral document schema. It ingests raw documents, extracts, cleans, deduplicates and filters them, and builds validated training datasets for **continued pre-training (CPT)** and **supervised fine-tuning (SFT)**, exported for MLX LM (Mac), TRL/Unsloth (NVIDIA) or managed fine-tuning APIs. **Preference alignment (DPO)** and **evaluation** datasets follow in later phases.

| Stage | Framework |
|---|---|
| Extraction: PDF, DOCX | **Docling** (isolated env), falling back to PyMuPDF / python-docx |
| Extraction: TXT, MD, CSV, XLSX, JSON, JSONL, HTML | Native parsers (pandas, openpyxl, BeautifulSoup, json) |
| Normalization, cleaning | ftfy + CorpusForge rules (IBM DPK has no general text-cleaning transform) |
| Exact + fuzzy dedup, quality & repetition filtering, language ID | **IBM Data Prep Kit** (isolated env), falling back to native exact dedup + word/language rules |
| PII redaction, tokenization | IBM Data Prep Kit (deferred, see roadmap) |
| Dataset formatting, validation, splits, export | **Hugging Face Datasets** (in-process): CPT text, SFT messages / prompt-completion / Alpaca; presets for MLX LM, TRL/Unsloth and managed APIs |
| Synthetic QA / instruction generation | **Meta Synthetic Data Kit** (isolated env): Q&A and chain-of-thought pairs, LLM-judge scores, human review queue; any OpenAI-compatible model (cloud API by default, or local Ollama / LM Studio) |
| Large-scale processing | DataTrove, optional (Phase 6) |
| Fine-tuning hand-off | **MLX LM** on Apple Silicon Macs (no NVIDIA needed) or **Unsloth** on NVIDIA GPUs, local or cloud (Phase 7). Training runs outside CorpusForge |

> **Status: Phase 4 of the framework upgrade complete.** Docling (Phase 1), IBM Data Prep Kit (Phase 2) and Meta Synthetic Data Kit (Phase 4) run in isolated environments; Hugging Face Datasets (Phase 3) runs in-process. All 9 input formats are extracted, cleaned, deduplicated and quality-filtered with every verdict and its reason recorded, then turned into validated, split training datasets with a README of training commands for the chosen trainer. Optionally, a language model writes Q&A pairs from the cleaned documents; a person approves them before they can enter a dataset. The Integrations page reports every framework's real status. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the assessment and the [roadmap](#roadmap).

---

## Quick start

Prerequisites: Python 3.12+, Node.js 20+, and [uv](https://docs.astral.sh/uv/) (recommended: it creates the engine environments on Python 3.12 and downloads that Python if needed).

Works on Windows, Linux and **macOS on Apple Silicon (M1–M5, macOS 14 or newer)**. Every dependency installs from prebuilt wheels there, with no compiler needed, and the `macOS (Apple Silicon)` GitHub workflow installs all engines and runs the full test suite on a Mac on every push. Intel Macs are not supported by Docling (`docling-parse` has no Intel macOS wheels).

#### macOS (Apple Silicon) in one go

```bash
brew install python@3.12 node uv          # once
git clone https://github.com/Sivaram-Naidu/Corpus_Builder.git && cd Corpus_Builder/backend
uv venv .venv --python 3.12 && source .venv/bin/activate
uv pip install -r requirements-dev.txt
python scripts/setup_engine.py docling --prefetch-models   # PDF/DOCX extraction
python scripts/setup_engine.py dpk --prefetch-models       # dedup, quality, language filters
python scripts/setup_engine.py sdk                         # synthetic Q&A (optional)
uvicorn app.main:app --port 8000                           # terminal 1
cd ../frontend && npm install && npm run dev               # terminal 2 -> http://localhost:5173
```

Optional local model for synthetic Q&A: `brew install ollama && ollama pull qwen2.5:3b` (on a Mac, Ollama runs on the Apple GPU). Docling also uses the Apple GPU automatically (`CORPUSFORGE_DOCLING_DEVICE=auto`; set `cpu` if a model misbehaves).

### Backend (FastAPI)

```bash
cd backend
python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # macOS / Linux
pip install -r requirements-dev.txt
uvicorn app.main:app --reload --port 8000
```

API docs: http://localhost:8000/docs

### Docling engine (recommended, for PDF and DOCX)

Docling and PyTorch live in their **own** virtualenv, so they never conflict with the API environment:

```bash
cd backend
python scripts/setup_engine.py docling --prefetch-models   # ~1.2 GB env + ~0.4 GB models
python scripts/setup_engine.py --list
```

`--prefetch-models` downloads the layout, table-structure and RapidOCR models once; conversions afterwards run fully offline on CPU. Without the engine, PDF/DOCX fall back to PyMuPDF / python-docx automatically (`auto` engine), and the Integrations page says so.

### IBM Data Prep Kit engine (recommended, for curation)

```bash
cd backend
python scripts/setup_engine.py dpk --prefetch-models   # ~0.7 GB env + 1 MB of models
```

This installs `data-prep-toolkit-transforms` 1.1.8 (exact dedup, fuzzy dedup, doc quality, Gopher repetition, language ID, filter) in `backend/engines/dpk/.venv`. `--prefetch-models` downloads the fastText `lid.176.ftz` language-ID model (0.9 MB, checksum-verified) and the NLTK `punkt_tab` tokenizer into `backend/engines/dpk/`, so curation runs offline. Without the engine, curation uses the native engine (exact dedup plus word-count and language rules) and records which steps it skipped.

### Synthetic Data Kit engine (optional, for synthetic Q&A)

```bash
cd backend
python scripts/setup_engine.py sdk   # ~150 MB env, no models
```

This installs `synthetic-data-kit` 0.0.5 in `backend/engines/sdk/.venv`. The kit runs no model itself; it calls the model chosen in **Settings → Language model**:

- **Cloud API (default):** OpenAI, Groq, OpenRouter, Together or any OpenAI-compatible URL, plus an API key. The key is stored only in the local database (in the git-ignored data folder), is never returned by the API, and can instead come from `CORPUSFORGE_LLM_API_KEY`. Document text is sent to the provider.
- **Local model:** [Ollama](https://ollama.com) (`ollama pull qwen2.5:3b`, ~2 GB) or LM Studio. Free and private. On a laptop CPU expect about 1–2 minutes per document; small models write good simple pairs but are unreliable judges, so review rejected pairs too.

### Frontend (React + Vite)

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173. The dev server proxies `/api` to `http://127.0.0.1:8000`.

### Tests

From the repository root:

```bash
backend/.venv/Scripts/python -m pytest      # Windows
backend/.venv/bin/python -m pytest          # macOS / Linux
```

Tests generate their own sample files (PDF, DOCX, XLSX, HTML, ...) and run against an isolated temporary data directory. Tests marked `docling`, `dpk` and `sdk` run the real engines and are skipped when those aren't installed (the `sdk` tests talk to a small fake OpenAI-compatible server, so they need no model or network). Use `-m "not docling and not dpk and not sdk"` for a fast run. `tests/test_curation.py::test_real_dpk_acceptance_demo` is the workflow in `corpusforge_workflow_demo.md`; `tests/test_datasets.py` covers dataset building and each export layout. `tests/test_synthetic.py` covers model settings, generation, judging, review and approved pairs in datasets.

---

## Architecture

```
backend/app/
  main.py                  FastAPI app, lifespan, error handling, request-size guard
  integrations/            framework adapters (common interface), isolated-env runner, workers/
  api/                     REST routes (projects, uploads, processing, jobs, documents, stats)
  core/                    settings, logging, enums, domain exceptions
  database/                SQLAlchemy engine/session (SQLite in WAL mode)
  models/                  ORM: Project, SourceFile, Document, Job
  schemas/                 Pydantic request/response + pipeline config schemas
  services/
    storage/               storage abstraction (LocalStorage; S3-ready interface)
    ingestion/             upload streaming, extension/MIME/content validation
    extraction/            one extractor per format + orchestration service
    pipeline/              job runner and per-stage tracking
    cleaning/ deduplication/ filtering/ transformation/
    tokenization/ validation/ export/     (later phases)
  workers/                 job queue abstraction (thread pool; Celery-ready)
frontend/src/
  components/ pages/ services/ hooks/ types/ utils/
backend/engines/<name>/    requirements for each isolated framework env (.venv is git-ignored)
backend/scripts/           setup_engine.py
tests/                     pytest suite + sample-file generators
```

### Data flow (Phases 1–8)

```
Upload ──► validate (extension, declared MIME, magic bytes, ZIP inspection, size)
       ──► store raw file read-only under a server-generated key + SHA-256
POST /process ──► Job (config + config hash persisted)
       ──► Stage 1: integrity check (size + SHA-256 of stored raw file)
       ──► Stage 2: extraction → per-file JSONL artifact + document index rows
POST /curate ──► Job over ALL extracted documents of the project
       ──► Cleaning (CorpusForge): ftfy, control chars, whitespace, navigation/footer/
           cookie/page-number lines; code blocks, tables and headings are protected
       ──► Deduplication (IBM DPK): exact (normalised SHA-256), then fuzzy (MinHash/LSH)
       ──► Quality filtering (IBM DPK): doc-quality + repetition statistics, fastText
           language ID, DuckDB rule filter; each rule also run alone for the reasons
       ──► one curated JSONL artifact + one verdict row per document
           (kept / duplicate of <id> / rejected by <rules>); nothing is deleted
POST /datasets ──► Job over the kept documents (or all extracted ones, if chosen)
       ──► Transformation (HF Datasets): CPT text split at paragraphs, or SFT rows from
           question/answer-style fields of CSV/XLSX/JSON(L) records or existing chats
       ──► Dataset validation: typed Arrow schema per format, exact-copy rows dropped,
           train/validation/test split by source document (no leakage), length stats
       ──► Export: folder laid out for the trainer + README with commands + provenance
           files mapping every row to its document, and a zip for download
POST /synthetic ──► Job over the kept documents (longest first, capped)   [optional]
       ──► Generation (Meta Synthetic Data Kit): Q&A or chain-of-thought pairs per document
           from a cloud API or a local model; a one-call check fails fast on a bad key/URL
       ──► LLM judge (the kit's curate prompt): 1-10 per pair; below threshold → rejected
       ──► Review queue: approve / edit / reject / bulk-approve by score; only approved
           pairs can be added to a dataset (they follow their document into its split)
```

Curation replaces the previous verdicts only when the whole run succeeds. Re-extracting a file drops its verdicts (its documents show as "not curated" until curation runs again).

### Storage layout (`backend/data/`)

```
corpusforge.db                                  SQLite metadata, jobs, document index
storage/projects/<project_id>/raw/<file_id>.<ext>          original uploads (read-only, never modified)
storage/projects/<project_id>/extracted/<file_id>.<job_id>.jsonl  extracted documents (common schema; latest run per file)
storage/projects/<project_id>/curated/<job_id>.jsonl       cleaned documents + curation verdict (latest run only)
storage/projects/<project_id>/datasets/<dataset_id>/       one built dataset: training files, README.md,
                                                            dataset_report.json, provenance/, export.zip
tmp/                                            in-flight uploads
```

### Common document schema

Every extractor's output is normalised to this record (one per line in the extraction JSONL):

```json
{
  "document_id": "doc_3f9a...",
  "source_file": "aws_documentation.pdf",
  "content": "Extracted document text",
  "format": "pdf",
  "metadata": {
    "page_count": 10, "page_start": 1, "page_end": 10,
    "pages": [{"page": 1, "start": 0, "end": 1834}],
    "outline": [{"level": 1, "title": "Introduction", "page": 1}],
    "language": "en", "language_confidence": 0.99
  },
  "provenance": {
    "source_file_id": "...", "source_sha256": "...", "extractor": "pymupdf",
    "extractor_version": "1.0.0", "extraction_config_hash": "...", "job_id": "...", "sequence": 0
  }
}
```

Document IDs are deterministic (`source file + extractor + sequence`), so re-running extraction produces the same IDs and lineage stays stable.

---

## Supported formats

| Format | Extractor | Notes |
|---|---|---|
| PDF | **Docling** (default when installed) / PyMuPDF | Docling: layout analysis, reading order, TableFormer tables, page headers/footers dropped, optional OCR (RapidOCR bundled). Both keep page offsets and the heading outline |
| DOCX | **Docling** (default when installed) / python-docx | Headings, lists, tables → markdown. The python-docx engine also fences monospace/code paragraphs, which Docling does not |
| TXT / Markdown | streaming text | Encoding detection, YAML front matter, headings (code-fence aware), large files split at paragraph boundaries |
| CSV | pandas (chunked) | Delimiter + encoding detection; malformed rows skipped and reported |
| XLSX | openpyxl (read-only, streaming) | Every sheet; header-row detection |
| JSON | json | Top-level arrays or `data`/`records`/`items`/... arrays → one document per record |
| JSONL | streaming | Invalid lines skipped and reported with line numbers |
| HTML | BeautifulSoup + lxml | Rendered to markdown (headings, lists, tables, code, MathJax/MathML); scripts/styles always dropped; nav/site chrome optional |

**Tabular and record data.** With `tabular_mode = auto`, CSV/XLSX files that have a text-like column (`text`, `content`, `body`, ...) produce one document per row. Otherwise they become markdown tables in chunks of rows. Structured records are kept verbatim in `metadata.record`, so later phases can import existing SFT/DPO/evaluation datasets.

**No truncation.** Documents longer than `max_document_chars` are split at page, paragraph or code-fence-safe boundaries, never cut.

### Engines and OCR

- **Engine choice** is per job: `auto` (Docling if installed), `docling`, or the native engine. `auto` is resolved when the job is created, and the concrete engine plus Docling version are stored in the job config.
- **OCR:** with Docling, RapidOCR works out of the box. EasyOCR and Tesseract are used only if installed. With PyMuPDF, OCR needs [Tesseract](https://github.com/UB-Mannheim/tesseract/wiki) on `PATH`. Without OCR, scanned pages are detected and reported as warnings.
- **Memory:** each job runs Docling in one child process, so models load once per job and their memory is released afterwards. Only one Docling process runs at a time.

---

## API (Phases 1–8)

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/projects` | Create project (`name`, `description`, `target_model`, `training_objective`: `cpt`/`sft`/`dpo`/`evaluation`) |
| `GET` | `/api/projects` | List projects with file/document counts |
| `GET` | `/api/projects/{id}` | Project details |
| `POST` | `/api/projects/{id}/upload` | Multipart upload (`files`, multiple). Returns accepted and rejected files with reasons |
| `GET` | `/api/projects/{id}/files` | Source files with status, errors, warnings, extraction info |
| `POST` | `/api/projects/{id}/process` | Start a background processing job. Body: `{file_ids?, reprocess?, extraction?: {...}}` |
| `GET` | `/api/projects/{id}/jobs` | Job history |
| `GET` | `/api/jobs`, `/api/jobs/{id}` | Job status, per-stage status/stats, full config + hash |
| `POST` | `/api/jobs/{id}/cancel` | Stop a queued or running job at its next checkpoint (next file or document); finished work is kept |
| `GET` | `/api/projects/{id}/quality` | Quality overview: pipeline funnel, kept-length histogram, languages, rejections by rule, quality-signal quantiles, synthetic-pair scores, datasets, plain-language findings |
| `GET` | `/api/projects/{id}/report?format=md\|json` | Processing report download: sources with SHA-256, every job with engine, settings, config hash and timing, curation results, datasets with hold-outs, findings. Credentials are never included |
| `POST` | `/api/projects/{id}/curate` | Start a curation job. Body: `{engine?: auto/dpk/native, cleaning?, dedup?, filtering?}` (defaults in `/api/system/info`) |
| `GET` | `/api/projects/{id}/curation` | Kept / duplicate / rejected counts, rejections per rule, cleaning stats, skipped steps |
| `POST` | `/api/projects/{id}/datasets` | Start a dataset build. Body: `{name, format: cpt_text/sft_messages/sft_prompt_completion/sft_alpaca, target: mlx/hf/openai, source: curated/extracted, chunk_chars, system_prompt, fields, validation_fraction, test_fraction, seed, dedupe_rows}` |
| `GET` | `/api/projects/{id}/datasets` | Built datasets with split statistics, warnings and skipped documents |
| `GET` | `/api/datasets/{id}` | One dataset with sample rows, its README and configuration |
| `GET` | `/api/datasets/{id}/download` | The export as a zip |
| `DELETE` | `/api/datasets/{id}` | Delete a dataset and its files |
| `GET` | `/api/projects/{id}/documents` | Paginated documents with their curation verdict (`offset`, `limit`, `source_file_id`, `language`, `q`, `curation`: `kept`/`duplicate`/`rejected`/`uncurated`) |
| `GET` | `/api/documents/{id}` | Full document: extracted content, cleaned content, curation details, metadata, provenance |
| `GET` | `/api/stats` | Dashboard statistics |
| `GET` | `/api/system/info` | Supported formats, limits, optional capabilities, default options |
| `GET` | `/api/integrations` | Every framework: installed?, version, execution mode, stages, integration phase |

| `GET` / `PUT` | `/api/settings/llm` | Model connection: `mode` (`api`/`local`), provider, URL, model; `api_key` is write-only (`""` clears it) |
| `POST` | `/api/settings/llm/test` | One tiny chat request to the saved API or local model |
| `GET` | `/api/settings/llm/local-models` | Models the local server (Ollama / LM Studio) has |
| `POST` | `/api/projects/{id}/synthetic` | Start generation. Body: `{kind: qa/cot, source, connection: default/api/local, pairs_per_document, max_documents, min_document_chars, chunk_chars, temperature, judge, threshold, skip_documents_with_pairs}` |
| `GET` | `/api/projects/{id}/synthetic/summary` | Pairs by status and kind, average judge score |
| `GET` | `/api/projects/{id}/synthetic/pairs` | Review queue (`status`, `kind`, `q`, `min_rating`, `offset`, `limit`) |
| `PATCH` / `DELETE` | `/api/synthetic/pairs/{id}` | Approve / reject / restore (`status`) or edit question, answer, reasoning |
| `POST` | `/api/projects/{id}/synthetic/review` | Bulk: `{action: approve/reject/reset, status, min_rating, max_rating, ids}` |

Dataset builds take `synthetic: none/include/only` to add approved pairs.

**Preference (DPO) and evaluation datasets (Phase 5)** use the same `POST /api/projects/{id}/datasets`:

| `format` | Rows | Trainer |
|---|---|---|
| `dpo_standard` | `{prompt, chosen, rejected}` strings | TRL `DPOTrainer` / Unsloth (`target: hf`) |
| `dpo_conversational` | `prompt`, `chosen`, `rejected` as `{role, content}` message lists | TRL `DPOTrainer` / Unsloth (`target: hf`) |
| `eval_qa` | `{id, input, expected_output}`, one `test` split | any evaluation harness (`target: hf`) |

- **Preferences are never generated.** They come from imported records that already hold one (prompt/chosen/rejected fields, Anthropic HH transcripts, or chosen/rejected conversations with a shared beginning), or from synthetic pairs a reviewer corrected: the edit is `chosen`, the model's original answer `rejected`. MLX LM and managed APIs get no DPO export (mlx-lm has no DPO trainer).
- `fields.chosen` / `fields.rejected` (with `fields.instruction` for the prompt) override field detection.
**Training kits (Phase 7).** CorpusForge does not train models; it hands a dataset to a trainer as a ready-to-run kit:

| `GET` / `POST` | Path | |
|---|---|---|
| `GET` | `/api/training/presets` | Tested base models for MLX LM and Unsloth, by memory |
| `POST` | `/api/datasets/{id}/training-plan` | Preview: settings planned from the dataset's statistics, commands, warnings, config |
| `POST` | `/api/datasets/{id}/training-kit` | Download the kit zip. Body: `{memory_gb, base_model?, epochs?, learning_rate?, lora_rank?, max_seq_length?, eval_dataset_id?, export_gguf, model_name}` |
| `GET` | `/api/projects/{id}/scale` | Corpus size and whether DataTrove (Phase 6) is now worth adding |

- **MLX kit** (dataset target `mlx`, Apple Silicon Mac): `lora_config.yaml` in mlx-lm's own format, `train.sh` (installs mlx-lm 0.32.2 and trains), `export.sh` (fuse → GGUF → `ollama create`), `evaluate.sh` with an evaluation set.
- **Unsloth kit** (dataset target `hf`, NVIDIA): `train.py` (Unsloth if present, else TRL + PEFT, which also runs on an Apple GPU or CPU), `colab.ipynb` for a free Colab/Kaggle T4, requirements files, `evaluate.py`. DPO datasets train with TRL's `DPOTrainer`.
- Settings come from the data: sequence length from the 95th-percentile row, iterations from rows × epochs, batch size and LoRA layers from the stated memory; warnings for too-big models, truncated rows, tiny datasets and model licenses.
- Verified: on this Windows laptop the TRL route trained SFT and DPO kits and scored an adapter on CPU; the `macOS (Apple Silicon)` workflow trains a sample MLX kit, generates, evaluates and exports it to GGUF on a Mac, and runs the TRL route there. The Unsloth route itself needs an NVIDIA GPU and was not run here.
- `python backend/scripts/make_sample_kit.py --out kits` builds sample kits from built-in sample data, to try a kit without your own.

- **Hold-out:** documents and synthetic pairs used in an evaluation set are left out of later training builds of the project (`exclude_held_out`, default on; skipped rows are counted as `held_out`). Deleting the evaluation set releases them. Datasets built earlier are not changed.

---

## Configuration

Environment variables (or `backend/.env`), all prefixed with `CORPUSFORGE_`:

| Variable | Default | Purpose |
|---|---|---|
| `CORPUSFORGE_DATA_DIR` | `backend/data` | Root for DB, storage, temp files |
| `CORPUSFORGE_DATABASE_URL` | SQLite in data dir | SQLAlchemy URL |
| `CORPUSFORGE_MAX_FILE_BYTES` | 512 MB | Per-file upload limit |
| `CORPUSFORGE_MAX_REQUEST_BYTES` | 2 GB | Per-request limit (Content-Length) |
| `CORPUSFORGE_MAX_FILES_PER_UPLOAD` | 100 | Files per upload request |
| `CORPUSFORGE_MAX_JSON_FILE_BYTES` | 256 MB | Above this, JSON must be converted to JSONL |
| `CORPUSFORGE_WORKER_THREADS` | 2 | Background job concurrency |
| `CORPUSFORGE_ENGINES_DIR` | `backend/engines` | Isolated framework environments |
| `CORPUSFORGE_DOCLING_TIMEOUT_SECONDS` | 3600 | Time limit for one Docling batch |
| `CORPUSFORGE_DOCLING_NUM_THREADS` | 4 | CPU threads for Docling models |
| `CORPUSFORGE_SCALE_SUGGEST_CHARS` | 2000000000 | Suggest DataTrove (Phase 6) above this much extracted text |
| `CORPUSFORGE_SCALE_SUGGEST_DOCUMENTS` | 500000 | ... or above this many documents |
| `CORPUSFORGE_SCALE_SUGGEST_CURATION_SECONDS` | 3600 | ... or when the last curation took longer |
| `CORPUSFORGE_DOCLING_DEVICE` | auto | `auto` (Apple GPU on Apple Silicon Macs, CUDA on NVIDIA, else CPU), `cpu`, `mps` or `cuda` |
| `CORPUSFORGE_DPK_TIMEOUT_SECONDS` | 3600 | Time limit for one IBM Data Prep Kit curation run |
| `CORPUSFORGE_SDK_TIMEOUT_SECONDS` | 21600 | Time limit for one synthetic-generation run (local CPU models are slow) |
| `CORPUSFORGE_LLM_API_KEY` | unset | API key for synthetic generation; overrides the key saved in Settings |
| `CORPUSFORGE_SYNC_JOBS` | false | Run jobs inline (tests/debugging) |
| `CORPUSFORGE_CORS_ORIGINS` | `["http://localhost:5173", ...]` | JSON list |
| `CORPUSFORGE_LOG_LEVEL` | INFO | Logging level |

---

## Safety and data integrity

- **Raw files are never modified:** they are stored read-only under server-generated keys, the storage layer refuses to overwrite, and every job re-verifies size + SHA-256 before extracting.
- **Upload validation:** extension allow-list, declared-MIME sanity check, magic-byte sniffing (executables, archives and images disguised as text are rejected), OOXML container inspection, encrypted-document detection, zip-bomb guard (expanded size and compression ratio), size limits enforced while streaming.
- **Path traversal:** client filenames are only used for display. Storage keys are validated and resolved under the storage root.
- **Failure isolation:** a corrupted file fails on its own with a readable error. Other files in the job still complete (`completed_with_errors`).
- **Atomic outputs:** extraction artifacts are written to a temp file and swapped in only on success. Document index rows are replaced in one short transaction.
- **Reproducibility:** each job persists its full configuration, a config hash and the app version. Each document records its extractor, extractor version, config hash and source checksum.
- **Duplicate uploads:** identical content uploaded twice to the same project is rejected with a reference to the existing file.

## Background jobs

Jobs are persisted in SQLite, and the executor only receives a job ID. The default `ThreadPoolJobQueue` needs no extra infrastructure and works on Windows. A Celery or RQ implementation can be dropped in behind `workers.job_queue.JobQueue` for multi-node deployments. Jobs interrupted by a server restart are marked failed on startup. A running job can be cancelled from the project page (or `POST /api/jobs/{id}/cancel`): it stops at its next checkpoint; files already extracted stay extracted, and synthetic pairs from documents already finished are kept for review.

---

## Hardware

CorpusForge itself needs **no GPU**: extraction, cleaning, dedup, filtering and dataset export all run on a CPU, and optional synthetic generation uses a cloud API or a small local model (Ollama runs on a CPU, or on the GPU of an Apple Silicon Mac) (Windows, macOS including Apple Silicon, or Linux). Training the model happens outside the tool, on whichever route suits you:

| Route | Hardware | Typical use |
|---|---|---|
| **MLX LM** (`mlx_lm.lora`) | Apple Silicon Mac. Unified memory sets the size: roughly 16 GB → up to ~3–4B (7B 4-bit at a squeeze), 24–32 GB → 7–8B, 64 GB+ → 13B+ (LoRA/QLoRA) | Local SFT; small CPT runs |
| **Unsloth / TRL** | NVIDIA GPU: local, free Colab/Kaggle T4, or rented A100/H100 (RunPod, Lambda, Modal, SageMaker) | SFT, CPT, DPO at any scale |
| **Managed fine-tuning APIs** | None (provider's cloud) | Upload the exported JSONL and train |

Fine-tuned models can then run locally (no NVIDIA needed) with Ollama, LM Studio or llama.cpp after conversion to GGUF, or with MLX on a Mac.

---

## Roadmap

Updated for the framework-orchestration architecture (see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)).

| Phase | Scope | Status |
|---|---|---|
| 1 | Inspect & re-architect; adapter layer; **Docling** integration; end-to-end ingestion | ✅ Done |
| 2 | **IBM Data Prep Kit** (exact + fuzzy dedup, doc quality, repetition, language ID, rule filter) + custom normalization/cleaning with before/after view | ✅ Done (PII redaction deferred, see ARCHITECTURE.md) |
| 3 | **Hugging Face Datasets**: CPT and SFT (Alpaca, messages, prompt/completion) formatting, validation, splits, JSONL/Parquet export, with presets for MLX LM (Mac), Unsloth/TRL (NVIDIA) and managed fine-tuning APIs | ✅ Done |
| 4 | **Meta Synthetic Data Kit**: optional QA/instruction generation with a human review queue | ✅ Done |
| 5 | DPO (real preference sources only) and evaluation datasets, held out of training builds | ✅ Done |
| 6 | **DataTrove** as an optional large-scale engine | Deferred: CorpusForge suggests it when a project grows past ~2 GB of text, 500k documents or a 1-hour curation |
| 7 | Training hand-off: **MLX LM** configs for Apple Silicon Macs and **Unsloth** configs for NVIDIA GPUs (local or cloud); fuse/convert steps to run the result in Ollama / LM Studio; evaluation scripts | ✅ Done |
| 8 | Quality dashboard, processing report download, hardening (job cancel, review fixes), docs | ✅ Done |
