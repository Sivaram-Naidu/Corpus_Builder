export type TrainingObjective = 'cpt' | 'sft' | 'dpo' | 'evaluation'

export interface Project {
  id: string
  name: string
  description: string
  target_model: string
  training_objective: TrainingObjective
  created_at: string
  updated_at: string
  file_count: number
  processed_file_count: number
  failed_file_count: number
  document_count: number
}

export interface ProjectCreate {
  name: string
  description: string
  target_model: string
  training_objective: TrainingObjective
}

export type FileStatus = 'uploaded' | 'processing' | 'extracted' | 'failed'

export interface ExtractionInfo {
  extractor?: string
  extractor_version?: string
  document_count?: number
  total_chars?: number
  skipped_empty?: number
  warnings?: string[]
  languages?: Record<string, number>
  job_id?: string
  config_hash?: string
}

export interface SourceFile {
  id: string
  project_id: string
  original_filename: string
  extension: string
  format: string
  mime_type: string
  declared_mime_type: string | null
  encoding: string | null
  size_bytes: number
  sha256: string
  status: FileStatus
  error: string | null
  document_count: number
  extraction_info: ExtractionInfo
  uploaded_at: string
  processed_at: string | null
}

export interface UploadRejection {
  filename: string
  error: string
}

export interface UploadResponse {
  accepted: SourceFile[]
  rejected: UploadRejection[]
}

export type StageStatus =
  | 'pending'
  | 'running'
  | 'completed'
  | 'completed_with_errors'
  | 'failed'
  | 'skipped'

export interface JobStage {
  name: string
  label: string
  status: StageStatus
  message: string | null
  started_at: string | null
  finished_at: string | null
  stats: Record<string, unknown>
}

export type JobStatus = 'queued' | 'running' | 'completed' | 'completed_with_errors' | 'failed'

export interface Job {
  id: string
  project_id: string | null
  project_name: string | null
  job_type: string
  status: JobStatus
  current_stage: string | null
  progress: number
  message: string | null
  error: string | null
  config: Record<string, unknown>
  config_hash: string
  stages: JobStage[]
  result: Record<string, unknown>
  app_version: string
  cancel_requested?: boolean
  created_at: string
  started_at: string | null
  finished_at: string | null
}

export interface DocumentSummary {
  id: string
  project_id: string
  source_file_id: string
  source_file: string
  job_id: string | null
  sequence: number
  format: string
  title: string | null
  char_count: number
  word_count: number
  language: string | null
  language_confidence: number | null
  page_start: number | null
  page_end: number | null
  preview: string
  metadata: Record<string, unknown>
  created_at: string
  curation: CurationInfo | null
}

export type CurationStatus = 'kept' | 'duplicate' | 'rejected'

export interface CurationInfo {
  job_id: string
  status: CurationStatus
  reasons: string[]
  reason_labels: string[]
  duplicate_of: string | null
  dedup_method: 'exact' | 'fuzzy' | null
  char_count: number
  word_count: number
  lines_removed: number
  language: string | null
  language_score: number | null
}

export interface CurationDetails {
  status: CurationStatus
  reasons: string[]
  duplicate_of: string | null
  dedup_method: string | null
  lines_removed: number
  lines_removed_by_rule: Record<string, number>
  removed_samples: string[]
  language: string | null
  language_score: number | null
  signals: Record<string, number | string | boolean>
}

export interface DocumentDetail extends DocumentSummary {
  content: string
  full_metadata: Record<string, unknown>
  provenance: Record<string, unknown>
  cleaned_content: string | null
  curation_details: CurationDetails | null
}

export interface Paginated<T> {
  items: T[]
  total: number
  offset: number
  limit: number
}

export interface ExtractionOptions {
  pdf_engine: 'auto' | 'docling' | 'pymupdf'
  docx_engine: 'auto' | 'docling' | 'python-docx'
  enable_ocr: boolean
  ocr_engine: 'auto' | 'rapidocr' | 'easyocr' | 'tesseract'
  docling_table_mode: 'accurate' | 'fast'
  docling_document_timeout: number | null
  ocr_language: string
  ocr_min_chars_per_page: number
  extract_tables: boolean
  html_remove_boilerplate: boolean
  tabular_mode: 'auto' | 'rows' | 'table'
  text_column: string | null
  json_text_field: string | null
  table_rows_per_document: number
  max_document_chars: number
  detect_language: boolean
}

export interface ProcessRequest {
  file_ids?: string[] | null
  reprocess?: boolean
  extraction?: ExtractionOptions
}

export interface CleaningOptions {
  fix_unicode: boolean
  remove_control_chars: boolean
  normalize_whitespace: boolean
  remove_boilerplate: boolean
  custom_patterns: string[]
}

export interface DedupOptions {
  exact: boolean
  fuzzy: boolean
  fuzzy_threshold: number
  word_shingle_size: number
}

export interface FilterOptions {
  max_replacement_char_ratio: number | null
  min_words: number | null
  max_words: number | null
  max_symbol_to_word_ratio: number | null
  max_ellipsis_line_ratio: number | null
  max_bullet_point_ratio: number | null
  min_alphabet_word_ratio: number | null
  max_duplicate_line_fraction: number | null
  max_duplicate_ngram_fraction: number | null
  reject_lorem_ipsum: boolean
  reject_bad_words: boolean
  languages: string[]
  min_language_score: number | null
  quality_language: 'en' | 'ja' | 'de' | 'es' | 'fr'
}

export interface CurationRequest {
  engine: 'auto' | 'dpk' | 'native'
  cleaning: CleaningOptions
  dedup: DedupOptions
  filtering: FilterOptions
}

export interface RuleCount {
  id: string
  label: string
  count: number
}

export interface SkippedStep {
  id: string
  label: string
  reason: string
}

export interface CurationSummary {
  curated: boolean
  job_id: string | null
  engine: 'dpk' | 'native' | null
  finished_at: string | null
  total_documents: number
  curated_documents: number
  not_curated: number
  kept: number
  duplicates: number
  rejected: number
  duplicates_by_method: Record<string, number>
  rejected_by_rule: RuleCount[]
  kept_characters: number
  kept_languages: Record<string, number>
  lines_removed: number
  lines_removed_by_rule: Record<string, number>
  skipped: SkippedStep[]
  rules: { id: string; label: string }[]
  latest_job: Job | null
}

export interface DashboardStats {
  total_projects: number
  uploaded_files: number
  processed_files: number
  failed_files: number
  extracted_documents: number
  total_characters: number
  generated_datasets: number
  synthetic_pairs: number
  files_by_format: Record<string, number>
  recent_jobs: Job[]
  scale_suggestions: ScaleSuggestion[]
}

export interface SystemInfo {
  app_name: string
  version: string
  supported_formats: { extension: string; format: string }[]
  max_file_bytes: number
  max_files_per_upload: number
  capabilities: {
    docling: boolean
    docling_version: string | null
    docling_ocr_engines: string[]
    tesseract: boolean
    dpk: boolean
    dpk_version: string | null
    hf_datasets: boolean
    hf_datasets_version: string | null
    synthetic_data_kit: boolean
    synthetic_data_kit_version: string | null
  }
  extraction_defaults: ExtractionOptions
  curation_defaults: CurationRequest
  dataset_defaults: DatasetRequest
  dataset_options: DatasetOptions
  synthetic_defaults: SyntheticRequest
  synthetic_kinds: Record<SyntheticKind, string>
}

export interface FrameworkStatus {
  name: string
  display_name: string
  available: boolean
  integrated: boolean
  mode: 'in-process' | 'isolated-env' | 'not-installed' | 'generated-kit'
  version: string | null
  stages: string[]
  message: string | null
  install_hint: string | null
  docs_url: string | null
  phase: string | null
  details: Record<string, unknown>
}

// --- Phase 3: datasets -------------------------------------------------------

export type DatasetFormat =
  | 'cpt_text' | 'sft_messages' | 'sft_prompt_completion' | 'sft_alpaca'
  | 'dpo_standard' | 'dpo_conversational' | 'eval_qa'
export type ExportTarget = 'mlx' | 'hf' | 'openai'

export interface FieldMapping {
  instruction: string | null
  input: string | null
  output: string | null
  chosen: string | null
  rejected: string | null
}

export interface DatasetRequest {
  name: string
  format: DatasetFormat
  target: ExportTarget
  source: 'curated' | 'extracted'
  synthetic: 'none' | 'include' | 'only'
  chunk_chars: number
  min_chars: number
  system_prompt: string | null
  fields: FieldMapping
  validation_fraction: number
  test_fraction: number
  seed: number
  dedupe_rows: boolean
  exclude_held_out: boolean
}

export interface DatasetOptions {
  formats: Record<DatasetFormat, string>
  targets: Record<ExportTarget, string>
  target_formats: Record<ExportTarget, DatasetFormat[]>
}

export interface SplitStats {
  rows: number
  documents: number
  chars: number
  est_tokens: number
  avg_chars?: number
  p95_chars?: number
  max_chars?: number
  rows_over_2048_tokens?: number
}

export interface DatasetSummary {
  id: string
  project_id: string
  job_id: string
  name: string
  format: DatasetFormat
  format_label: string
  target: ExportTarget
  target_label: string
  source: 'curated' | 'extracted'
  row_count: number
  splits: Record<string, SplitStats>
  split_files: Record<string, string>
  warnings: string[]
  skipped: Record<string, number>
  skipped_labels: Record<string, string>
  detected_fields: Record<string, number>
  files: string[]
  created_at: string
  download_url: string
  held_out_documents: number
  held_out_pairs: number
  held_out_skipped: number
}

export interface DatasetDetail extends DatasetSummary {
  config: DatasetRequest
  config_hash: string
  samples: Record<string, Record<string, unknown>[]>
  readme: string | null
}

// --- Phase 4: synthetic data ----------------------------------------------------

export type LlmMode = 'api' | 'local'
export type ApiProvider = 'openai' | 'groq' | 'openrouter' | 'together' | 'custom'

export interface LlmSettings {
  mode: LlmMode
  api_provider: ApiProvider
  api_base_url: string
  api_model: string
  has_api_key: boolean
  api_key_hint: string | null
  api_key_from_env: boolean
  local_base_url: string
  local_model: string
  updated_at: string | null
  presets: Record<ApiProvider, { label: string; base_url: string; model: string }>
  local_defaults: { base_url: string; model: string }
  configured: boolean
}

export type LlmSettingsUpdate = Partial<{
  mode: LlmMode
  api_provider: ApiProvider
  api_base_url: string
  api_model: string
  api_key: string
  local_base_url: string
  local_model: string
}>

export interface LlmTestResult {
  ok: boolean
  mode: LlmMode
  model: string
  base_url: string
  seconds: number | null
  reply: string | null
  error: string | null
}

export interface LocalModels {
  reachable: boolean
  base_url: string
  models: string[]
  error: string | null
}

export type SyntheticKind = 'qa' | 'cot'
export type PairStatus = 'pending' | 'approved' | 'rejected'

export interface SyntheticRequest {
  kind: SyntheticKind
  source: 'curated' | 'extracted'
  connection: 'default' | 'api' | 'local'
  pairs_per_document: number
  max_documents: number
  min_document_chars: number
  chunk_chars: number
  temperature: number
  judge: boolean
  threshold: number
  skip_documents_with_pairs: boolean
}

export interface SyntheticPair {
  id: string
  project_id: string
  job_id: string
  document_id: string | null
  source_file: string
  source_title: string
  kind: SyntheticKind
  question: string
  answer: string
  reasoning: string | null
  original_answer: string | null
  original_reasoning: string | null
  rating: number | null
  status: PairStatus
  review_note: string | null
  edited: boolean
  model: string
  created_at: string
  reviewed_at: string | null
}

export interface SyntheticSummary {
  total: number
  by_status: Record<PairStatus, number>
  by_kind: Record<string, number>
  average_rating: number | null
  unrated: number
  documents: number
  corrected_approved: number
  last_job_id: string | null
  last_generated_at: string | null
}

export type PairUpdate = Partial<{ status: PairStatus; question: string; answer: string; reasoning: string | null }>

export interface BulkReview {
  action: 'approve' | 'reject' | 'reset'
  status: PairStatus | null
  min_rating?: number | null
  max_rating?: number | null
  ids?: string[]
}

// Phase 6 suggestion: project size
export interface ScaleAdvice {
  documents: number
  characters: number
  last_curation_seconds: number | null
  suggest_datatrove: boolean
  approaching: boolean
  reasons: string[]
  thresholds: Record<string, number>
  advice: string | null
}
export interface ScaleSuggestion {
  project_id: string
  project_name: string
  reasons: string[]
}

// Phase 7: training hand-off
export type Trainer = 'mlx' | 'unsloth'
export interface ModelPreset {
  id: string
  label: string
  family: string
  min_memory_gb: number
  license: string
  hf_model: string | null
}
export interface TrainingPresets {
  mlx: ModelPreset[]
  unsloth: ModelPreset[]
  memory_options: number[]
}
export interface TrainingKitRequest {
  trainer?: Trainer | null
  base_model?: string | null
  memory_gb: number
  epochs?: number | null
  learning_rate?: number | null
  lora_rank?: number | null
  max_seq_length?: number | null
  eval_dataset_id?: string | null
  export_gguf: boolean
  model_name: string
}
export interface TrainingPlan {
  trainer: Trainer
  trainer_label: string
  kind: 'cpt' | 'sft' | 'dpo'
  base_model: string
  model_family: string
  settings: Record<string, number | string | boolean | null>
  commands: string[]
  files: string[]
  warnings: string[]
  config_preview: string
}

// Phase 8: quality overview and processing report
export type FindingSeverity = 'critical' | 'warning' | 'info' | 'good'
export interface QualityFinding { severity: FindingSeverity; title: string; detail: string }
export interface CountBin { label: string; count: number }
export interface SignalQuantiles { n: number; p10: number; median: number; p90: number }
export interface ProjectQuality {
  funnel: { stage: string; count: number }[]
  curated: boolean
  totals: {
    files: number; documents: number; characters: number; kept: number; duplicates: number; rejected: number
    not_curated: number; kept_characters: number; lines_removed: number
  }
  lengths: { histogram: CountBin[]; median: number; p95: number }
  languages: { language: string; count: number; mean_score: number }[]
  rejected_by_rule: { id: string; label: string; count: number }[]
  duplicates_by_method: Record<string, number>
  signals: { signal: string; kept: SignalQuantiles | null; rejected: SignalQuantiles | null }[]
  synthetic: { by_status: Record<string, number>; rated: number; mean_rating: number | null; rating_histogram: CountBin[] }
  datasets: { id: string; name: string; format: string; format_label: string; target: string; rows: number
              created_at: string; est_tokens: number; warnings: number }[]
  findings: QualityFinding[]
}
