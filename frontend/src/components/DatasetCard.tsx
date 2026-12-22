import { Download, Eye, GraduationCap, Hammer, Trash2, TriangleAlert, X } from 'lucide-react'
import { useId, useState } from 'react'
import { useApi } from '../hooks/useApi'
import { useModal } from '../hooks/useModal'
import { api, errorMessage } from '../services/api'
import type { DatasetFormat, DatasetRequest, DatasetSummary, ExportTarget, SystemInfo } from '../types'
import { formatDate, formatNumber } from '../utils/format'
import { NumberField } from './NumberField'
import { TrainingKitModal } from './TrainingKitModal'
import { Button, Card, CardHeader, ErrorBanner, Spinner, Toggle, cx, inputClass } from './ui'

const TARGET_HINTS: Record<ExportTarget, string> = {
  mlx: 'train.jsonl / valid.jsonl / test.jsonl for mlx_lm.lora on an Apple Silicon Mac. No NVIDIA GPU needed.',
  hf: 'Parquet + JSONL for Hugging Face Datasets, TRL and Unsloth on an NVIDIA GPU (local, Colab, Kaggle or rented).',
  openai: 'Chat-format JSONL to upload to a managed fine-tuning API. No GPU needed.',
}
const SPLIT_LABEL: Record<string, string> = { train: 'train', validation: 'validation', test: 'test' }
type Kind = 'cpt' | 'sft' | 'dpo' | 'eval'
const kindOf = (f: DatasetFormat): Kind =>
  f === 'cpt_text' ? 'cpt' : f.startsWith('dpo_') ? 'dpo' : f === 'eval_qa' ? 'eval' : 'sft'
const FORMAT_HINTS: Record<Kind, string> = {
  cpt: 'One text record per document; long documents are split at paragraph boundaries.',
  sft: 'Uses question/answer (or instruction/output, prompt/response) fields of CSV/XLSX rows and JSON/JSONL records, or chats already in messages format.',
  dpo: 'Real preferences only: records with prompt, chosen and rejected fields (TRL, Anthropic HH or UltraFeedback style), or synthetic pairs you corrected. For TRL DPOTrainer / Unsloth on an NVIDIA GPU.',
  eval: 'Held-out questions with reference answers (id / input / expected_output). Its documents and pairs are left out of later training builds.',
}
const FIELD_INPUTS: Record<'sft' | 'dpo' | 'eval', { key: keyof DatasetRequest['fields']; placeholder: string }[]> = {
  sft: [{ key: 'instruction', placeholder: 'prompt: auto' }, { key: 'input', placeholder: 'context: auto' }, { key: 'output', placeholder: 'response: auto' }],
  dpo: [{ key: 'instruction', placeholder: 'prompt: auto' }, { key: 'chosen', placeholder: 'chosen: auto' }, { key: 'rejected', placeholder: 'rejected: auto' }],
  eval: [{ key: 'instruction', placeholder: 'question: auto' }, { key: 'input', placeholder: 'context: auto' }, { key: 'output', placeholder: 'expected answer: auto' }],
}

interface Props {
  projectId: string
  value?: DatasetRequest
  onChange: (value: DatasetRequest) => void
  system?: SystemInfo
  busy: boolean
  starting: boolean
  canBuild: boolean
  curated: boolean
  refreshKey: number
  /** Bumped when synthetic pairs are reviewed, to refresh the approved count. */
  syntheticKey?: number
  onBuild: () => void
  onError: (message: string) => void
}

/** Datasets a training kit can be made for (see backend services/training/kit.py). */
const trainable = (ds: DatasetSummary) => ds.format !== 'eval_qa' && ds.format !== 'sft_alpaca' && ds.target !== 'openai'

export function DatasetCard({ projectId, value, onChange, system, busy, starting, canBuild, curated, refreshKey, syntheticKey, onBuild, onError }: Props) {
  const datasets = useApi(() => api.listDatasets(projectId), [projectId, refreshKey])
  const synthetic = useApi(() => api.syntheticSummary(projectId), [projectId, refreshKey, syntheticKey])
  const [previewId, setPreviewId] = useState<string | null>(null)
  const [kitFor, setKitFor] = useState<DatasetSummary | null>(null)
  const [deleting, setDeleting] = useState<string | null>(null)
  const options = system?.dataset_options
  const kind: Kind = value ? kindOf(value.format) : 'cpt'
  const sft = kind !== 'cpt'

  const set = <K extends keyof DatasetRequest>(key: K, v: DatasetRequest[K]) => value && onChange({ ...value, [key]: v })
  const setTarget = (target: ExportTarget) => {
    if (!value || !options) return
    const allowed = options.target_formats[target]
    const format = allowed.includes(value.format) ? value.format : allowed[0]
    onChange({ ...value, target, format, synthetic: format === 'cpt_text' ? 'none' : value.synthetic })
  }
  const setFormat = (format: DatasetFormat) =>
    value && onChange({ ...value, format, synthetic: format === 'cpt_text' ? 'none' : value.synthetic })
  const approved = synthetic.data?.by_status.approved ?? 0
  // Preference rows need a correction; the summary counts approved pairs, so fetch the corrected ones.
  const corrected = useApi(
    () => (kind === 'dpo' ? api.listPairs(projectId, { status: 'approved', limit: 200 }) : Promise.resolve(null)),
    [projectId, refreshKey, syntheticKey, kind],
  )
  const usable = kind === 'dpo'
    ? (corrected.data?.items.filter((p) => p.original_answer !== null).length ?? 0)
    : approved
  const heldOut = (datasets.data ?? []).filter((d) => d.format === 'eval_qa').length

  const remove = async (ds: DatasetSummary) => {
    if (!window.confirm(`Delete dataset "${ds.name}" and its files?`)) return
    setDeleting(ds.id)
    try {
      await api.deleteDataset(ds.id)
      await datasets.reload()
    } catch (err) {
      onError(errorMessage(err))
    } finally {
      setDeleting(null)
    }
  }

  return (
    <Card>
      <CardHeader
        title="Build a training dataset"
        description="Formats documents for continued pre-training or instruction tuning, validates them with Hugging Face Datasets, splits them by document and exports them for your trainer."
        action={
          <Button onClick={onBuild} loading={starting} disabled={busy || !value || !canBuild}>
            <Hammer className="h-4 w-4" /> Build dataset
          </Button>
        }
      />
      <div className="space-y-6 p-5">
        {value && options && (
          <fieldset disabled={busy} className="grid gap-x-6 gap-y-4 md:grid-cols-2">
            <div>
              <label className="mb-1 block text-sm font-medium text-slate-700" htmlFor="ds-name">Name</label>
              <input id="ds-name" className={inputClass} value={value.name} maxLength={100}
                onChange={(e) => set('name', e.target.value)} />
            </div>
            <div>
              <label className="mb-1 block text-sm font-medium text-slate-700" htmlFor="ds-source">Documents</label>
              <select id="ds-source" className={inputClass} value={value.source}
                onChange={(e) => set('source', e.target.value as DatasetRequest['source'])}>
                <option value="curated">Kept by curation (cleaned, recommended)</option>
                <option value="extracted">All extracted documents (not curated)</option>
              </select>
              {value.source === 'curated' && !curated && (
                <p className="mt-1 text-xs text-amber-700">Run curation first, or choose all extracted documents.</p>
              )}
            </div>
            <div>
              <label className="mb-1 block text-sm font-medium text-slate-700" htmlFor="ds-target">Train with</label>
              <select id="ds-target" className={inputClass} value={value.target}
                onChange={(e) => setTarget(e.target.value as ExportTarget)}>
                {(Object.keys(options.targets) as ExportTarget[]).map((t) => (
                  <option key={t} value={t}>{options.targets[t]}</option>
                ))}
              </select>
              <p className="mt-1 text-xs text-slate-500">{TARGET_HINTS[value.target]}</p>
            </div>
            <div>
              <label className="mb-1 block text-sm font-medium text-slate-700" htmlFor="ds-format">Format</label>
              <select id="ds-format" className={inputClass} value={value.format}
                onChange={(e) => setFormat(e.target.value as DatasetFormat)}>
                {options.target_formats[value.target].map((f) => (
                  <option key={f} value={f}>{options.formats[f]}</option>
                ))}
              </select>
              <p className="mt-1 text-xs text-slate-500">{FORMAT_HINTS[kind]}</p>
            </div>

            {sft && (
              <div>
                <label className="mb-1 block text-sm font-medium text-slate-700" htmlFor="ds-synthetic">Synthetic pairs</label>
                <select id="ds-synthetic" className={inputClass} value={value.synthetic}
                  onFocus={() => void synthetic.reload()}
                  onChange={(e) => set('synthetic', e.target.value as DatasetRequest['synthetic'])}>
                  <option value="none">Leave out</option>
                  <option value="include">{kind === 'dpo' ? 'Add corrected pairs' : 'Add approved pairs'} ({formatNumber(usable)})</option>
                  <option value="only">{kind === 'dpo' ? 'Corrected pairs only' : 'Approved pairs only'} ({formatNumber(usable)})</option>
                </select>
                <p className={cx('mt-1 text-xs', value.synthetic !== 'none' && usable === 0 ? 'text-amber-700' : 'text-slate-500')}>
                  {value.synthetic !== 'none' && usable === 0
                    ? kind === 'dpo'
                      ? 'No corrected pairs yet: edit a model answer in Synthetic Q&A and approve it.'
                      : 'No approved pairs yet: approve some in Synthetic Q&A above.'
                    : kind === 'dpo'
                      ? 'Approved pairs you edited: your edit is “chosen”, the model’s original “rejected”.'
                      : 'Pairs approved in the Synthetic Q&A review queue. They follow their source document into the same split.'}
                </p>
              </div>
            )}
            {value.format === 'cpt_text' && (
              <div>
                <label className="mb-1 block text-sm font-medium text-slate-700">Max characters per row</label>
                <NumberField value={value.chunk_chars} onChange={(v) => set('chunk_chars', v)} min={500} max={200_000}
                  integer step={500} aria-label="Max characters per row" />
                <p className="mt-1 text-xs text-slate-500">≈ {formatNumber(Math.round(value.chunk_chars / 4))} tokens.</p>
              </div>
            )}
            {value.format === 'sft_messages' && (
              <div className="md:col-span-2">
                <label className="mb-1 block text-sm font-medium text-slate-700" htmlFor="ds-system">System prompt (optional)</label>
                <textarea id="ds-system" className={cx(inputClass, 'min-h-16')} maxLength={4000}
                  value={value.system_prompt ?? ''} placeholder="e.g. You are a helpful AWS expert."
                  onChange={(e) => set('system_prompt', e.target.value || null)} />
              </div>
            )}
            {sft && (
              <div className="md:col-span-2">
                <span className="mb-1 block text-sm font-medium text-slate-700">Field names (leave empty to detect)</span>
                <div className="grid grid-cols-3 gap-3">
                  {FIELD_INPUTS[kind as 'sft' | 'dpo' | 'eval'].map(({ key, placeholder }) => (
                    <input key={key} className={inputClass} maxLength={200} aria-label={`${placeholder.split(':')[0]} field`}
                      placeholder={placeholder} value={value.fields[key] ?? ''}
                      onChange={(e) => set('fields', { ...value.fields, [key]: e.target.value.trim() || null })} />
                  ))}
                </div>
              </div>
            )}

            {kind !== 'eval' && <div className="grid grid-cols-3 gap-3 md:col-span-2">
              <div>
                <label className="mb-1 block text-sm font-medium text-slate-700">Validation %</label>
                <NumberField value={Math.round(value.validation_fraction * 100)} min={0} max={50} integer
                  onChange={(v) => set('validation_fraction', v / 100)} aria-label="Validation percent" />
              </div>
              <div>
                <label className="mb-1 block text-sm font-medium text-slate-700">Test %</label>
                <NumberField value={Math.round(value.test_fraction * 100)} min={0} max={50} integer
                  onChange={(v) => set('test_fraction', v / 100)} aria-label="Test percent" />
              </div>
              <div>
                <label className="mb-1 block text-sm font-medium text-slate-700">Seed</label>
                <NumberField value={value.seed} min={0} max={2_147_483_647} integer
                  onChange={(v) => set('seed', v)} aria-label="Seed" />
              </div>
            </div>}
            <div className="space-y-3 md:col-span-2">
              <Toggle checked={value.dedupe_rows} onChange={(v) => set('dedupe_rows', v)}
                label="Drop rows that are exact copies of an earlier row" />
              {kind !== 'eval' && (
                <Toggle checked={value.exclude_held_out} onChange={(v) => set('exclude_held_out', v)}
                  label="Leave out documents and pairs used in evaluation sets"
                  description={heldOut > 0
                    ? `${formatNumber(heldOut)} evaluation set(s) in this project. Keeps the model from being tested on what it trained on.`
                    : 'No evaluation sets yet in this project.'} />
              )}
            </div>
          </fieldset>
        )}

        <div>
          <h4 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500">Built datasets</h4>
          {datasets.error && <ErrorBanner message={datasets.error} />}
          {datasets.loading && !datasets.data && <Spinner />}
          {datasets.data?.length === 0 && <p className="text-sm text-slate-500">No datasets yet.</p>}
          <ul className="space-y-3">
            {datasets.data?.map((ds) => (
              <li key={ds.id} className="rounded-lg border border-slate-200 p-4">
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div className="min-w-0">
                    <p className="font-medium text-slate-900">{ds.name}</p>
                    <p className="text-xs text-slate-500">
                      {ds.format_label} · {ds.target_label} · {formatDate(ds.created_at)}
                    </p>
                  </div>
                  <div className="flex flex-wrap gap-2">
                    <Button variant="ghost" onClick={() => setPreviewId(ds.id)}>
                      <Eye className="h-4 w-4" /> Preview
                    </Button>
                    {trainable(ds) && (
                      <Button variant="secondary" onClick={() => setKitFor(ds)} aria-label={`Training kit for ${ds.name}`}>
                        <GraduationCap className="h-4 w-4" /> Train
                      </Button>
                    )}
                    <a href={api.datasetDownloadUrl(ds.id)} download
                      className="inline-flex items-center gap-2 rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50">
                      <Download className="h-4 w-4" /> Download
                    </a>
                    <Button variant="ghost" onClick={() => void remove(ds)} loading={deleting === ds.id}
                      aria-label={`Delete ${ds.name}`}>
                      <Trash2 className="h-4 w-4" />
                    </Button>
                  </div>
                </div>
                <div className="mt-3 flex flex-wrap gap-2 text-xs">
                  {Object.entries(ds.splits).filter(([, s]) => s.rows > 0).map(([split, s]) => (
                    <span key={split} className="rounded-full bg-slate-100 px-2.5 py-1 text-slate-700">
                      {SPLIT_LABEL[split] ?? split}: <b className="tabular-nums">{formatNumber(s.rows)}</b> rows ·{' '}
                      ~{formatNumber(s.est_tokens)} tokens
                    </span>
                  ))}
                </div>
                {Object.keys(ds.detected_fields).length > 0 && (
                  <p className="mt-2 text-xs text-slate-500">
                    Fields used: {Object.entries(ds.detected_fields).map(([f, n]) => `${f} (${n})`).join(', ')}
                  </p>
                )}
                {Object.keys(ds.skipped).length > 0 && (
                  <p className="mt-1 text-xs text-slate-500">
                    Skipped: {Object.entries(ds.skipped).map(([k, n]) => `${n} × ${ds.skipped_labels[k] ?? k}`).join('; ')}
                  </p>
                )}
                {ds.format === 'eval_qa' && (
                  <p className="mt-1 text-xs text-indigo-700">
                    Held out of training builds: {formatNumber(ds.held_out_documents)} document(s), {formatNumber(ds.held_out_pairs)} synthetic pair(s).
                  </p>
                )}
                {ds.warnings.map((w) => (
                  <p key={w} className="mt-2 flex items-start gap-1.5 text-xs text-amber-800">
                    <TriangleAlert className="mt-0.5 h-3.5 w-3.5 shrink-0" /> {w}
                  </p>
                ))}
              </li>
            ))}
          </ul>
        </div>
      </div>
      {previewId && <DatasetPreview datasetId={previewId} onClose={() => setPreviewId(null)} />}
      {kitFor && (
        <TrainingKitModal dataset={kitFor} onClose={() => setKitFor(null)}
          evalSets={(datasets.data ?? []).filter((d) => d.format === 'eval_qa')} />
      )}
    </Card>
  )
}

function DatasetPreview({ datasetId, onClose }: { datasetId: string; onClose: () => void }) {
  const { data, error, loading } = useApi(() => api.getDataset(datasetId), [datasetId])
  const ds = data?.id === datasetId ? data : undefined
  const { dialogRef, initialFocusRef } = useModal(onClose)
  const titleId = useId()
  const [tab, setTab] = useState<'samples' | 'readme'>('samples')

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/40 p-4" onClick={onClose}>
      <div ref={dialogRef} role="dialog" aria-modal="true" aria-labelledby={titleId}
        className="flex max-h-[90vh] w-full max-w-4xl flex-col overflow-hidden rounded-xl bg-white shadow-xl"
        onClick={(e) => e.stopPropagation()}>
        <div className="flex items-start justify-between gap-4 border-b border-slate-100 px-5 py-4">
          <div className="min-w-0">
            <h3 id={titleId} className="truncate text-base font-semibold text-slate-900">{ds?.name ?? 'Dataset'}</h3>
            {ds && <p className="mt-0.5 text-xs text-slate-500">{ds.format_label} · {ds.target_label} · {formatNumber(ds.row_count)} rows</p>}
          </div>
          <button ref={initialFocusRef} onClick={onClose} className="rounded p-1 text-slate-400 hover:bg-slate-100" aria-label="Close">
            <X className="h-5 w-5" />
          </button>
        </div>
        <div className="flex gap-1 border-b border-slate-100 px-5">
          {(['samples', 'readme'] as const).map((t) => (
            <button key={t} onClick={() => setTab(t)}
              className={cx('-mb-px border-b-2 px-3 py-2 text-sm font-medium',
                tab === t ? 'border-indigo-600 text-indigo-700' : 'border-transparent text-slate-500 hover:text-slate-700')}>
              {t === 'readme' ? 'README & commands' : 'Sample rows'}
            </button>
          ))}
        </div>
        <div className="flex-1 overflow-auto p-5">
          {loading && !ds && <Spinner />}
          {error && !loading && <ErrorBanner message={error} />}
          {ds && tab === 'samples' && (
            <div className="space-y-4">
              {Object.entries(ds.samples).map(([split, rows]) => (
                <div key={split}>
                  <h4 className="mb-1 text-xs font-semibold uppercase tracking-wide text-slate-500">
                    {split} ({ds.split_files[split]}{ds.target === 'hf' ? '.parquet' : '.jsonl'}), first {rows.length}
                  </h4>
                  <pre className="overflow-auto rounded-lg bg-slate-50 p-3 font-mono text-xs leading-relaxed text-slate-700">
                    {rows.map((r) => JSON.stringify(r, null, 2)).join('\n\n')}
                  </pre>
                </div>
              ))}
            </div>
          )}
          {ds && tab === 'readme' && (
            <pre className="whitespace-pre-wrap break-words font-mono text-[13px] leading-relaxed text-slate-800">
              {ds.readme ?? 'README not available.'}
            </pre>
          )}
        </div>
      </div>
    </div>
  )
}
