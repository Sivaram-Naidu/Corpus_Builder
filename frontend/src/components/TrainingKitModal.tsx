import { useEffect, useId, useState } from 'react'
import { Download, GraduationCap, TriangleAlert, X } from 'lucide-react'
import { api } from '../services/api'
import { useApi } from '../hooks/useApi'
import { useModal } from '../hooks/useModal'
import { formatNumber } from '../utils/format'
import type { DatasetSummary, TrainingKitRequest, TrainingPlan } from '../types'
import { Button, ErrorBanner, Spinner, Toggle, inputClass } from './ui'
import { NumberField } from './NumberField'

const CUSTOM = '__custom__'
const SETTING_LABELS: Record<string, string> = {
  epochs: 'Epochs', iters: 'Iterations', approx_steps: 'Optimizer steps (approx.)', max_seq_length: 'Max sequence length',
  batch_size: 'Batch size', grad_accum: 'Gradient accumulation', learning_rate: 'Learning rate', lora_rank: 'LoRA rank',
  num_layers: 'LoRA layers (-1 = all)', grad_checkpoint: 'Gradient checkpointing', load_in_4bit: '4-bit (QLoRA)',
  beta: 'DPO beta', mask_prompt: 'Train on answers only', train_rows: 'Training rows', validation_rows: 'Validation rows',
}

interface Props {
  dataset: DatasetSummary
  evalSets: DatasetSummary[]
  onClose: () => void
}

/** Phase 7: configure and download a training kit (MLX LM on a Mac, or Unsloth / TRL on NVIDIA). */
export function TrainingKitModal({ dataset, evalSets, onClose }: Props) {
  const { dialogRef, initialFocusRef } = useModal(onClose)
  const titleId = useId()
  const trainer = dataset.target === 'mlx' ? 'mlx' : 'unsloth'
  const presets = useApi(() => api.trainingPresets(), [])
  const [req, setReq] = useState<TrainingKitRequest>({
    memory_gb: 16, export_gguf: true, model_name: 'my-model',
    eval_dataset_id: evalSets[0]?.id ?? null,
  })
  const [custom, setCustom] = useState(false)
  const [plan, setPlan] = useState<TrainingPlan | null>(null)
  const [planError, setPlanError] = useState<string | null>(null)
  const [downloading, setDownloading] = useState(false)
  const [downloaded, setDownloaded] = useState<string | null>(null)
  const set = <K extends keyof TrainingKitRequest>(key: K, value: TrainingKitRequest[K]) =>
    setReq((r) => ({ ...r, [key]: value }))

  // Re-plan (server-side, from the dataset's real statistics) whenever an option changes.
  useEffect(() => {
    if (custom && !req.base_model) { setPlan(null); setPlanError(null); return }  // nothing to plan yet
    let live = true
    const timer = setTimeout(() => {
      api.trainingPlan(dataset.id, req)
        .then((p) => { if (live) { setPlan(p); setPlanError(null) } })
        .catch((e: Error) => { if (live) { setPlan(null); setPlanError(e.message) } })
    }, 300)
    return () => { live = false; clearTimeout(timer) }
  }, [dataset.id, req, custom])

  const models = presets.data ? presets.data[trainer] : []
  const download = async () => {
    setDownloading(true)
    try {
      setDownloaded(await api.downloadTrainingKit(dataset.id, req))
    } catch (e) {
      setPlanError((e as Error).message)
    } finally {
      setDownloading(false)
    }
  }

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/40 p-4" onClick={onClose}>
      <div ref={dialogRef} role="dialog" aria-modal="true" aria-labelledby={titleId}
        className="flex max-h-[92vh] w-full max-w-4xl flex-col overflow-hidden rounded-xl bg-white shadow-xl"
        onClick={(e) => e.stopPropagation()}>
        <div className="flex items-start justify-between gap-4 border-b border-slate-100 px-5 py-4">
          <div className="min-w-0">
            <h3 id={titleId} className="flex items-center gap-2 text-base font-semibold text-slate-900">
              <GraduationCap className="h-5 w-5 text-indigo-600" /> Training kit: {dataset.name}
            </h3>
            <p className="mt-0.5 text-xs text-slate-500">
              {trainer === 'mlx'
                ? 'MLX LM on an Apple Silicon Mac: config, train / evaluate / export scripts and the data.'
                : 'Unsloth / TRL on an NVIDIA GPU (your own, Colab or Kaggle): train.py, a Colab notebook and the data.'}
              {' '}CorpusForge does not train the model itself.
            </p>
          </div>
          <button ref={initialFocusRef} onClick={onClose} className="rounded p-1 text-slate-400 hover:bg-slate-100" aria-label="Close">
            <X className="h-5 w-5" />
          </button>
        </div>

        <div className="grid flex-1 gap-5 overflow-auto p-5 md:grid-cols-[minmax(0,5fr)_minmax(0,7fr)]">
          <div className="space-y-4">
            <div>
              <label className="mb-1 block text-sm font-medium text-slate-700" htmlFor="kit-memory">
                {trainer === 'mlx' ? 'Mac memory (unified)' : 'GPU memory'}
              </label>
              <select id="kit-memory" className={inputClass} value={req.memory_gb}
                onChange={(e) => set('memory_gb', Number(e.target.value))}>
                {(presets.data?.memory_options ?? [16]).map((gb) => (
                  <option key={gb} value={gb}>{gb} GB{trainer === 'unsloth' && gb === 16 ? ' (free Colab / Kaggle T4)' : ''}</option>
                ))}
              </select>
            </div>
            <div>
              <label className="mb-1 block text-sm font-medium text-slate-700" htmlFor="kit-model">Base model</label>
              <select id="kit-model" className={inputClass} value={custom ? CUSTOM : req.base_model ?? ''}
                onChange={(e) => {
                  const v = e.target.value
                  setCustom(v === CUSTOM)
                  set('base_model', v === CUSTOM || v === '' ? null : v)
                }}>
                <option value="">Recommended for this memory</option>
                {models.map((m) => (
                  <option key={m.id} value={m.id}>{m.label} · needs ~{m.min_memory_gb} GB · {m.license}</option>
                ))}
                <option value={CUSTOM}>Other Hugging Face model…</option>
              </select>
              {custom && (
                <input className={`${inputClass} mt-2`} placeholder={trainer === 'mlx' ? 'mlx-community/…' : 'org/model'}
                  aria-label="Custom model id" maxLength={192}
                  onChange={(e) => set('base_model', e.target.value.trim() || null)} />
              )}
            </div>
            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="mb-1 block text-sm font-medium text-slate-700">Epochs</label>
                <NumberField value={req.epochs ?? Number(plan?.settings.epochs ?? 1)} min={0.1} max={20} step={0.5}
                  onChange={(v) => set('epochs', v)} aria-label="Epochs" />
              </div>
              <div>
                <label className="mb-1 block text-sm font-medium text-slate-700">Max sequence length</label>
                <NumberField value={req.max_seq_length ?? Number(plan?.settings.max_seq_length ?? 2048)} min={128}
                  max={32768} integer step={256} onChange={(v) => set('max_seq_length', v)} aria-label="Max sequence length" />
              </div>
            </div>
            <div>
              <label className="mb-1 block text-sm font-medium text-slate-700" htmlFor="kit-eval">Evaluation set</label>
              <select id="kit-eval" className={inputClass} value={req.eval_dataset_id ?? ''}
                onChange={(e) => set('eval_dataset_id', e.target.value || null)}>
                <option value="">None</option>
                {evalSets.map((d) => <option key={d.id} value={d.id}>{d.name} ({formatNumber(d.row_count)} items)</option>)}
              </select>
              <p className="mt-1 text-xs text-slate-500">
                {evalSets.length ? 'Adds evaluate.py: scores the base and the fine-tuned model on it.'
                  : 'Build an "Evaluation set" dataset to score the model before and after training.'}
              </p>
            </div>
            <div>
              <label className="mb-1 block text-sm font-medium text-slate-700" htmlFor="kit-name">Ollama model name</label>
              <input id="kit-name" className={inputClass} value={req.model_name} maxLength={64}
                onChange={(e) => set('model_name', e.target.value.toLowerCase().replace(/[^a-z0-9._-]/g, '-'))} />
            </div>
            <Toggle checked={req.export_gguf} onChange={(v) => set('export_gguf', v)}
              label="Include export to GGUF / Ollama"
              description="Merge the adapter into the model and convert it, to run with Ollama or LM Studio." />
          </div>

          <div className="min-w-0 space-y-4">
            {planError && <ErrorBanner message={planError} />}
            {!plan && !planError && <Spinner label="Planning…" />}
            {plan && (
              <>
                <div className="rounded-lg border border-slate-200 p-3 text-sm">
                  <p className="font-medium text-slate-900">{plan.base_model}</p>
                  <p className="text-xs text-slate-500">{plan.trainer_label} · {plan.kind.toUpperCase()}</p>
                  <dl className="mt-2 grid grid-cols-2 gap-x-4 gap-y-1 text-xs">
                    {Object.entries(plan.settings).filter(([k, v]) => v !== null && SETTING_LABELS[k]).map(([k, v]) => (
                      <div key={k} className="flex justify-between gap-2 border-b border-slate-100 py-0.5">
                        <dt className="text-slate-500">{SETTING_LABELS[k]}</dt>
                        <dd className="font-medium tabular-nums text-slate-800">{typeof v === 'boolean' ? (v ? 'yes' : 'no') : String(v)}</dd>
                      </div>
                    ))}
                  </dl>
                </div>
                {plan.warnings.map((w) => (
                  <p key={w} className="flex items-start gap-1.5 text-xs text-amber-800">
                    <TriangleAlert className="mt-0.5 h-3.5 w-3.5 shrink-0" /> {w}
                  </p>
                ))}
                <div>
                  <h4 className="mb-1 text-xs font-semibold uppercase tracking-wide text-slate-500">After unzipping</h4>
                  <pre className="overflow-auto rounded-lg bg-slate-900 p-3 font-mono text-xs leading-relaxed text-slate-100">
                    {plan.commands.join('\n')}
                  </pre>
                </div>
                <details>
                  <summary className="cursor-pointer text-xs font-medium text-slate-600">
                    {plan.trainer === 'mlx' ? 'lora_config.yaml' : 'kit_config.json'}
                  </summary>
                  <pre className="mt-1 max-h-64 overflow-auto rounded-lg bg-slate-50 p-3 font-mono text-xs text-slate-700">{plan.config_preview}</pre>
                </details>
              </>
            )}
          </div>
        </div>

        <div className="flex flex-wrap items-center justify-end gap-3 border-t border-slate-100 px-5 py-3">
          {downloaded && <p className="mr-auto text-xs text-emerald-700">Downloaded {downloaded}. See its README.md.</p>}
          <Button variant="ghost" onClick={onClose}>Close</Button>
          <Button onClick={() => void download()} loading={downloading} disabled={!plan}>
            <Download className="h-4 w-4" /> Download kit
          </Button>
        </div>
      </div>
    </div>
  )
}
