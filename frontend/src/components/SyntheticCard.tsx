import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { Check, ChevronLeft, ChevronRight, Pencil, RotateCcw, Search, SlidersHorizontal, Sparkles, Trash2, X } from 'lucide-react'
import { useApi } from '../hooks/useApi'
import { api, errorMessage } from '../services/api'
import type { LlmSettings, PairStatus, SyntheticPair, SyntheticRequest, SyntheticSummary, SystemInfo } from '../types'
import { formatNumber } from '../utils/format'
import { NumberField } from './NumberField'
import { Button, Card, CardHeader, ErrorBanner, Spinner, Toggle, cx, inputClass } from './ui'

interface Props {
  projectId: string
  value?: SyntheticRequest
  onChange: (value: SyntheticRequest) => void
  system?: SystemInfo
  llm?: LlmSettings
  busy: boolean
  starting: boolean
  canGenerate: boolean
  curated: boolean
  refreshKey: number
  onGenerate: () => void
  onReviewed: () => void
  onError: (message: string) => void
}

const STATUS_TABS: { key: PairStatus | ''; label: string }[] = [
  { key: 'pending', label: 'To review' },
  { key: 'approved', label: 'Approved' },
  { key: 'rejected', label: 'Rejected' },
  { key: '', label: 'All' },
]
const PAGE = 10

function connectionLabel(llm: LlmSettings | undefined, mode: 'api' | 'local'): string {
  if (!llm) return '…'
  return mode === 'local'
    ? `${llm.local_model || 'no model'} on this computer`
    : `${llm.api_model || 'no model'} via ${llm.presets[llm.api_provider]?.label ?? 'API'}`
}

export function SyntheticCard({ projectId, value, onChange, system, llm, busy, starting, canGenerate, curated, refreshKey, onGenerate, onReviewed, onError }: Props) {
  const summary = useApi(() => api.syntheticSummary(projectId), [projectId, refreshKey])
  const [showOptions, setShowOptions] = useState(false)
  const [tab, setTab] = useState<PairStatus | ''>('pending')
  const available = !!system?.capabilities.synthetic_data_kit
  const set = <K extends keyof SyntheticRequest>(key: K, v: SyntheticRequest[K]) => value && onChange({ ...value, [key]: v })

  const mode = value?.connection && value.connection !== 'default' ? value.connection : llm?.mode ?? 'api'
  const usable = !!llm && (mode === 'local'
    ? !!llm.local_base_url && !!llm.local_model
    : !!llm.api_base_url && !!llm.api_model && (llm.has_api_key || /^http:\/\/(127\.0\.0\.1|localhost)/.test(llm.api_base_url)))
  const s = summary.data

  return (
    <Card>
      <CardHeader
        title="Synthetic Q&A (optional)"
        description="Meta Synthetic Data Kit writes question/answer or step-by-step reasoning pairs from your cleaned documents and a model judge rates them. Nothing reaches a dataset until you approve it."
        action={
          <div className="flex items-center gap-2">
            <Button variant="ghost" onClick={() => setShowOptions((v) => !v)} aria-expanded={showOptions} disabled={!available}>
              <SlidersHorizontal className="h-4 w-4" /> Options
            </Button>
            <Button onClick={onGenerate} loading={starting} disabled={busy || !value || !canGenerate || !available || !usable}>
              <Sparkles className="h-4 w-4" /> Generate
            </Button>
          </div>
        }
      />
      <div className="space-y-5 p-5">
        {!available ? (
          <p className="rounded-lg bg-slate-50 px-3 py-2 text-sm text-slate-600">
            The Synthetic Data Kit environment isn't installed. Run{' '}
            <code className="rounded bg-slate-100 px-1">python scripts/setup_engine.py sdk</code> in <code>backend</code>.
          </p>
        ) : (
          <div className={cx('flex flex-wrap items-center justify-between gap-2 rounded-lg px-3 py-2 text-sm',
            usable ? 'bg-slate-50 text-slate-600' : 'bg-amber-50 text-amber-800')}>
            <span>
              Model: <b className="font-medium">{connectionLabel(llm, mode)}</b>
              {!usable && (mode === 'api' ? ' — add an API key first.' : ' — set the server and model first.')}
            </span>
            <Link to="/settings" className="text-indigo-600 hover:underline">Change in Settings</Link>
          </div>
        )}
        {value?.source === 'curated' && !curated && available && (
          <p className="text-xs text-amber-700">Run curation first, or generate from all extracted documents (Options).</p>
        )}

        {showOptions && value && (
          <fieldset disabled={busy} className="grid gap-4 rounded-lg border border-slate-200 bg-slate-50/50 p-4 sm:grid-cols-2 lg:grid-cols-3">
            <div>
              <label className="mb-1 block text-sm font-medium text-slate-700" htmlFor="syn-kind">Generate</label>
              <select id="syn-kind" className={inputClass} value={value.kind}
                onChange={(e) => set('kind', e.target.value as SyntheticRequest['kind'])}>
                {system && Object.entries(system.synthetic_kinds).map(([k, label]) => <option key={k} value={k}>{label}</option>)}
              </select>
            </div>
            <div>
              <label className="mb-1 block text-sm font-medium text-slate-700" htmlFor="syn-source">From</label>
              <select id="syn-source" className={inputClass} value={value.source}
                onChange={(e) => set('source', e.target.value as SyntheticRequest['source'])}>
                <option value="curated">Documents kept by curation</option>
                <option value="extracted">All extracted documents</option>
              </select>
            </div>
            <div>
              <label className="mb-1 block text-sm font-medium text-slate-700" htmlFor="syn-conn">Model</label>
              <select id="syn-conn" className={inputClass} value={value.connection}
                onChange={(e) => set('connection', e.target.value as SyntheticRequest['connection'])}>
                <option value="default">As in Settings ({llm?.mode === 'local' ? 'local' : 'cloud API'})</option>
                <option value="api">Cloud API</option>
                <option value="local">Local model</option>
              </select>
            </div>
            <div>
              <label className="mb-1 block text-sm font-medium text-slate-700">Pairs per document</label>
              <NumberField value={value.pairs_per_document} min={1} max={50} integer
                onChange={(v) => set('pairs_per_document', v)} aria-label="Pairs per document" />
            </div>
            <div>
              <label className="mb-1 block text-sm font-medium text-slate-700">Max documents</label>
              <NumberField value={value.max_documents} min={1} max={5000} integer
                onChange={(v) => set('max_documents', v)} aria-label="Max documents" />
              <p className="mt-1 text-xs text-slate-500">Longest first. Bounds time and API cost.</p>
            </div>
            <div>
              <label className="mb-1 block text-sm font-medium text-slate-700">Skip documents under (chars)</label>
              <NumberField value={value.min_document_chars} min={0} max={100_000} integer
                onChange={(v) => set('min_document_chars', v)} aria-label="Minimum document characters" />
            </div>
            <div className="sm:col-span-2 lg:col-span-3 grid gap-4 sm:grid-cols-3">
              <div className="sm:col-span-2">
                <Toggle checked={value.judge} onChange={(v) => set('judge', v)} label="Rate pairs with the model (judge)"
                  description="The kit's curate step: scores 1–10 for accuracy, relevance, clarity and usefulness. Pairs below the threshold start as rejected; small local models are unreliable judges, so check those too." />
              </div>
              <div>
                <label className="mb-1 block text-sm font-medium text-slate-700">Threshold</label>
                <NumberField value={value.threshold} min={1} max={10} step={0.5} disabled={!value.judge}
                  onChange={(v) => set('threshold', v)} aria-label="Judge threshold" />
              </div>
            </div>
            <div>
              <label className="mb-1 block text-sm font-medium text-slate-700">Temperature</label>
              <NumberField value={value.temperature} min={0} max={1.5} step={0.1}
                onChange={(v) => set('temperature', v)} aria-label="Temperature" />
            </div>
            <div>
              <label className="mb-1 block text-sm font-medium text-slate-700">Characters per request</label>
              <NumberField value={value.chunk_chars} min={500} max={32_000} integer step={500}
                onChange={(v) => set('chunk_chars', v)} aria-label="Characters per request" />
            </div>
            <div className="flex items-end">
              <Toggle checked={value.skip_documents_with_pairs} onChange={(v) => set('skip_documents_with_pairs', v)}
                label="Skip documents that already have pairs" />
            </div>
          </fieldset>
        )}

        {summary.error && <ErrorBanner message={summary.error} />}
        {s && s.total > 0 && (
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            <Tile label="To review" value={s.by_status.pending} tone="amber" active={tab === 'pending'} onClick={() => setTab('pending')} />
            <Tile label="Approved" value={s.by_status.approved} tone="emerald" active={tab === 'approved'} onClick={() => setTab('approved')} />
            <Tile label="Rejected" value={s.by_status.rejected} tone="red" active={tab === 'rejected'} onClick={() => setTab('rejected')} />
            <div className="rounded-lg border border-slate-200 p-3">
              <div className="text-xl font-semibold tabular-nums text-slate-900">{s.average_rating ?? '–'}</div>
              <div className="text-xs text-slate-500">Average judge score · {formatNumber(s.documents)} document(s)</div>
            </div>
          </div>
        )}
        {s && s.total === 0 && available && (
          <p className="text-sm text-slate-500">No synthetic pairs yet. Generated pairs appear here for review.</p>
        )}
        {s && s.total > 0 && (
          <ReviewQueue projectId={projectId} tab={tab} onTab={setTab} summary={s} threshold={value?.threshold ?? 7}
            refreshKey={refreshKey} onChanged={() => { void summary.reload(); onReviewed() }} onError={onError} />
        )}
      </div>
    </Card>
  )
}

function Tile({ label, value, tone, active, onClick }: {
  label: string; value: number; tone: 'amber' | 'emerald' | 'red'; active: boolean; onClick: () => void
}) {
  const tones = { amber: 'border-amber-200 bg-amber-50/60', emerald: 'border-emerald-200 bg-emerald-50/60', red: 'border-red-200 bg-red-50/60' }
  return (
    <button type="button" onClick={onClick} aria-pressed={active}
      className={cx('rounded-lg border p-3 text-left transition-shadow hover:shadow-sm', tones[tone], active && 'ring-2 ring-indigo-500/30')}>
      <div className="text-xl font-semibold tabular-nums text-slate-900">{formatNumber(value)}</div>
      <div className="text-xs text-slate-600">{label}</div>
    </button>
  )
}

function ReviewQueue({ projectId, tab, onTab, summary, threshold, refreshKey, onChanged, onError }: {
  projectId: string; tab: PairStatus | ''; onTab: (t: PairStatus | '') => void; summary: SyntheticSummary
  threshold: number; refreshKey: number; onChanged: () => void; onError: (m: string) => void
}) {
  const [q, setQ] = useState('')
  const [search, setSearch] = useState('')
  const [offset, setOffset] = useState(0)
  const [approveAbove, setApproveAbove] = useState(8)
  const [bulkBusy, setBulkBusy] = useState(false)
  const list = useApi(
    () => api.listPairs(projectId, { status: tab || undefined, q: search || undefined, offset, limit: PAGE }),
    [projectId, tab, search, offset, refreshKey],
  )
  useEffect(() => setOffset(0), [tab, search])
  useEffect(() => {
    const t = window.setTimeout(() => setSearch(q.trim()), 300)
    return () => window.clearTimeout(t)
  }, [q])
  // An emptied last page (after approving its pairs) steps back one page.
  useEffect(() => {
    if (list.data && list.data.items.length === 0 && offset > 0) setOffset(Math.max(0, offset - PAGE))
  }, [list.data, offset])

  const changed = async () => {
    await list.reload()
    onChanged()
  }
  const bulk = async (action: 'approve' | 'reject', range: { min_rating?: number; max_rating?: number }, label: string) => {
    if (!window.confirm(label)) return
    setBulkBusy(true)
    try {
      const res = await api.reviewPairs(projectId, { action, status: 'pending', ...range })
      if (res.updated === 0) onError('No pending pairs matched.')
      await changed()
    } catch (err) {
      onError(errorMessage(err))
    } finally {
      setBulkBusy(false)
    }
  }
  const below = Math.max(0, threshold - 0.01)

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-2">
        <div role="tablist" aria-label="Review status" className="flex rounded-lg border border-slate-200 p-0.5">
          {STATUS_TABS.map((t) => (
            <button key={t.key || 'all'} role="tab" aria-selected={tab === t.key} onClick={() => onTab(t.key)}
              className={cx('rounded-md px-3 py-1.5 text-sm', tab === t.key ? 'bg-indigo-600 text-white' : 'text-slate-600 hover:bg-slate-100')}>
              {t.label}
            </button>
          ))}
        </div>
        <div className="relative min-w-48 flex-1">
          <Search className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-slate-400" />
          <input className={cx(inputClass, 'pl-9')} placeholder="Search questions, answers, sources…" value={q}
            maxLength={200} onChange={(e) => setQ(e.target.value)} aria-label="Search pairs" />
        </div>
      </div>
      {tab === 'pending' && summary.by_status.pending > 0 && (
        <div className="flex flex-wrap items-center gap-2 rounded-lg bg-slate-50 px-3 py-2 text-sm text-slate-600">
          <span>Bulk:</span>
          <span className="inline-flex items-center gap-1">
            approve pending rated ≥
            <span className="w-20"><NumberField value={approveAbove} min={1} max={10} step={0.5}
              onChange={setApproveAbove} aria-label="Approve at or above" /></span>
          </span>
          <Button variant="secondary" loading={bulkBusy}
            onClick={() => void bulk('approve', { min_rating: approveAbove }, `Approve every pending pair rated ${approveAbove} or more?`)}>
            <Check className="h-4 w-4" /> Approve
          </Button>
          <Button variant="ghost" loading={bulkBusy}
            onClick={() => void bulk('reject', { max_rating: below }, `Reject every pending pair rated below ${threshold}?`)}>
            <X className="h-4 w-4" /> Reject pending below {threshold}
          </Button>
        </div>
      )}
      {list.error && <ErrorBanner message={list.error} />}
      {list.loading && !list.data && <Spinner />}
      {list.data?.items.length === 0 && <p className="py-4 text-center text-sm text-slate-500">No pairs here.</p>}
      <ul className="space-y-3">
        {list.data?.items.map((p) => <PairItem key={p.id} pair={p} onChanged={changed} onError={onError} />)}
      </ul>
      {list.data && list.data.total > PAGE && (
        <div className="flex items-center justify-between text-sm text-slate-500">
          <span>{offset + 1}–{Math.min(offset + PAGE, list.data.total)} of {formatNumber(list.data.total)}</span>
          <div className="flex gap-2">
            <Button variant="secondary" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - PAGE))}>
              <ChevronLeft className="h-4 w-4" /> Prev
            </Button>
            <Button variant="secondary" disabled={offset + PAGE >= list.data.total} onClick={() => setOffset(offset + PAGE)}>
              Next <ChevronRight className="h-4 w-4" />
            </Button>
          </div>
        </div>
      )}
    </div>
  )
}

const STATUS_STYLE: Record<PairStatus, string> = {
  pending: 'bg-amber-50 text-amber-700',
  approved: 'bg-emerald-50 text-emerald-700',
  rejected: 'bg-red-50 text-red-700',
}
const STATUS_TEXT: Record<PairStatus, string> = { pending: 'To review', approved: 'Approved', rejected: 'Rejected' }

function PairItem({ pair, onChanged, onError }: { pair: SyntheticPair; onChanged: () => Promise<void>; onError: (m: string) => void }) {
  const [editing, setEditing] = useState(false)
  const [draft, setDraft] = useState({ question: pair.question, answer: pair.answer, reasoning: pair.reasoning ?? '' })
  const [busy, setBusy] = useState(false)

  const act = async (fn: () => Promise<unknown>) => {
    setBusy(true)
    try {
      await fn()
      await onChanged()
    } catch (err) {
      onError(errorMessage(err))
    } finally {
      setBusy(false)
    }
  }
  const saveEdit = () => act(async () => {
    await api.updatePair(pair.id, {
      question: draft.question, answer: draft.answer,
      ...(pair.kind === 'cot' ? { reasoning: draft.reasoning } : {}),
    })
    setEditing(false)
  })
  const ratingTone = pair.rating === null ? 'bg-slate-100 text-slate-500'
    : pair.rating >= 7 ? 'bg-emerald-50 text-emerald-700' : pair.rating >= 5 ? 'bg-amber-50 text-amber-700' : 'bg-red-50 text-red-700'

  return (
    <li className="rounded-lg border border-slate-200 p-4">
      <div className="mb-2 flex flex-wrap items-center gap-2 text-xs">
        <span className={cx('rounded-full px-2 py-0.5 font-medium', STATUS_STYLE[pair.status])}>{STATUS_TEXT[pair.status]}</span>
        <span className={cx('rounded-full px-2 py-0.5 font-medium tabular-nums', ratingTone)}
          title="Judge score (1–10)">{pair.rating === null ? 'unrated' : `${pair.rating}/10`}</span>
        {pair.kind === 'cot' && <span className="rounded-full bg-violet-50 px-2 py-0.5 text-violet-700">reasoning</span>}
        {pair.edited && <span className="rounded-full bg-slate-100 px-2 py-0.5 text-slate-600">edited</span>}
        <span className="min-w-0 truncate text-slate-500" title={pair.source_title}>
          {pair.source_file}{pair.source_title && pair.source_title !== pair.source_file ? ` · ${pair.source_title}` : ''}
          {!pair.document_id && ' (document re-extracted)'}
        </span>
      </div>
      {editing ? (
        <div className="space-y-2">
          <textarea className={cx(inputClass, 'min-h-14')} value={draft.question} aria-label="Question" maxLength={20_000}
            onChange={(e) => setDraft({ ...draft, question: e.target.value })} />
          {pair.kind === 'cot' && (
            <textarea className={cx(inputClass, 'min-h-24 font-mono text-xs')} value={draft.reasoning} aria-label="Reasoning"
              maxLength={50_000} onChange={(e) => setDraft({ ...draft, reasoning: e.target.value })} />
          )}
          <textarea className={cx(inputClass, 'min-h-20')} value={draft.answer} aria-label="Answer" maxLength={50_000}
            onChange={(e) => setDraft({ ...draft, answer: e.target.value })} />
          <div className="flex gap-2">
            <Button onClick={() => void saveEdit()} loading={busy} disabled={!draft.question.trim() || !draft.answer.trim()}>Save</Button>
            <Button variant="ghost" onClick={() => { setEditing(false); setDraft({ question: pair.question, answer: pair.answer, reasoning: pair.reasoning ?? '' }) }}>Cancel</Button>
          </div>
        </div>
      ) : (
        <>
          <p className="text-sm font-medium text-slate-900">{pair.question}</p>
          {pair.reasoning && (
            <p className="mt-1.5 whitespace-pre-wrap rounded bg-slate-50 px-2 py-1.5 text-xs text-slate-600">{pair.reasoning}</p>
          )}
          <p className="mt-1.5 whitespace-pre-wrap text-sm text-slate-700">{pair.answer}</p>
          {pair.original_answer !== null && pair.original_answer !== pair.answer && (
            <details className="mt-1.5 text-xs text-slate-500">
              <summary className="cursor-pointer select-none">
                Model's original answer (a preference pair: your edit is “chosen”, this is “rejected”)
              </summary>
              <p className="mt-1 whitespace-pre-wrap rounded bg-rose-50 px-2 py-1.5 text-slate-600 line-through decoration-rose-300">
                {pair.original_answer}
              </p>
            </details>
          )}
          {pair.review_note && <p className="mt-1.5 text-xs text-slate-500">{pair.review_note}</p>}
          <div className="mt-3 flex flex-wrap gap-2">
            {pair.status !== 'approved' && (
              <Button variant="secondary" loading={busy} onClick={() => void act(() => api.updatePair(pair.id, { status: 'approved' }))}>
                <Check className="h-4 w-4" /> Approve
              </Button>
            )}
            {pair.status !== 'rejected' && (
              <Button variant="ghost" loading={busy} onClick={() => void act(() => api.updatePair(pair.id, { status: 'rejected' }))}>
                <X className="h-4 w-4" /> Reject
              </Button>
            )}
            {pair.status !== 'pending' && (
              <Button variant="ghost" loading={busy} onClick={() => void act(() => api.updatePair(pair.id, { status: 'pending' }))}>
                <RotateCcw className="h-4 w-4" /> Back to review
              </Button>
            )}
            <Button variant="ghost" onClick={() => setEditing(true)}>
              <Pencil className="h-4 w-4" /> Edit
            </Button>
            <Button variant="ghost" aria-label="Delete pair" loading={busy}
              onClick={() => { if (window.confirm('Delete this pair?')) void act(() => api.deletePair(pair.id)) }}>
              <Trash2 className="h-4 w-4" />
            </Button>
          </div>
        </>
      )}
    </li>
  )
}
