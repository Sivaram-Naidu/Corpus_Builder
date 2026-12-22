import { useEffect, useId, useRef, useState } from 'react'
import { X } from 'lucide-react'
import { api } from '../services/api'
import { useApi } from '../hooks/useApi'
import { formatNumber } from '../utils/format'
import { ErrorBanner, Spinner, cx } from './ui'
import { StatusBadge } from './StatusBadge'
import type { DocumentDetail } from '../types'

type Tab = 'content' | 'cleaned' | 'curation' | 'metadata' | 'provenance'

export function DocumentModal({ documentId, onClose }: { documentId: string; onClose: () => void }) {
  const [currentId, setCurrentId] = useState(documentId)
  const { data, error, loading } = useApi(() => api.getDocument(currentId), [currentId])
  // useApi keeps the previous result while a new one loads: never show another document's content.
  const doc = data?.id === currentId ? data : undefined
  const titleId = useId()
  const dialogRef = useRef<HTMLDivElement>(null)
  const closeRef = useRef<HTMLButtonElement>(null)
  const [tab, setTab] = useState<Tab>('content')
  const tabs: Tab[] = doc?.curation
    ? ['content', 'cleaned', 'curation', 'metadata', 'provenance']
    : ['content', 'metadata', 'provenance']
  const label = (t: Tab) => (t === 'content' ? 'extracted' : t)

  // Focus moves into the dialog, Tab stays inside it, the page behind doesn't
  // scroll, and focus returns to the opening element on close.
  useEffect(() => {
    const opener = document.activeElement as HTMLElement | null
    const overflow = document.body.style.overflow
    document.body.style.overflow = 'hidden'
    closeRef.current?.focus()
    return () => {
      document.body.style.overflow = overflow
      opener?.focus?.()
    }
  }, [])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') return onClose()
      if (e.key !== 'Tab' || !dialogRef.current) return
      const focusable = dialogRef.current.querySelectorAll<HTMLElement>(
        'button:not([disabled]), [href], input, select, textarea, [tabindex]:not([tabindex="-1"])',
      )
      if (focusable.length === 0) return
      const first = focusable[0]
      const last = focusable[focusable.length - 1]
      if (e.shiftKey && document.activeElement === first) {
        e.preventDefault()
        last.focus()
      } else if (!e.shiftKey && document.activeElement === last) {
        e.preventDefault()
        first.focus()
      } else if (!dialogRef.current.contains(document.activeElement)) {
        e.preventDefault()
        first.focus()
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/40 p-4" onClick={onClose}>
      <div
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        className="flex max-h-[90vh] w-full max-w-4xl flex-col overflow-hidden rounded-xl bg-white shadow-xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-start justify-between gap-4 border-b border-slate-100 px-5 py-4">
          <div className="min-w-0">
            <h3 id={titleId} className="truncate text-base font-semibold text-slate-900">
              {doc?.title || doc?.source_file || 'Document'}
            </h3>
            {doc && (
              <p className="mt-0.5 text-xs text-slate-500">
                {doc.source_file} · #{doc.sequence} · {formatNumber(doc.char_count)} chars ·{' '}
                {formatNumber(doc.word_count)} words
                {doc.language && ` · ${doc.language}`}
                {doc.page_start != null && ` · pages ${doc.page_start}–${doc.page_end}`}
                {doc.curation && (
                  <span className="ml-2 align-middle">
                    <StatusBadge status={doc.curation.status} />
                  </span>
                )}
              </p>
            )}
          </div>
          <button ref={closeRef} onClick={onClose} className="rounded p-1 text-slate-400 hover:bg-slate-100" aria-label="Close">
            <X className="h-5 w-5" />
          </button>
        </div>

        <div className="flex gap-1 border-b border-slate-100 px-5">
          {tabs.map((t) => (
            <button
              key={t}
              onClick={() => setTab(t)}
              className={cx(
                '-mb-px border-b-2 px-3 py-2 text-sm font-medium capitalize',
                tab === t ? 'border-indigo-600 text-indigo-700' : 'border-transparent text-slate-500 hover:text-slate-700',
              )}
            >
              {label(t)}
            </button>
          ))}
        </div>

        <div className="flex-1 overflow-auto p-5">
          {loading && <Spinner />}
          {error && !loading && <ErrorBanner message={error} />}
          {doc && tab === 'content' && (
            <pre className="whitespace-pre-wrap break-words font-mono text-[13px] leading-relaxed text-slate-800">
              {doc.content}
            </pre>
          )}
          {doc && tab === 'cleaned' && (
            <pre className="whitespace-pre-wrap break-words font-mono text-[13px] leading-relaxed text-slate-800">
              {doc.cleaned_content ?? 'The curated record is not available.'}
            </pre>
          )}
          {doc && tab === 'curation' && <CurationPanel doc={doc} onOpen={(id) => { setCurrentId(id); setTab('content') }} />}
          {doc && tab === 'metadata' && <JsonBlock value={doc.full_metadata} />}
          {doc && tab === 'provenance' && <JsonBlock value={{ document_id: doc.id, ...doc.provenance }} />}
        </div>
      </div>
    </div>
  )
}

function JsonBlock({ value }: { value: unknown }) {
  return (
    <pre className="overflow-auto rounded-lg bg-slate-50 p-4 font-mono text-xs leading-relaxed text-slate-700">
      {JSON.stringify(value, null, 2)}
    </pre>
  )
}

function CurationPanel({ doc, onOpen }: { doc: DocumentDetail; onOpen: (id: string) => void }) {
  const c = doc.curation
  const d = doc.curation_details
  if (!c) return null
  return (
    <div className="space-y-4 text-sm">
      <div className="flex flex-wrap items-center gap-2">
        <StatusBadge status={c.status} />
        {c.status === 'duplicate' && (
          <span className="text-slate-600">
            {c.dedup_method === 'fuzzy' ? 'Near-duplicate (MinHash)' : 'Exact duplicate'} of{' '}
            {c.duplicate_of ? (
              <button className="font-mono text-xs text-indigo-600 hover:underline" onClick={() => onOpen(c.duplicate_of!)}>
                {c.duplicate_of}
              </button>
            ) : (
              'another document'
            )}
          </span>
        )}
        {c.status === 'rejected' && <span className="text-slate-600">{c.reason_labels.join(' · ')}</span>}
      </div>
      <dl className="grid grid-cols-2 gap-x-6 gap-y-1 text-xs sm:grid-cols-4">
        <dt className="text-slate-500">After cleaning</dt>
        <dd className="tabular-nums text-slate-800">{formatNumber(c.char_count)} chars</dd>
        <dt className="text-slate-500">Lines removed</dt>
        <dd className="tabular-nums text-slate-800">{c.lines_removed}</dd>
        <dt className="text-slate-500">Language</dt>
        <dd className="text-slate-800">
          {c.language ?? '—'}
          {c.language_score != null && ` (${c.language_score.toFixed(2)})`}
        </dd>
        <dt className="text-slate-500">Words</dt>
        <dd className="tabular-nums text-slate-800">{formatNumber(c.word_count)}</dd>
      </dl>
      {d && d.removed_samples.length > 0 && (
        <div>
          <h4 className="mb-1 text-xs font-semibold uppercase tracking-wide text-slate-500">Removed lines (sample)</h4>
          <ul className="space-y-0.5 font-mono text-xs text-slate-600">
            {d.removed_samples.map((line, i) => (
              <li key={i} className="truncate line-through decoration-slate-300">{line}</li>
            ))}
          </ul>
        </div>
      )}
      {d && Object.keys(d.signals).length > 0 && (
        <div>
          <h4 className="mb-1 text-xs font-semibold uppercase tracking-wide text-slate-500">
            Quality signals (IBM Data Prep Kit)
          </h4>
          <JsonBlock value={d.signals} />
        </div>
      )}
    </div>
  )
}
