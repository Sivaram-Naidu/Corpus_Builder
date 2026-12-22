import { Play, SlidersHorizontal, TriangleAlert } from 'lucide-react'
import { useState } from 'react'
import type { CurationRequest, CurationStatus, CurationSummary, SystemInfo } from '../types'
import { formatDate, formatNumber } from '../utils/format'
import { CurationOptionsPanel } from './CurationOptionsPanel'
import { Button, Card, CardHeader, cx } from './ui'

const CLEANING_RULES: Record<string, string> = {
  navigation: 'navigation bars',
  boilerplate_phrase: 'cookie/legal/footer lines',
  page_number: 'page numbers',
  custom_pattern: 'custom patterns',
}

interface Props {
  summary?: CurationSummary
  options?: CurationRequest
  onOptionsChange: (value: CurationRequest) => void
  capabilities?: SystemInfo['capabilities']
  busy: boolean
  starting: boolean
  documentCount: number
  onRun: () => void
  onShow: (status: CurationStatus | 'uncurated') => void
}

export function CurationCard({
  summary,
  options,
  onOptionsChange,
  capabilities,
  busy,
  starting,
  documentCount,
  onRun,
  onShow,
}: Props) {
  const [showOptions, setShowOptions] = useState(false)
  const latest = summary?.latest_job
  const failed = latest && latest.status === 'failed'
  const engineLabel = summary?.engine === 'dpk' ? 'IBM Data Prep Kit' : summary?.engine === 'native' ? 'native engine' : null

  return (
    <Card>
      <CardHeader
        title="Clean, deduplicate & filter"
        description={
          summary?.curated
            ? `Last curated ${formatDate(summary.finished_at)} with the ${engineLabel}. Nothing is deleted: every document keeps its verdict and provenance.`
            : 'Cleans every extracted document, links duplicates to their original and rejects low-quality text, with the reason recorded.'
        }
        action={
          <div className="flex items-center gap-2">
            <Button variant="ghost" onClick={() => setShowOptions((s) => !s)} aria-expanded={showOptions}>
              <SlidersHorizontal className="h-4 w-4" /> Options
            </Button>
            <Button onClick={onRun} loading={starting} disabled={busy || !options || documentCount === 0}>
              <Play className="h-4 w-4" />
              {summary?.curated ? 'Re-run curation' : 'Run curation'}
            </Button>
          </div>
        }
      />
      <div className="space-y-5 p-5">
        {showOptions && options && (
          <div className="rounded-lg border border-slate-200 bg-slate-50/50 p-4">
            <CurationOptionsPanel value={options} onChange={onOptionsChange} capabilities={capabilities} disabled={busy} />
          </div>
        )}
        {documentCount === 0 && <p className="text-sm text-slate-500">Run extraction first: there are no documents to curate yet.</p>}
        {failed && (
          <p className="rounded-lg bg-red-50 px-3 py-2 text-sm text-red-700">
            The last curation run failed: {latest.error}. The previous results (if any) are unchanged.
          </p>
        )}

        {summary?.curated && (
          <>
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
              <Tile label="Kept" value={summary.kept} tone="emerald" onClick={() => onShow('kept')}
                hint={`${formatNumber(summary.kept_characters)} chars`} />
              <Tile label="Duplicates" value={summary.duplicates} tone="amber" onClick={() => onShow('duplicate')}
                hint={Object.entries(summary.duplicates_by_method).map(([m, n]) => `${n} ${m === 'fuzzy' ? 'near' : m}`).join(' · ') || undefined} />
              <Tile label="Rejected" value={summary.rejected} tone="red" onClick={() => onShow('rejected')} />
              <Tile label="Not curated" value={summary.not_curated} tone="slate" onClick={() => onShow('uncurated')}
                hint={summary.not_curated ? 'Re-extracted since: re-run' : undefined} />
            </div>

            <div className="grid gap-5 text-sm md:grid-cols-3">
              <div>
                <h4 className="mb-1.5 text-xs font-semibold uppercase tracking-wide text-slate-500">Cleaning</h4>
                <p className="text-slate-700">{formatNumber(summary.lines_removed)} line(s) removed</p>
                <ul className="mt-1 space-y-0.5 text-xs text-slate-500">
                  {Object.entries(summary.lines_removed_by_rule).map(([rule, n]) => (
                    <li key={rule}>
                      {n} × {CLEANING_RULES[rule] ?? rule}
                    </li>
                  ))}
                </ul>
              </div>
              <div>
                <h4 className="mb-1.5 text-xs font-semibold uppercase tracking-wide text-slate-500">Rejected by rule</h4>
                {summary.rejected_by_rule.length === 0 ? (
                  <p className="text-slate-500">No documents rejected.</p>
                ) : (
                  <ul className="space-y-0.5">
                    {summary.rejected_by_rule.map((r) => (
                      <li key={r.id} className="flex justify-between gap-3 text-slate-700">
                        <span>{r.label}</span>
                        <span className="tabular-nums text-slate-500">{r.count}</span>
                      </li>
                    ))}
                  </ul>
                )}
              </div>
              <div>
                <h4 className="mb-1.5 text-xs font-semibold uppercase tracking-wide text-slate-500">Kept languages</h4>
                <p className="text-slate-700">
                  {Object.entries(summary.kept_languages).map(([lang, n]) => `${lang} (${n})`).join(', ') || '—'}
                </p>
              </div>
            </div>

            {summary.skipped.length > 0 && (
              <p className="flex items-start gap-2 rounded-lg bg-amber-50 px-3 py-2 text-xs text-amber-800">
                <TriangleAlert className="mt-0.5 h-4 w-4 shrink-0" />
                <span>
                  Skipped on the native engine: {summary.skipped.map((s) => s.label).join('; ')}. Install IBM Data Prep
                  Kit (<code>python scripts/setup_engine.py dpk --prefetch-models</code>) to run them.
                </span>
              </p>
            )}
          </>
        )}
      </div>
    </Card>
  )
}

const TONES = {
  emerald: 'border-emerald-200 bg-emerald-50/60 text-emerald-800',
  amber: 'border-amber-200 bg-amber-50/60 text-amber-800',
  red: 'border-red-200 bg-red-50/60 text-red-800',
  slate: 'border-slate-200 bg-slate-50 text-slate-700',
}

function Tile({ label, value, tone, hint, onClick }: {
  label: string
  value: number
  tone: keyof typeof TONES
  hint?: string
  onClick: () => void
}) {
  return (
    <button
      onClick={onClick}
      className={cx('rounded-lg border px-3 py-2.5 text-left transition hover:shadow-sm', TONES[tone])}
      title={`Show ${label.toLowerCase()} documents`}
    >
      <div className="text-2xl font-semibold tabular-nums">{formatNumber(value)}</div>
      <div className="text-xs font-medium">{label}</div>
      {hint && <div className="mt-0.5 truncate text-[11px] opacity-75">{hint}</div>}
    </button>
  )
}
