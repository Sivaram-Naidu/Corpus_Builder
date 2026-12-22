import { useState } from 'react'
import { AlertTriangle, CheckCircle2, Download, Info, OctagonAlert, Table2, BarChart3 } from 'lucide-react'
import { api } from '../services/api'
import { useApi } from '../hooks/useApi'
import type { CountBin, FindingSeverity, ProjectQuality } from '../types'
import { formatNumber } from '../utils/format'
import { Card, CardHeader, ErrorBanner, Spinner, cx } from './ui'

// Phase 8: where the documents went, what the kept corpus looks like, and what to fix.
// Every chart here is one series, so one validated colour (indigo-600, passes contrast and
// lightness checks on white). Values and labels stay in text colours, never the bar colour.

const SEVERITY: Record<FindingSeverity, { label: string; icon: typeof Info; tone: string }> = {
  critical: { label: 'Critical', icon: OctagonAlert, tone: 'border-red-200 bg-red-50 text-red-900' },
  warning: { label: 'Warning', icon: AlertTriangle, tone: 'border-amber-200 bg-amber-50 text-amber-900' },
  info: { label: 'Note', icon: Info, tone: 'border-slate-200 bg-slate-50 text-slate-800' },
  good: { label: 'OK', icon: CheckCircle2, tone: 'border-emerald-200 bg-emerald-50 text-emerald-900' },
}

export function QualityCard({ projectId, refreshKey }: { projectId: string; refreshKey: number }) {
  const quality = useApi(() => api.projectQuality(projectId), [projectId, refreshKey])
  const [asTable, setAsTable] = useState(false)
  const q = quality.data

  return (
    <Card>
      <CardHeader
        title="Quality & processing report"
        description="Where your documents went, what the kept corpus looks like, and what to fix before training."
        action={
          <div className="flex shrink-0 flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => setAsTable((v) => !v)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
              aria-pressed={asTable}
            >
              {asTable ? <BarChart3 className="h-3.5 w-3.5" /> : <Table2 className="h-3.5 w-3.5" />}
              {asTable ? 'Charts' : 'Tables'}
            </button>
            <a
              href={api.reportUrl(projectId, 'md')}
              download
              className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-2.5 py-1.5 text-xs font-medium text-white hover:bg-indigo-700"
            >
              <Download className="h-3.5 w-3.5" /> Report
            </a>
            <a
              href={api.reportUrl(projectId, 'json')}
              download
              className="text-xs font-medium text-indigo-700 underline-offset-2 hover:underline"
              title="Machine-readable report with every job's full settings"
            >
              JSON
            </a>
          </div>
        }
      />
      <div className="space-y-6 px-5 py-4">
        {quality.loading && !q && <Spinner />}
        {quality.error && <ErrorBanner message={quality.error} />}
        {q && <QualityBody q={q} asTable={asTable} />}
      </div>
    </Card>
  )
}

function QualityBody({ q, asTable }: { q: ProjectQuality; asTable: boolean }) {
  const t = q.totals
  const funnel: CountBin[] = q.funnel.map((s) => ({ label: s.stage, count: s.count }))
  const rules: CountBin[] = q.rejected_by_rule.map((r) => ({ label: r.label, count: r.count }))
  const kept = q.lengths.histogram.reduce((n, b) => n + b.count, 0)
  const pairs = Object.values(q.synthetic.by_status).reduce((n, v) => n + v, 0)

  return (
    <>
      <section aria-labelledby="q-findings">
        <h3 id="q-findings" className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500">Findings</h3>
        <ul className="space-y-2">
          {q.findings.map((f, i) => {
            const s = SEVERITY[f.severity]
            const Icon = s.icon
            return (
              <li key={i} className={cx('flex gap-2.5 rounded-lg border px-3 py-2 text-sm', s.tone)}>
                <Icon className="mt-0.5 h-4 w-4 shrink-0" aria-hidden />
                <div className="min-w-0">
                  <span className="font-semibold">{s.label}: {f.title}.</span>{' '}
                  <span className="text-slate-700">{f.detail}</span>
                </div>
              </li>
            )
          })}
        </ul>
      </section>

      <div className="grid gap-6 lg:grid-cols-2">
        <section aria-labelledby="q-funnel">
          <h3 id="q-funnel" className="mb-1 text-xs font-semibold uppercase tracking-wide text-slate-500">Pipeline</h3>
          <p className="mb-2 text-xs text-slate-500">
            {q.curated
              ? `${formatNumber(t.kept)} kept · ${formatNumber(t.duplicates)} duplicates · ${formatNumber(t.rejected)} rejected · ${formatNumber(t.lines_removed)} lines cleaned`
              : 'Not curated yet.'}
          </p>
          {asTable ? <CountTable rows={funnel} head={['Stage', 'Count']} /> : <HBars rows={funnel} unit="" />}
        </section>

        <section aria-labelledby="q-lengths">
          <h3 id="q-lengths" className="mb-1 text-xs font-semibold uppercase tracking-wide text-slate-500">
            Kept document length (characters)
          </h3>
          <p className="mb-2 text-xs text-slate-500">
            {kept ? `Median ${formatNumber(q.lengths.median)} · 95th percentile ${formatNumber(q.lengths.p95)}` : 'No kept documents yet.'}
          </p>
          {kept > 0 && (asTable
            ? <CountTable rows={q.lengths.histogram} head={['Characters', 'Documents']} />
            : <Columns rows={q.lengths.histogram} unit="documents" />)}
        </section>

        {rules.length > 0 && (
          <section aria-labelledby="q-rules">
            <h3 id="q-rules" className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500">Rejections by rule</h3>
            {asTable ? <CountTable rows={rules} head={['Rule', 'Documents']} /> : <HBars rows={rules} unit="documents" />}
          </section>
        )}

        {q.languages.length > 0 && (
          <section aria-labelledby="q-langs">
            <h3 id="q-langs" className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500">Languages (kept)</h3>
            <table className="w-full text-sm">
              <thead><tr className="text-left text-xs text-slate-500">
                <th className="py-1 font-medium">Language</th><th className="py-1 text-right font-medium">Documents</th>
                <th className="py-1 text-right font-medium">Mean confidence</th></tr></thead>
              <tbody className="divide-y divide-slate-100">
                {q.languages.slice(0, 8).map((l) => (
                  <tr key={l.language}><td className="py-1 text-slate-800">{l.language}</td>
                    <td className="py-1 text-right tabular-nums text-slate-700">{formatNumber(l.count)}</td>
                    <td className="py-1 text-right tabular-nums text-slate-700">{l.mean_score.toFixed(2)}</td></tr>
                ))}
              </tbody>
            </table>
          </section>
        )}

        {pairs > 0 && (
          <section aria-labelledby="q-synth">
            <h3 id="q-synth" className="mb-1 text-xs font-semibold uppercase tracking-wide text-slate-500">Synthetic pairs</h3>
            <p className="mb-2 text-xs text-slate-500">
              {Object.entries(q.synthetic.by_status).map(([k, v]) => `${formatNumber(v)} ${k}`).join(' · ')}
              {q.synthetic.mean_rating !== null && ` · mean judge score ${q.synthetic.mean_rating}/10`}
            </p>
            {q.synthetic.rated > 0 && (asTable
              ? <CountTable rows={q.synthetic.rating_histogram} head={['Judge score', 'Pairs']} />
              : <Columns rows={q.synthetic.rating_histogram} unit="pairs" />)}
          </section>
        )}

        {q.signals.length > 0 && (
          <section aria-labelledby="q-signals">
            <h3 id="q-signals" className="mb-1 text-xs font-semibold uppercase tracking-wide text-slate-500">Quality signals</h3>
            <p className="mb-2 text-xs text-slate-500">Median (10th–90th percentile) for kept and rejected documents.</p>
            <div className="overflow-x-auto">
              <table className="w-full text-sm">
                <thead><tr className="text-left text-xs text-slate-500">
                  <th className="py-1 font-medium">Signal</th><th className="py-1 font-medium">Kept</th>
                  <th className="py-1 font-medium">Rejected</th></tr></thead>
                <tbody className="divide-y divide-slate-100">
                  {q.signals.map((s) => (
                    <tr key={s.signal}>
                      <td className="py-1 pr-3 font-mono text-xs text-slate-800">{s.signal}</td>
                      <td className="py-1 pr-3 tabular-nums text-slate-700">{fmtQ(s.kept)}</td>
                      <td className="py-1 tabular-nums text-slate-700">{fmtQ(s.rejected)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        )}
      </div>
    </>
  )
}

function fmtQ(v: { median: number; p10: number; p90: number } | null): string {
  if (!v) return '–'
  const f = (n: number) => (Math.abs(n) >= 100 ? formatNumber(Math.round(n)) : String(Number(n.toFixed(3))))
  return `${f(v.median)} (${f(v.p10)}–${f(v.p90)})`
}

/** Horizontal bars: magnitude per named stage/rule. Thin bars, rounded data end, value in text ink. */
function HBars({ rows, unit }: { rows: CountBin[]; unit: string }) {
  const [hover, setHover] = useState<number | null>(null)
  const max = Math.max(1, ...rows.map((r) => r.count))
  return (
    <ul className="space-y-1.5" role="list">
      {rows.map((r, i) => (
        <li
          key={r.label}
          className={cx('rounded px-1 py-0.5', hover === i && 'bg-slate-50')}
          onMouseEnter={() => setHover(i)}
          onMouseLeave={() => setHover(null)}
          aria-label={`${r.label}: ${formatNumber(r.count)}${unit ? ` ${unit}` : ''}`}
        >
          <div className="flex items-baseline justify-between gap-3 text-xs">
            <span className="truncate text-slate-700" title={r.label}>{r.label}</span>
            <span className="shrink-0 tabular-nums text-slate-900">{formatNumber(r.count)}</span>
          </div>
          <div className="mt-1 h-2 w-full rounded-r bg-slate-100">
            <div className="h-2 rounded-r bg-indigo-600" style={{ width: `${(100 * r.count) / max}%` }} />
          </div>
        </li>
      ))}
    </ul>
  )
}

/** Vertical columns for a histogram, with a hover readout above the plot. */
function Columns({ rows, unit }: { rows: CountBin[]; unit: string }) {
  const [hover, setHover] = useState<number | null>(null)
  const max = Math.max(1, ...rows.map((r) => r.count))
  const shown = hover !== null ? rows[hover] : null
  return (
    <div>
      <div className="mb-1 h-4 text-xs text-slate-700" aria-live="polite">
        {shown ? <><span className="font-medium">{shown.label}</span>: {formatNumber(shown.count)} {unit}</> : ' '}
      </div>
      <div className="flex h-28 items-end gap-0.5 border-b border-slate-300" role="list">
        {rows.map((r, i) => (
          <div
            key={r.label}
            role="listitem"
            aria-label={`${r.label}: ${formatNumber(r.count)} ${unit}`}
            className="flex h-full flex-1 cursor-default items-end"
            onMouseEnter={() => setHover(i)}
            onMouseLeave={() => setHover(null)}
          >
            <div
              className={cx('w-full rounded-t', hover === i ? 'bg-indigo-700' : 'bg-indigo-600', r.count === 0 && 'opacity-0')}
              style={{ height: `${Math.max(r.count ? 2 : 0, (100 * r.count) / max)}%` }}
            />
          </div>
        ))}
      </div>
      <div className="mt-1 flex gap-0.5">
        {rows.map((r) => (
          <span key={r.label} className="flex-1 truncate text-center text-[10px] text-slate-500">{r.label}</span>
        ))}
      </div>
    </div>
  )
}

function CountTable({ rows, head }: { rows: CountBin[]; head: [string, string] }) {
  return (
    <table className="w-full text-sm">
      <thead><tr className="text-left text-xs text-slate-500">
        <th className="py-1 font-medium">{head[0]}</th><th className="py-1 text-right font-medium">{head[1]}</th></tr></thead>
      <tbody className="divide-y divide-slate-100">
        {rows.map((r) => (
          <tr key={r.label}><td className="py-1 text-slate-800">{r.label}</td>
            <td className="py-1 text-right tabular-nums text-slate-700">{formatNumber(r.count)}</td></tr>
        ))}
      </tbody>
    </table>
  )
}
