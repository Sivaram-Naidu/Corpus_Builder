import { useEffect, useState } from 'react'
import { CircleCheck, CircleDashed, CircleX, Clock, LoaderCircle, TriangleAlert } from 'lucide-react'
import type { Job, JobStage } from '../types'
import { api, errorMessage } from '../services/api'
import { formatDuration } from '../utils/format'
import { ProgressBar, cx } from './ui'
import { StatusBadge, jobStatus } from './StatusBadge'

/** The full target pipeline and the framework mapped to each stage.
 *  Stages not yet implemented are shown as upcoming. */
const PIPELINE: { name: string; label: string; framework: string; phase?: string }[] = [
  { name: 'validation', label: 'File validation', framework: 'CorpusForge (custom)' },
  { name: 'extraction', label: 'Extraction', framework: 'Docling + native parsers' },
  { name: 'cleaning', label: 'Cleaning & normalization', framework: 'ftfy + CorpusForge rules' },
  { name: 'deduplication', label: 'Deduplication', framework: 'IBM Data Prep Kit' },
  { name: 'filtering', label: 'Quality filtering', framework: 'IBM Data Prep Kit' },
  { name: 'transformation', label: 'Transformation', framework: 'Hugging Face Datasets' },
  { name: 'dataset_validation', label: 'Dataset validation', framework: 'Hugging Face Datasets' },
  { name: 'export', label: 'Export', framework: 'Hugging Face Datasets' },
]

function StageIcon({ stage }: { stage?: JobStage }) {
  const cls = 'h-5 w-5'
  switch (stage?.status) {
    case 'completed':
      return <CircleCheck className={cx(cls, 'text-emerald-500')} />
    case 'completed_with_errors':
      return <TriangleAlert className={cx(cls, 'text-amber-500')} />
    case 'failed':
      return <CircleX className={cx(cls, 'text-red-500')} />
    case 'running':
      return <LoaderCircle className={cx(cls, 'animate-spin text-blue-500')} />
    case 'pending':
      return <Clock className={cx(cls, 'text-slate-400')} />
    default:
      return <CircleDashed className={cx(cls, 'text-slate-300')} />
  }
}

function statSummary(stats: Record<string, unknown>): string[] {
  const out: string[] = []
  const n = (key: string) => (typeof stats[key] === 'number' ? (stats[key] as number) : undefined)
  if (n('passed') !== undefined) out.push(n('checked') !== undefined ? `${n('passed')}/${n('checked')} passed` : `${n('passed')} passed`)
  if (n('documents') !== undefined) out.push(`${n('documents')} documents`)
  if (n('files_failed')) out.push(`${n('files_failed')} file(s) failed`)
  if (n('total_chars') !== undefined) out.push(`${new Intl.NumberFormat().format(n('total_chars')!)} chars`)
  if (n('lines_removed') !== undefined) out.push(`${n('lines_removed')} line(s) removed`)
  if (n('unique_documents') !== undefined) out.push(`${n('unique_documents')} unique`)
  if (n('accepted') !== undefined) out.push(`${n('accepted')} accepted · ${n('rejected')} rejected`)
  if (n('rows') !== undefined) out.push(`${n('rows')} rows`)
  const splits = stats.splits as Record<string, number> | undefined
  if (splits) out.push(Object.entries(splits).filter(([, v]) => v).map(([k, v]) => `${v} ${k}`).join(' · '))
  if (n('files') !== undefined) out.push(`${n('files')} files`)
  return out
}

function frameworksUsed(stats: Record<string, unknown>): string | null {
  if (typeof stats.framework === 'string') return stats.framework
  const used = stats.frameworks as Record<string, number> | undefined
  if (!used || Object.keys(used).length === 0) return null
  return Object.entries(used)
    .map(([name, files]) => `${name} (${files})`)
    .join(', ')
}

/** `job` is shown in the header (latest job of any kind). Stages come from the
 *  latest extraction, curation and dataset-build jobs. */
export function PipelineStatus({
  job,
  extractionJob,
  curationJob,
  datasetJob,
}: {
  job?: Job
  extractionJob?: Job
  curationJob?: Job
  datasetJob?: Job
}) {
  const byName = new Map(
    [...(extractionJob?.stages ?? []), ...(curationJob?.stages ?? []), ...(datasetJob?.stages ?? [])].map((s) => [s.name, s]),
  )
  const active = job && (job.status === 'queued' || job.status === 'running')
  const [cancelling, setCancelling] = useState(false)
  const [cancelError, setCancelError] = useState<string | null>(null)
  const cancel = async () => {
    if (!job) return
    setCancelling(true)
    setCancelError(null)
    try {
      await api.cancelJob(job.id)
    } catch (e) {
      setCancelError(errorMessage(e))
      setCancelling(false)
    }
  }
  useEffect(() => { if (!active) setCancelling(false) }, [active])

  return (
    <div>
      {job && (
        <div className="mb-4">
          <div className="mb-1.5 flex items-center justify-between gap-3 text-xs">
            <div className="flex items-center gap-2">
              <StatusBadge status={jobStatus(job)} />
              {jobStatus(job) !== 'failed' && <span className="text-slate-500">{job.message}</span>}
            </div>
            <div className="flex items-center gap-3">
              <span className="text-slate-400">{Math.round(job.progress * 100)}%</span>
              {active && (
                <button
                  type="button"
                  onClick={cancel}
                  disabled={cancelling || job.cancel_requested}
                  className="rounded-md border border-slate-300 bg-white px-2 py-0.5 font-medium text-slate-700 hover:bg-slate-50 disabled:text-slate-400"
                  title="Stops at the next file or document; finished work is kept"
                >
                  {cancelling || job.cancel_requested ? 'Cancelling…' : 'Cancel'}
                </button>
              )}
            </div>
          </div>
          {active && <ProgressBar value={job.progress} />}
          {job.error && jobStatus(job) === 'failed' && <p className="mt-2 text-xs text-red-600">{job.error}</p>}
          {cancelError && <p className="mt-2 text-xs text-red-600">{cancelError}</p>}
        </div>
      )}
      <ol className="grid gap-2 sm:grid-cols-2 xl:grid-cols-3">
        {PIPELINE.map((def, index) => {
          const stage = byName.get(def.name)
          const upcoming = !!def.phase && !stage
          return (
            <li
              key={def.name}
              className={cx(
                'rounded-lg border px-3 py-2.5',
                upcoming ? 'border-dashed border-slate-200 bg-slate-50/50' : 'border-slate-200 bg-white',
              )}
            >
              <div className="flex items-center gap-2">
                <StageIcon stage={stage} />
                <span className={cx('text-sm font-medium', upcoming ? 'text-slate-400' : 'text-slate-800')}>
                  {index + 1}. {def.label}
                </span>
              </div>
              <div className="mt-0.5 pl-7 text-[11px] font-medium text-indigo-600/80">
                {(stage && frameworksUsed(stage.stats)) ?? def.framework}
              </div>
              <div className="mt-1 pl-7 text-xs text-slate-500">
                {upcoming ? (
                  <span className="text-slate-400">Coming in {def.phase}</span>
                ) : stage ? (
                  <>
                    {stage.status === 'pending' ? 'Waiting' : stage.message ?? stage.status}
                    {stage.started_at && (
                      <span className="text-slate-400"> · {formatDuration(stage.started_at, stage.finished_at)}</span>
                    )}
                    {statSummary(stage.stats).length > 0 && (
                      <div className="mt-0.5 text-slate-400">{statSummary(stage.stats).join(' · ')}</div>
                    )}
                  </>
                ) : (
                  'Not run yet'
                )}
              </div>
            </li>
          )
        })}
      </ol>
    </div>
  )
}
