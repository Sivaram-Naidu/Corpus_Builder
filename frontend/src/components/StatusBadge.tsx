import { cx } from './ui'

const STYLES: Record<string, { label: string; className: string }> = {
  uploaded: { label: 'Uploaded', className: 'bg-slate-100 text-slate-700' },
  pending: { label: 'Pending', className: 'bg-slate-100 text-slate-600' },
  queued: { label: 'Queued', className: 'bg-slate-100 text-slate-700' },
  processing: { label: 'Processing', className: 'bg-blue-50 text-blue-700' },
  running: { label: 'Running', className: 'bg-blue-50 text-blue-700' },
  extracted: { label: 'Extracted', className: 'bg-emerald-50 text-emerald-700' },
  completed: { label: 'Completed', className: 'bg-emerald-50 text-emerald-700' },
  completed_with_errors: { label: 'Completed with errors', className: 'bg-amber-50 text-amber-700' },
  failed: { label: 'Failed', className: 'bg-red-50 text-red-700' },
  cancelled: { label: 'Cancelled', className: 'bg-slate-100 text-slate-700' },
  skipped: { label: 'Skipped', className: 'bg-slate-100 text-slate-500' },
  kept: { label: 'Kept', className: 'bg-emerald-50 text-emerald-700' },
  duplicate: { label: 'Duplicate', className: 'bg-amber-50 text-amber-700' },
  rejected: { label: 'Rejected', className: 'bg-red-50 text-red-700' },
  uncurated: { label: 'Not curated', className: 'bg-slate-100 text-slate-500' },
}

/** A failed job that someone cancelled shows as cancelled, not as an error. */
export function jobStatus(job: { status: string; cancel_requested?: boolean }): string {
  return job.status === 'failed' && job.cancel_requested ? 'cancelled' : job.status
}

export function StatusBadge({ status }: { status: string }) {
  const style = STYLES[status] ?? { label: status, className: 'bg-slate-100 text-slate-700' }
  const active = status === 'running' || status === 'processing'
  return (
    <span
      className={cx(
        'inline-flex items-center gap-1.5 whitespace-nowrap rounded-full px-2 py-0.5 text-xs font-medium',
        style.className,
      )}
    >
      <span className={cx('h-1.5 w-1.5 rounded-full bg-current', active && 'animate-pulse')} />
      {style.label}
    </span>
  )
}
