import { Link } from 'react-router-dom'
import type { Job } from '../types'
import { formatDate, formatDuration } from '../utils/format'
import { StatusBadge, jobStatus } from './StatusBadge'

const JOB_TYPES: Record<string, string> = { process: 'Extraction', curate: 'Curation', dataset: 'Dataset build', synthetic: 'Synthetic generation' }

export function JobsTable({ jobs, showProject = true }: { jobs: Job[]; showProject?: boolean }) {
  return (
    <div className="overflow-x-auto">
      <table className="min-w-full text-sm">
        <thead>
          <tr className="border-b border-slate-100 text-left text-xs font-medium uppercase tracking-wide text-slate-500">
            {showProject && <th className="px-5 py-2.5">Project</th>}
            <th className="px-5 py-2.5">Job</th>
            <th className="px-5 py-2.5">Status</th>
            <th className="px-5 py-2.5">Summary</th>
            <th className="px-5 py-2.5">Started</th>
            <th className="px-5 py-2.5 text-right">Duration</th>
          </tr>
        </thead>
        <tbody className="divide-y divide-slate-100">
          {jobs.map((job) => (
            <tr key={job.id} className="hover:bg-slate-50/60">
              {showProject && (
                <td className="px-5 py-2.5 font-medium">
                  {job.project_id ? (
                    <Link to={`/projects/${job.project_id}`} className="text-indigo-600 hover:underline">
                      {job.project_name ?? job.project_id}
                    </Link>
                  ) : (
                    '—'
                  )}
                </td>
              )}
              <td className="whitespace-nowrap px-5 py-2.5 text-slate-700">{JOB_TYPES[job.job_type] ?? job.job_type}</td>
              <td className="px-5 py-2.5">
                <StatusBadge status={jobStatus(job)} />
              </td>
              <td className="max-w-md truncate px-5 py-2.5 text-slate-600" title={job.error ?? job.message ?? ''}>
                {job.error ?? job.message ?? '—'}
              </td>
              <td className="whitespace-nowrap px-5 py-2.5 text-slate-500">{formatDate(job.started_at ?? job.created_at)}</td>
              <td className="whitespace-nowrap px-5 py-2.5 text-right tabular-nums text-slate-500">
                {formatDuration(job.started_at, job.finished_at)}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
