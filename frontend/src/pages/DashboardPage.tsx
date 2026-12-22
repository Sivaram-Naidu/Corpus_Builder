import { Link } from 'react-router-dom'
import { Database, FileCheck, FileText, FolderOpen, Layers, Plus } from 'lucide-react'
import type { ReactNode } from 'react'
import { api } from '../services/api'
import { useApi, usePolling } from '../hooks/useApi'
import { JobsTable } from '../components/JobsTable'
import { Button, Card, CardHeader, EmptyState, ErrorBanner, PageHeader, Spinner } from '../components/ui'
import { formatCompact, formatNumber } from '../utils/format'

function StatCard({ label, value, hint, icon }: { label: string; value: string; hint?: string; icon: ReactNode }) {
  return (
    <Card className="p-5">
      <div className="flex items-start justify-between">
        <div>
          <p className="text-xs font-medium uppercase tracking-wide text-slate-500">{label}</p>
          <p className="mt-2 text-2xl font-semibold tabular-nums text-slate-900">{value}</p>
          {hint && <p className="mt-1 text-xs text-slate-500">{hint}</p>}
        </div>
        <div className="rounded-lg bg-indigo-50 p-2 text-indigo-600">{icon}</div>
      </div>
    </Card>
  )
}

export function DashboardPage() {
  const { data, error, loading, reload } = useApi(() => api.stats(), [])
  const hasActive = data?.recent_jobs.some((j) => j.status === 'queued' || j.status === 'running') ?? false
  usePolling(reload, 2000, hasActive)

  return (
    <>
      <PageHeader
        title="Dashboard"
        description="Overview of your corpora and processing activity."
        action={
          <Link to="/projects/new">
            <Button>
              <Plus className="h-4 w-4" /> New project
            </Button>
          </Link>
        }
      />
      {error && <ErrorBanner message={`Could not reach the API: ${error}`} />}
      {loading && !data && <Spinner />}
      {data && (
        <div className="space-y-6">
          {data.scale_suggestions.length > 0 && (
            <div role="status" className="rounded-xl border border-amber-300 bg-amber-50 p-4 text-sm text-amber-900">
              <p className="font-medium">Time for Phase 6: DataTrove</p>
              <p className="mt-0.5">These projects are large for the laptop-scale engines. DataTrove processes a corpus in shards and can run on several machines.</p>
              <ul className="mt-1 list-disc pl-5 text-xs">
                {data.scale_suggestions.map((s) => (
                  <li key={s.project_id}><Link className="underline" to={`/projects/${s.project_id}`}>{s.project_name}</Link>: {s.reasons.join('; ')}</li>
                ))}
              </ul>
            </div>
          )}
          <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-5">
            <StatCard label="Projects" value={formatNumber(data.total_projects)} icon={<FolderOpen className="h-5 w-5" />} />
            <StatCard
              label="Uploaded files"
              value={formatNumber(data.uploaded_files)}
              hint={
                Object.entries(data.files_by_format)
                  .sort((a, b) => b[1] - a[1])
                  .map(([fmt, n]) => `${fmt} ${n}`)
                  .join(' · ') || undefined
              }
              icon={<FileText className="h-5 w-5" />}
            />
            <StatCard
              label="Processed files"
              value={formatNumber(data.processed_files)}
              hint={data.failed_files ? `${data.failed_files} failed` : undefined}
              icon={<FileCheck className="h-5 w-5" />}
            />
            <StatCard
              label="Extracted documents"
              value={formatNumber(data.extracted_documents)}
              hint={`${formatCompact(data.total_characters)} characters`}
              icon={<Layers className="h-5 w-5" />}
            />
            <StatCard
              label="Generated datasets"
              value={formatNumber(data.generated_datasets)}
              hint="Training datasets built and exported"
              icon={<Database className="h-5 w-5" />}
            />
          </div>

          <Card>
            <CardHeader title="Recent processing jobs" description="Latest pipeline runs across all projects." />
            {data.recent_jobs.length === 0 ? (
              <EmptyState
                title="No jobs yet"
                description="Create a project, upload documents and run extraction."
                action={
                  <Link to="/projects/new">
                    <Button variant="secondary">Create a project</Button>
                  </Link>
                }
              />
            ) : (
              <JobsTable jobs={data.recent_jobs} />
            )}
          </Card>
        </div>
      )}
    </>
  )
}
