import { Link } from 'react-router-dom'
import { FolderOpen, Plus } from 'lucide-react'
import { api } from '../services/api'
import { useApi } from '../hooks/useApi'
import { Button, Card, EmptyState, ErrorBanner, PageHeader, Spinner } from '../components/ui'
import { OBJECTIVES, formatDate, formatNumber } from '../utils/format'

export function ProjectsPage() {
  const { data, error, loading } = useApi(() => api.listProjects(), [])

  return (
    <>
      <PageHeader
        title="Projects"
        description="Each project is a corpus with its own files, processing history and datasets."
        action={
          <Link to="/projects/new">
            <Button>
              <Plus className="h-4 w-4" /> New project
            </Button>
          </Link>
        }
      />
      {error && <ErrorBanner message={error} />}
      {loading && !data && <Spinner />}
      {data && data.length === 0 && (
        <Card>
          <EmptyState
            icon={<FolderOpen className="h-8 w-8" />}
            title="No projects yet"
            description="Create a project to start building a corpus."
            action={
              <Link to="/projects/new">
                <Button>Create project</Button>
              </Link>
            }
          />
        </Card>
      )}
      {data && data.length > 0 && (
        <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
          {data.map((project) => (
            <Link key={project.id} to={`/projects/${project.id}`} className="group">
              <Card className="h-full p-5 transition-shadow group-hover:shadow-md">
                <div className="flex items-start justify-between gap-3">
                  <h3 className="font-semibold text-slate-900 group-hover:text-indigo-700">{project.name}</h3>
                  <span className="shrink-0 rounded-full bg-indigo-50 px-2 py-0.5 text-xs font-medium text-indigo-700">
                    {OBJECTIVES[project.training_objective]?.short ?? project.training_objective}
                  </span>
                </div>
                {project.description && <p className="mt-1 line-clamp-2 text-sm text-slate-500">{project.description}</p>}
                <p className="mt-2 truncate font-mono text-xs text-slate-500">{project.target_model || 'No target model'}</p>
                <div className="mt-4 grid grid-cols-3 gap-2 border-t border-slate-100 pt-3 text-center">
                  <Metric label="Files" value={project.file_count} />
                  <Metric label="Processed" value={project.processed_file_count} />
                  <Metric label="Documents" value={project.document_count} />
                </div>
                <p className="mt-3 text-xs text-slate-400">Created {formatDate(project.created_at)}</p>
              </Card>
            </Link>
          ))}
        </div>
      )}
    </>
  )
}

function Metric({ label, value }: { label: string; value: number }) {
  return (
    <div>
      <div className="text-lg font-semibold tabular-nums text-slate-800">{formatNumber(value)}</div>
      <div className="text-xs text-slate-500">{label}</div>
    </div>
  )
}
