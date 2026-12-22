import { useState } from 'react'
import { CircleCheck, CircleDashed, CircleX, ExternalLink, RefreshCw } from 'lucide-react'
import { api, errorMessage } from '../services/api'
import { useApi } from '../hooks/useApi'
import type { FrameworkStatus } from '../types'
import { Button, Card, ErrorBanner, PageHeader, Spinner, cx } from '../components/ui'

const MODE_LABEL: Record<FrameworkStatus['mode'], string> = {
  'in-process': 'In-process',
  'isolated-env': 'Isolated environment',
  'not-installed': 'Not installed',
  'generated-kit': 'Generates kits (trainer runs elsewhere)',
}

function StatusPill({ fw }: { fw: FrameworkStatus }) {
  if (fw.integrated && fw.available)
    return (
      <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2 py-0.5 text-xs font-medium text-emerald-700">
        <CircleCheck className="h-3.5 w-3.5" /> Active
      </span>
    )
  if (fw.integrated)
    return (
      <span className="inline-flex items-center gap-1 rounded-full bg-red-50 px-2 py-0.5 text-xs font-medium text-red-700">
        <CircleX className="h-3.5 w-3.5" /> Unavailable
      </span>
    )
  return (
    <span className="inline-flex items-center gap-1 rounded-full bg-slate-100 px-2 py-0.5 text-xs font-medium text-slate-600">
      <CircleDashed className="h-3.5 w-3.5" /> {fw.phase ?? 'Planned'}
    </span>
  )
}

export function IntegrationsPage() {
  const [refreshing, setRefreshing] = useState(false)
  const [refreshError, setRefreshError] = useState<string>()
  const { data, error, loading, reload } = useApi(() => api.integrations(), [])

  const refresh = async () => {
    setRefreshing(true)
    setRefreshError(undefined)
    try {
      await api.integrations(true)
      await reload()
    } catch (err) {
      setRefreshError(errorMessage(err))
    } finally {
      setRefreshing(false)
    }
  }

  return (
    <>
      <PageHeader
        title="Integrations"
        description="Open-source frameworks CorpusForge orchestrates, and their status on this machine."
        action={
          <Button variant="secondary" onClick={refresh} loading={refreshing}>
            <RefreshCw className="h-4 w-4" /> Re-check
          </Button>
        }
      />
      {(refreshError || error) && <ErrorBanner message={(refreshError || error)!} />}
      {loading && !data && <Spinner label="Checking frameworks…" />}
      {data && (
        <div className="grid gap-4 md:grid-cols-2">
          {data.map((fw) => (
            <Card key={fw.name} className={cx('p-5', !fw.integrated && 'bg-slate-50/50')}>
              <div className="flex items-start justify-between gap-3">
                <div>
                  <h3 className="font-semibold text-slate-900">{fw.display_name}</h3>
                  <p className="mt-0.5 text-xs text-slate-500">
                    {fw.version ? `v${fw.version} · ` : ''}
                    {MODE_LABEL[fw.mode]}
                    {fw.stages.length > 0 && ` · ${fw.stages.join(', ')}`}
                  </p>
                </div>
                <StatusPill fw={fw} />
              </div>
              {fw.message && <p className="mt-3 text-sm text-slate-600">{fw.message}</p>}
              {!fw.available && fw.install_hint && (
                <p className="mt-2 text-xs text-slate-500">
                  Install: <code className="rounded bg-slate-100 px-1 py-0.5 font-mono">{fw.install_hint}</code>
                </p>
              )}
              {Array.isArray(fw.details.ocr_engines) && (
                <p className="mt-2 text-xs text-slate-500">
                  OCR engines: {(fw.details.ocr_engines as string[]).join(', ') || 'none'}
                </p>
              )}
              {fw.details.transforms != null && typeof fw.details.transforms === 'object' && (
                <ul className="mt-2 grid grid-cols-1 gap-x-4 gap-y-0.5 text-xs text-slate-500 sm:grid-cols-2">
                  {Object.entries(fw.details.transforms as Record<string, { label: string; importable: boolean }>).map(
                    ([name, t]) => (
                      <li key={name} className={t.importable ? '' : 'text-red-600'}>
                        {t.importable ? '✓' : '✗'} {t.label}
                      </li>
                    ),
                  )}
                </ul>
              )}
              {fw.docs_url && (
                <a
                  href={fw.docs_url}
                  target="_blank"
                  rel="noreferrer"
                  className="mt-3 inline-flex items-center gap-1 text-xs text-indigo-600 hover:underline"
                >
                  Documentation <ExternalLink className="h-3 w-3" />
                </a>
              )}
            </Card>
          ))}
        </div>
      )}
    </>
  )
}
