import { Gauge } from 'lucide-react'
import { api } from '../services/api'
import { useApi } from '../hooks/useApi'

/** Phase 6 (DataTrove) was skipped on purpose; this says when a project has grown enough to need it. */
export function ScaleNotice({ projectId, refreshKey }: { projectId: string; refreshKey?: unknown }) {
  const { data } = useApi(() => api.projectScale(projectId), [projectId, refreshKey])
  if (!data || (!data.suggest_datatrove && !data.approaching)) return null
  const strong = data.suggest_datatrove
  return (
    <div role="status"
      className={strong
        ? 'flex items-start gap-3 rounded-xl border border-amber-300 bg-amber-50 p-4 text-sm text-amber-900'
        : 'flex items-start gap-3 rounded-xl border border-slate-200 bg-slate-50 p-4 text-sm text-slate-700'}>
      <Gauge className="mt-0.5 h-5 w-5 shrink-0" />
      <div>
        <p className="font-medium">{strong ? 'Time for Phase 6: DataTrove' : 'Growing corpus'}</p>
        <p className="mt-0.5">{data.advice}</p>
        {data.reasons.length > 0 && (
          <ul className="mt-1 list-disc pl-5 text-xs">{data.reasons.map((r) => <li key={r}>{r}</li>)}</ul>
        )}
      </div>
    </div>
  )
}
