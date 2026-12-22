import { useEffect, useState } from 'react'
import { ChevronLeft, ChevronRight, FileSearch, Search } from 'lucide-react'
import { api } from '../services/api'
import { useApi } from '../hooks/useApi'
import type { CurationStatus, SourceFile } from '../types'
import { formatNumber } from '../utils/format'
import { DocumentModal } from './DocumentModal'
import { StatusBadge } from './StatusBadge'
import { Button, EmptyState, ErrorBanner, Spinner, inputClass } from './ui'

const PAGE_SIZE = 20

interface Props {
  projectId: string
  files: SourceFile[]
  fileFilter: string
  onFileFilterChange: (id: string) => void
  curationFilter: CurationStatus | 'uncurated' | ''
  onCurationFilterChange: (value: CurationStatus | 'uncurated' | '') => void
  refreshKey: number
}

export function DocumentExplorer({
  projectId,
  files,
  fileFilter,
  onFileFilterChange,
  curationFilter,
  onCurationFilterChange,
  refreshKey,
}: Props) {
  const [offset, setOffset] = useState(0)
  const [search, setSearch] = useState('')
  const [query, setQuery] = useState('')
  const [openId, setOpenId] = useState<string | null>(null)

  useEffect(() => setOffset(0), [fileFilter, query, curationFilter])
  useEffect(() => {
    const id = window.setTimeout(() => setQuery(search.trim()), 300)
    return () => window.clearTimeout(id)
  }, [search])

  const { data, error, loading } = useApi(
    () =>
      api.listDocuments(projectId, {
        offset,
        limit: PAGE_SIZE,
        source_file_id: fileFilter || undefined,
        q: query || undefined,
        curation: curationFilter || undefined,
      }),
    [projectId, offset, fileFilter, query, curationFilter, refreshKey],
  )

  const extracted = files.filter((f) => f.document_count > 0)

  // After a refresh the current page can be past the end (e.g. fewer rejected
  // documents after re-curating): jump to the last page that has items.
  useEffect(() => {
    if (data && data.items.length === 0 && data.total > 0 && offset > 0) {
      setOffset(Math.max(0, Math.floor((data.total - 1) / PAGE_SIZE) * PAGE_SIZE))
    }
  }, [data, offset])

  // A filtered file that no longer has documents would leave an invisible filter on.
  useEffect(() => {
    if (fileFilter && files.length > 0 && !extracted.some((f) => f.id === fileFilter)) onFileFilterChange('')
  }, [fileFilter, files, extracted, onFileFilterChange])

  return (
    <div>
      <div className="flex flex-wrap gap-3 border-b border-slate-100 px-5 py-3">
        <div className="relative min-w-48 flex-1">
          <Search className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-slate-400" />
          <input
            className={`${inputClass} pl-9`}
            placeholder="Search titles and previews…"
            value={search}
            maxLength={200}
            onChange={(e) => setSearch(e.target.value)}
          />
        </div>
        <select
          className={`${inputClass} w-auto max-w-xs`}
          value={fileFilter}
          onChange={(e) => onFileFilterChange(e.target.value)}
        >
          <option value="">All files</option>
          {extracted.map((f) => (
            <option key={f.id} value={f.id}>
              {f.original_filename} ({f.document_count})
            </option>
          ))}
        </select>
        <select
          className={`${inputClass} w-auto`}
          value={curationFilter}
          onChange={(e) => onCurationFilterChange(e.target.value as CurationStatus | 'uncurated' | '')}
          aria-label="Curation status"
        >
          <option value="">Any curation status</option>
          <option value="kept">Kept</option>
          <option value="duplicate">Duplicates</option>
          <option value="rejected">Rejected</option>
          <option value="uncurated">Not curated</option>
        </select>
      </div>

      {error && (
        <div className="p-5">
          <ErrorBanner message={error} />
        </div>
      )}
      {loading && !data && <Spinner />}
      {data && data.items.length === 0 && (
        <EmptyState
          icon={<FileSearch className="h-8 w-8" />}
          title={query || fileFilter || curationFilter ? 'No matching documents' : 'No documents extracted yet'}
          description={
            query || fileFilter || curationFilter
              ? 'Try a different search, file or curation status.'
              : 'Upload files and run extraction to populate this view.'
          }
        />
      )}
      {data && data.items.length > 0 && (
        <>
          <ul className="divide-y divide-slate-100">
            {data.items.map((doc) => (
              <li key={doc.id}>
                <button
                  onClick={() => setOpenId(doc.id)}
                  className="block w-full px-5 py-3 text-left transition-colors hover:bg-slate-50"
                >
                  <div className="flex flex-wrap items-center gap-x-2 gap-y-1 text-xs text-slate-500">
                    <span className="rounded bg-slate-100 px-1.5 py-0.5 font-mono uppercase text-slate-600">{doc.format}</span>
                    <span className="font-medium text-slate-700">{doc.title || doc.source_file}</span>
                    {doc.title && <span>· {doc.source_file}</span>}
                    {doc.page_start != null && (
                      <span>
                        · p.{doc.page_start}
                        {doc.page_end !== doc.page_start && `–${doc.page_end}`}
                      </span>
                    )}
                    {typeof doc.metadata.row_number === 'number' && <span>· row {doc.metadata.row_number}</span>}
                    {typeof doc.metadata.line_number === 'number' && <span>· line {doc.metadata.line_number}</span>}
                    <span className="ml-auto tabular-nums">
                      {formatNumber(doc.char_count)} chars{doc.language && ` · ${doc.language}`}
                    </span>
                    {doc.curation && <StatusBadge status={doc.curation.status} />}
                  </div>
                  {doc.curation && doc.curation.status !== 'kept' && (
                    <p className="mt-1 text-xs text-slate-500">
                      {doc.curation.status === 'duplicate'
                        ? `${doc.curation.dedup_method === 'fuzzy' ? 'Near-duplicate' : 'Exact duplicate'} of another document`
                        : doc.curation.reason_labels.join(' · ')}
                    </p>
                  )}
                  <p className="mt-1 line-clamp-2 text-sm text-slate-600">{doc.preview}</p>
                </button>
              </li>
            ))}
          </ul>
          <div className="flex items-center justify-between border-t border-slate-100 px-5 py-3 text-sm text-slate-500">
            <span>
              {formatNumber(offset + 1)}–{formatNumber(Math.min(offset + PAGE_SIZE, data.total))} of{' '}
              {formatNumber(data.total)}
            </span>
            <div className="flex gap-2">
              <Button variant="secondary" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}>
                <ChevronLeft className="h-4 w-4" /> Prev
              </Button>
              <Button
                variant="secondary"
                disabled={offset + PAGE_SIZE >= data.total}
                onClick={() => setOffset(offset + PAGE_SIZE)}
              >
                Next <ChevronRight className="h-4 w-4" />
              </Button>
            </div>
          </div>
        </>
      )}
      {openId && <DocumentModal documentId={openId} onClose={() => setOpenId(null)} />}
    </div>
  )
}
