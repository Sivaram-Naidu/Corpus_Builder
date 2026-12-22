import { Fragment, useState, type ReactNode } from 'react'
import { ChevronDown, ChevronRight, TriangleAlert } from 'lucide-react'
import type { SourceFile } from '../types'
import { formatBytes, formatDate, formatNumber } from '../utils/format'
import { StatusBadge } from './StatusBadge'

export function FilesTable({ files, onSelectFile }: { files: SourceFile[]; onSelectFile?: (id: string) => void }) {
  const [expanded, setExpanded] = useState<string | null>(null)

  return (
    <div className="overflow-x-auto">
      <table className="min-w-full text-sm">
        <thead>
          <tr className="border-b border-slate-100 text-left text-xs font-medium uppercase tracking-wide text-slate-500">
            <th className="w-8 px-3 py-2.5" />
            <th className="px-3 py-2.5">File</th>
            <th className="px-3 py-2.5">Format</th>
            <th className="px-3 py-2.5 text-right">Size</th>
            <th className="px-3 py-2.5">Status</th>
            <th className="px-3 py-2.5 text-right">Documents</th>
            <th className="px-3 py-2.5">Uploaded</th>
          </tr>
        </thead>
        <tbody className="divide-y divide-slate-100">
          {files.map((file) => {
            const warnings = file.extraction_info.warnings ?? []
            const isOpen = expanded === file.id
            return (
              <Fragment key={file.id}>
                <tr className="hover:bg-slate-50/60">
                  <td className="px-3 py-2.5">
                    <button
                      onClick={() => setExpanded(isOpen ? null : file.id)}
                      className="rounded p-0.5 text-slate-400 hover:bg-slate-100"
                      aria-label="Toggle details"
                    >
                      {isOpen ? <ChevronDown className="h-4 w-4" /> : <ChevronRight className="h-4 w-4" />}
                    </button>
                  </td>
                  <td className="max-w-xs px-3 py-2.5">
                    <div className="truncate font-medium text-slate-800" title={file.original_filename}>
                      {file.original_filename}
                    </div>
                    {file.error && <div className="truncate text-xs text-red-600" title={file.error}>{file.error}</div>}
                    {!file.error && warnings.length > 0 && (
                      <div className="flex items-center gap-1 text-xs text-amber-600">
                        <TriangleAlert className="h-3 w-3" /> {warnings.length} warning{warnings.length > 1 ? 's' : ''}
                      </div>
                    )}
                  </td>
                  <td className="px-3 py-2.5">
                    <span className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-xs uppercase text-slate-600">
                      {file.format}
                    </span>
                  </td>
                  <td className="px-3 py-2.5 text-right tabular-nums text-slate-600">{formatBytes(file.size_bytes)}</td>
                  <td className="px-3 py-2.5">
                    <StatusBadge status={file.status} />
                  </td>
                  <td className="px-3 py-2.5 text-right tabular-nums">
                    {file.document_count > 0 && onSelectFile ? (
                      <button className="text-indigo-600 hover:underline" onClick={() => onSelectFile(file.id)}>
                        {formatNumber(file.document_count)}
                      </button>
                    ) : (
                      <span className="text-slate-400">{file.document_count || '—'}</span>
                    )}
                  </td>
                  <td className="whitespace-nowrap px-3 py-2.5 text-slate-500">{formatDate(file.uploaded_at)}</td>
                </tr>
                {isOpen && (
                  <tr className="bg-slate-50/70">
                    <td />
                    <td colSpan={6} className="px-3 py-3">
                      <dl className="grid gap-x-6 gap-y-1.5 text-xs sm:grid-cols-2 lg:grid-cols-3">
                        <Detail label="SHA-256" value={<span className="font-mono">{file.sha256.slice(0, 16)}…</span>} />
                        <Detail label="Detected MIME" value={file.mime_type} />
                        <Detail label="Declared MIME" value={file.declared_mime_type || '—'} />
                        <Detail label="Encoding" value={file.encoding || '—'} />
                        <Detail
                          label="Extractor"
                          value={
                            file.extraction_info.extractor
                              ? `${file.extraction_info.extractor} ${file.extraction_info.extractor_version ?? ''}`
                              : '—'
                          }
                        />
                        <Detail
                          label="Characters"
                          value={file.extraction_info.total_chars ? formatNumber(file.extraction_info.total_chars) : '—'}
                        />
                        <Detail
                          label="Languages"
                          value={
                            Object.entries(file.extraction_info.languages ?? {})
                              .map(([lang, n]) => `${lang} (${n})`)
                              .join(', ') || '—'
                          }
                        />
                        <Detail label="Processed" value={formatDate(file.processed_at)} />
                      </dl>
                      {file.error && <p className="mt-2 text-xs text-red-600">{file.error}</p>}
                      {warnings.length > 0 && (
                        <ul className="mt-2 list-disc space-y-0.5 pl-5 text-xs text-amber-700">
                          {warnings.map((w) => (
                            <li key={w}>{w}</li>
                          ))}
                        </ul>
                      )}
                    </td>
                  </tr>
                )}
              </Fragment>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}

function Detail({ label, value }: { label: string; value: ReactNode }) {
  return (
    <div className="flex gap-2">
      <dt className="text-slate-500">{label}:</dt>
      <dd className="truncate text-slate-700">{value}</dd>
    </div>
  )
}
