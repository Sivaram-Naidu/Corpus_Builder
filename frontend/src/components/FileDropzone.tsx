import { useRef, useState, type DragEvent } from 'react'
import { FileText, Upload, X } from 'lucide-react'
import { cx } from './ui'
import { formatBytes } from '../utils/format'

export const ACCEPTED_EXTENSIONS = ['.txt', '.pdf', '.docx', '.csv', '.xlsx', '.json', '.jsonl', '.html', '.htm', '.md', '.markdown']

function extensionOf(name: string): string {
  const dot = name.lastIndexOf('.')
  return dot >= 0 ? name.slice(dot).toLowerCase() : ''
}

interface Props {
  files: File[]
  onChange: (files: File[]) => void
  disabled?: boolean
}

/** Multi-file picker with drag & drop. Unsupported extensions are flagged client-side;
 *  the server performs the authoritative validation (MIME + content sniffing). */
export function FileDropzone({ files, onChange, disabled }: Props) {
  const inputRef = useRef<HTMLInputElement>(null)
  const [dragging, setDragging] = useState(false)

  const addFiles = (incoming: FileList | null) => {
    if (!incoming) return
    const known = new Set(files.map((f) => `${f.name}:${f.size}:${f.lastModified}`))
    const next = [...files]
    for (const file of Array.from(incoming)) {
      const key = `${file.name}:${file.size}:${file.lastModified}`
      if (!known.has(key)) {
        next.push(file)
        known.add(key)
      }
    }
    onChange(next)
  }

  const onDrop = (event: DragEvent) => {
    event.preventDefault()
    setDragging(false)
    if (!disabled) addFiles(event.dataTransfer.files)
  }

  return (
    <div>
      <div
        role="button"
        tabIndex={0}
        onClick={() => !disabled && inputRef.current?.click()}
        onKeyDown={(e) => (e.key === 'Enter' || e.key === ' ') && !disabled && inputRef.current?.click()}
        onDragOver={(e) => {
          e.preventDefault()
          if (!disabled) setDragging(true)
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
        className={cx(
          'flex flex-col items-center justify-center rounded-xl border-2 border-dashed px-6 py-8 text-center transition-colors',
          disabled ? 'cursor-not-allowed border-slate-200 bg-slate-50' : 'cursor-pointer',
          dragging ? 'border-indigo-400 bg-indigo-50' : 'border-slate-300 hover:border-indigo-300 hover:bg-slate-50',
        )}
      >
        <Upload className="mb-2 h-6 w-6 text-slate-400" />
        <p className="text-sm font-medium text-slate-700">Drop files here or click to browse</p>
        <p className="mt-1 text-xs text-slate-500">
          TXT, PDF, DOCX, CSV, XLSX, JSON, JSONL, HTML, Markdown. Multiple files allowed.
        </p>
        <input
          ref={inputRef}
          type="file"
          multiple
          accept={ACCEPTED_EXTENSIONS.join(',')}
          className="hidden"
          onChange={(e) => {
            addFiles(e.target.files)
            e.target.value = ''
          }}
        />
      </div>

      {files.length > 0 && (
        <ul className="mt-3 divide-y divide-slate-100 rounded-lg border border-slate-200">
          {files.map((file, index) => {
            const supported = ACCEPTED_EXTENSIONS.includes(extensionOf(file.name))
            return (
              <li key={`${file.name}-${index}`} className="flex items-center gap-3 px-3 py-2 text-sm">
                <FileText className="h-4 w-4 shrink-0 text-slate-400" />
                <span className="min-w-0 flex-1 truncate text-slate-700">{file.name}</span>
                {!supported && <span className="text-xs text-red-600">Unsupported type</span>}
                <span className="text-xs text-slate-400">{formatBytes(file.size)}</span>
                <button
                  type="button"
                  disabled={disabled}
                  onClick={() => onChange(files.filter((_, i) => i !== index))}
                  className="rounded p-1 text-slate-400 hover:bg-slate-100 hover:text-slate-600"
                  aria-label={`Remove ${file.name}`}
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              </li>
            )
          })}
        </ul>
      )}
    </div>
  )
}
