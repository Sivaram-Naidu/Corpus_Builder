import type { ExtractionOptions, SystemInfo } from '../types'
import { NumberField } from './NumberField'
import { Toggle, inputClass } from './ui'

interface Props {
  value: ExtractionOptions
  onChange: (value: ExtractionOptions) => void
  capabilities?: SystemInfo['capabilities']
  disabled?: boolean
}

export function ExtractionOptionsPanel({ value, onChange, capabilities, disabled }: Props) {
  const set = <K extends keyof ExtractionOptions>(key: K, v: ExtractionOptions[K]) => onChange({ ...value, [key]: v })
  const doclingOk = !!capabilities?.docling
  const resolves = (engine: string) => engine === 'docling' || (engine === 'auto' && doclingOk)
  const usesDocling = resolves(value.pdf_engine) || resolves(value.docx_engine)

  return (
    <div className="grid gap-x-8 gap-y-5 md:grid-cols-2">
      <fieldset className="space-y-4" disabled={disabled}>
        <legend className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500">PDF & DOCX</legend>
        <p className="-mt-2 text-xs text-slate-500">
          {doclingOk
            ? `Docling ${capabilities?.docling_version ?? ''} is installed (isolated environment).`
            : 'Docling is not installed; PDF and DOCX use PyMuPDF / python-docx.'}
        </p>
        <div className="grid grid-cols-2 gap-3">
          <div>
            <label className="mb-1 block text-sm font-medium text-slate-700">PDF engine</label>
            <select
              className={inputClass}
              value={value.pdf_engine}
              onChange={(e) => set('pdf_engine', e.target.value as ExtractionOptions['pdf_engine'])}
            >
              <option value="auto">Auto ({doclingOk ? 'Docling' : 'PyMuPDF'})</option>
              <option value="docling" disabled={!doclingOk}>
                Docling{doclingOk ? '' : ' (not installed)'}
              </option>
              <option value="pymupdf">PyMuPDF (fast)</option>
            </select>
          </div>
          <div>
            <label className="mb-1 block text-sm font-medium text-slate-700">DOCX engine</label>
            <select
              className={inputClass}
              value={value.docx_engine}
              onChange={(e) => set('docx_engine', e.target.value as ExtractionOptions['docx_engine'])}
            >
              <option value="auto">Auto ({doclingOk ? 'Docling' : 'python-docx'})</option>
              <option value="docling" disabled={!doclingOk}>
                Docling{doclingOk ? '' : ' (not installed)'}
              </option>
              <option value="python-docx">python-docx (fast)</option>
            </select>
          </div>
        </div>
        <Toggle
          checked={value.extract_tables}
          onChange={(v) => set('extract_tables', v)}
          label="Table structure"
          description="Recover tables and emit them as markdown."
        />
        {usesDocling && value.extract_tables && (
          <div>
            <label className="mb-1 block text-sm font-medium text-slate-700">Docling table model</label>
            <select
              className={inputClass}
              value={value.docling_table_mode}
              onChange={(e) => set('docling_table_mode', e.target.value as ExtractionOptions['docling_table_mode'])}
            >
              <option value="accurate">Accurate (default)</option>
              <option value="fast">Fast</option>
            </select>
          </div>
        )}
        <Toggle
          checked={value.enable_ocr}
          onChange={(v) => set('enable_ocr', v)}
          label="OCR scanned pages"
          description={
            usesDocling
              ? `Docling OCR engines available: ${capabilities?.docling_ocr_engines.join(', ') || 'none'}.`
              : capabilities && !capabilities.tesseract
                ? 'PyMuPDF OCR needs Tesseract, which was not found on the server PATH.'
                : 'Run Tesseract on image-only pages.'
          }
        />
        {value.enable_ocr && usesDocling && (
          <div>
            <label className="mb-1 block text-sm font-medium text-slate-700">OCR engine</label>
            <select
              className={inputClass}
              value={value.ocr_engine}
              onChange={(e) => set('ocr_engine', e.target.value as ExtractionOptions['ocr_engine'])}
            >
              <option value="auto">Auto</option>
              {(['rapidocr', 'easyocr', 'tesseract'] as const).map((engine) => (
                <option key={engine} value={engine} disabled={!capabilities?.docling_ocr_engines.includes(engine)}>
                  {engine}
                  {capabilities?.docling_ocr_engines.includes(engine) ? '' : ' (not installed)'}
                </option>
              ))}
            </select>
          </div>
        )}
        {value.enable_ocr && (!usesDocling || value.ocr_engine === 'tesseract') && (
          <div>
            <label className="mb-1 block text-sm font-medium text-slate-700">Tesseract language(s)</label>
            <input
              className={inputClass}
              value={value.ocr_language}
              onChange={(e) => set('ocr_language', e.target.value.trim())}
              onBlur={(e) => {
                // The server only accepts codes like "eng" or "eng+deu": fall back rather than send a bad value.
                if (!/^[A-Za-z_]{3,}(\+[A-Za-z_]{3,})*$/.test(e.target.value.trim())) set('ocr_language', 'eng')
              }}
              placeholder="eng or eng+deu"
            />
          </div>
        )}
      </fieldset>

      <fieldset className="space-y-4" disabled={disabled}>
        <legend className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500">
          Structured data & HTML
        </legend>
        <div>
          <label className="mb-1 block text-sm font-medium text-slate-700">CSV / XLSX mode</label>
          <select
            className={inputClass}
            value={value.tabular_mode}
            onChange={(e) => set('tabular_mode', e.target.value as ExtractionOptions['tabular_mode'])}
          >
            <option value="auto">Auto: rows if a text column or question/answer columns exist, else tables</option>
            <option value="rows">One document per row</option>
            <option value="table">Markdown tables</option>
          </select>
        </div>
        <div className="grid grid-cols-2 gap-3">
          <div>
            <label className="mb-1 block text-sm font-medium text-slate-700">Text column</label>
            <input
              className={inputClass}
              value={value.text_column ?? ''}
              onChange={(e) => set('text_column', e.target.value.trim() || null)}
              placeholder="auto-detect"
            />
          </div>
          <div>
            <label className="mb-1 block text-sm font-medium text-slate-700">JSON text field</label>
            <input
              className={inputClass}
              value={value.json_text_field ?? ''}
              onChange={(e) => set('json_text_field', e.target.value.trim() || null)}
              placeholder="auto-detect"
            />
          </div>
        </div>
        <Toggle
          checked={value.html_remove_boilerplate}
          onChange={(v) => set('html_remove_boilerplate', v)}
          label="Strip HTML navigation & site chrome"
          description="Removes <nav>, <aside>, page headers/footers."
        />
        <Toggle
          checked={value.detect_language}
          onChange={(v) => set('detect_language', v)}
          label="Detect language"
        />
        <div>
          <label className="mb-1 block text-sm font-medium text-slate-700">Max characters per document</label>
          <NumberField
            min={10_000}
            max={50_000_000}
            step={10_000}
            integer
            value={value.max_document_chars}
            onChange={(v) => set('max_document_chars', v)}
            aria-label="Max characters per document"
          />
          <p className="mt-1 text-xs text-slate-500">
            Longer documents are split at page/paragraph boundaries. Nothing is truncated.
          </p>
        </div>
      </fieldset>
    </div>
  )
}
