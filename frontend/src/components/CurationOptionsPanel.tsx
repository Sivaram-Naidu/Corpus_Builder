import { useRef, useState } from 'react'
import type { CleaningOptions, CurationRequest, DedupOptions, FilterOptions, SystemInfo } from '../types'
import { NumberField } from './NumberField'
import { Toggle, cx, inputClass } from './ui'

interface Props {
  value: CurationRequest
  onChange: (value: CurationRequest) => void
  capabilities?: SystemInfo['capabilities']
  disabled?: boolean
}

/** A threshold rule that can be switched off (null = off). */
function RuleInput({
  label,
  description,
  value,
  onChange,
  fallback,
  step = 0.01,
  min = 0,
  max = 1,
  integer = false,
  needsDpk,
  dpkMissing,
}: {
  label: string
  description?: string
  value: number | null
  onChange: (v: number | null) => void
  fallback: number
  step?: number
  min?: number
  max?: number
  integer?: boolean
  needsDpk?: boolean
  dpkMissing?: boolean
}) {
  const on = value !== null
  // Remember the last number so switching the rule off and on again restores it.
  const last = useRef(value ?? fallback)
  if (value !== null) last.current = value
  return (
    <div className={cx('flex items-start gap-3', needsDpk && dpkMissing && 'opacity-60')}>
      <input
        type="checkbox"
        className="mt-1 h-4 w-4 rounded border-slate-300 text-indigo-600"
        checked={on}
        onChange={(e) => onChange(e.target.checked ? last.current : null)}
        aria-label={`Enable: ${label}`}
      />
      <div className="min-w-0 flex-1">
        <div className="flex items-center justify-between gap-2">
          <span className="text-sm font-medium text-slate-700">
            {label}
            {needsDpk && (
              <span className="ml-1.5 rounded bg-indigo-50 px-1 py-0.5 text-[10px] font-semibold text-indigo-600">
                DPK
              </span>
            )}
          </span>
          {on ? (
            <NumberField
              className="w-28 py-1 text-right"
              value={value}
              onChange={onChange}
              min={min}
              max={max}
              integer={integer}
              step={step}
              aria-label={label}
            />
          ) : (
            <input className={cx(inputClass, 'w-28 py-1 text-right')} value="" placeholder="off" disabled aria-label={`${label} (off)`} />
          )}
        </div>
        {description && <p className="mt-0.5 text-xs text-slate-500">{description}</p>}
      </div>
    </div>
  )
}

/** "EN, pt-br" → ["en", "pt-BR"]: the server accepts lower-case ISO 639 codes with an optional region. */
function parseLanguages(text: string): string[] {
  return text
    .split(/[\s,]+/)
    .filter(Boolean)
    .map((code) => {
      const [lang, region] = code.split('-', 2)
      return region ? `${lang.toLowerCase()}-${region.length === 2 ? region.toUpperCase() : region}` : lang.toLowerCase()
    })
}

export function CurationOptionsPanel({ value, onChange, capabilities, disabled }: Props) {
  const dpkOk = !!capabilities?.dpk
  const usesDpk = value.engine === 'dpk' || (value.engine === 'auto' && dpkOk)
  const dpkMissing = !usesDpk
  const [patterns, setPatterns] = useState(value.cleaning.custom_patterns.join('\n'))

  const setCleaning = <K extends keyof CleaningOptions>(k: K, v: CleaningOptions[K]) =>
    onChange({ ...value, cleaning: { ...value.cleaning, [k]: v } })
  const setDedup = <K extends keyof DedupOptions>(k: K, v: DedupOptions[K]) =>
    onChange({ ...value, dedup: { ...value.dedup, [k]: v } })
  const setFilter = <K extends keyof FilterOptions>(k: K, v: FilterOptions[K]) =>
    onChange({ ...value, filtering: { ...value.filtering, [k]: v } })
  const f = value.filtering

  return (
    <div className="space-y-5">
      <fieldset disabled={disabled}>
        <label className="mb-1 block text-sm font-medium text-slate-700">Engine</label>
        <select
          className={cx(inputClass, 'max-w-md')}
          value={value.engine}
          onChange={(e) => onChange({ ...value, engine: e.target.value as CurationRequest['engine'] })}
        >
          <option value="auto">Auto ({dpkOk ? 'IBM Data Prep Kit' : 'native'})</option>
          <option value="dpk" disabled={!dpkOk}>
            IBM Data Prep Kit{dpkOk ? ` ${capabilities?.dpk_version ?? ''}` : ' (not installed)'}
          </option>
          <option value="native">Native (exact dedup + word/language rules only)</option>
        </select>
        {dpkMissing && (
          <p className="mt-1 text-xs text-amber-700">
            Without IBM Data Prep Kit, near-duplicate detection and the rules marked DPK are skipped (and
            recorded as skipped on the job).
          </p>
        )}
      </fieldset>

      <div className="grid gap-x-8 gap-y-5 md:grid-cols-2">
        <fieldset className="space-y-4" disabled={disabled}>
          <legend className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500">Cleaning</legend>
          <Toggle
            checked={value.cleaning.fix_unicode}
            onChange={(v) => setCleaning('fix_unicode', v)}
            label="Fix broken Unicode"
            description="Repairs mojibake (e.g. Ã© → é) with ftfy and NFC-normalises."
          />
          <Toggle
            checked={value.cleaning.normalize_whitespace}
            onChange={(v) => setCleaning('normalize_whitespace', v)}
            label="Normalise whitespace"
            description="Trailing spaces, repeated spaces and blank lines. Code blocks are left untouched."
          />
          <Toggle
            checked={value.cleaning.remove_control_chars}
            onChange={(v) => setCleaning('remove_control_chars', v)}
            label="Remove control characters"
          />
          <Toggle
            checked={value.cleaning.remove_boilerplate}
            onChange={(v) => setCleaning('remove_boilerplate', v)}
            label="Remove navigation & footer lines"
            description='Whole lines only, e.g. "Home | AWS | Products", "Cookie Policy", "Page 3 of 10". Code, tables and headings are kept.'
          />
          <div>
            <label className="mb-1 block text-sm font-medium text-slate-700">Custom line patterns</label>
            <textarea
              className={cx(inputClass, 'h-20 font-mono text-xs')}
              value={patterns}
              placeholder={'One regular expression per line, e.g.\nSubscribe to .*'}
              onChange={(e) => {
                setPatterns(e.target.value)
                setCleaning(
                  'custom_patterns',
                  e.target.value.split('\n').map((p) => p.trim()).filter(Boolean),
                )
              }}
            />
            <p className="mt-1 text-xs text-slate-500">A line that fully matches a pattern is removed (case-insensitive).</p>
          </div>
        </fieldset>

        <fieldset className="space-y-4" disabled={disabled}>
          <legend className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500">Deduplication</legend>
          <Toggle
            checked={value.dedup.exact}
            onChange={(v) => setDedup('exact', v)}
            label="Exact duplicates"
            description="Same text ignoring case, spacing and punctuation (SHA-256)."
          />
          <Toggle
            checked={value.dedup.fuzzy}
            onChange={(v) => setDedup('fuzzy', v)}
            label="Near-duplicates (MinHash/LSH)"
            description={dpkMissing ? 'Needs IBM Data Prep Kit: will be skipped.' : 'IBM Data Prep Kit fuzzy dedup.'}
          />
          {value.dedup.fuzzy && (
            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="mb-1 block text-sm font-medium text-slate-700">Similarity threshold</label>
                <NumberField
                  min={0.5}
                  max={0.99}
                  step={0.05}
                  value={value.dedup.fuzzy_threshold}
                  onChange={(v) => setDedup('fuzzy_threshold', v)}
                  aria-label="Similarity threshold"
                />
              </div>
              <div>
                <label className="mb-1 block text-sm font-medium text-slate-700">Shingle size (words)</label>
                <NumberField
                  min={1}
                  max={20}
                  integer
                  value={value.dedup.word_shingle_size}
                  onChange={(v) => setDedup('word_shingle_size', v)}
                  aria-label="Shingle size (words)"
                />
              </div>
            </div>
          )}
          <p className="text-xs text-slate-500">
            Duplicates are not deleted: each one is linked to the document it duplicates.
          </p>
        </fieldset>
      </div>

      <fieldset className="space-y-3" disabled={disabled}>
        <legend className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500">Quality filter</legend>
        <div className="grid gap-x-8 gap-y-3 md:grid-cols-2">
          <RuleInput label="Minimum words" value={f.min_words} fallback={5} step={1} min={1} max={1_000_000} integer
            onChange={(v) => setFilter('min_words', v)} />
          <RuleInput label="Maximum words" value={f.max_words} fallback={100000} step={1} min={1} max={100_000_000} integer
            onChange={(v) => setFilter('max_words', v)} />
          <RuleInput label="Max replacement characters (share)" value={f.max_replacement_char_ratio} fallback={0.01}
            description="U+FFFD left after cleaning signals extraction damage."
            onChange={(v) => setFilter('max_replacement_char_ratio', v)} />
          <RuleInput label="Max symbol-to-word ratio" value={f.max_symbol_to_word_ratio} fallback={0.1}
            description="# and … per word (Gopher: 0.1)." needsDpk dpkMissing={dpkMissing} max={10}
            onChange={(v) => setFilter('max_symbol_to_word_ratio', v)} />
          <RuleInput label="Max ellipsis lines (share)" value={f.max_ellipsis_line_ratio} fallback={0.3}
            needsDpk dpkMissing={dpkMissing} max={1}
            onChange={(v) => setFilter('max_ellipsis_line_ratio', v)} />
          <RuleInput label="Max repeated lines (share)" value={f.max_duplicate_line_fraction} fallback={0.3}
            description="Unusually repetitive content (Gopher: 0.3)." needsDpk dpkMissing={dpkMissing} max={1}
            onChange={(v) => setFilter('max_duplicate_line_fraction', v)} />
          <RuleInput label="Max text in repeated 5-grams" value={f.max_duplicate_ngram_fraction} fallback={0.15}
            needsDpk dpkMissing={dpkMissing} max={1}
            onChange={(v) => setFilter('max_duplicate_ngram_fraction', v)} />
          <RuleInput label="Max bullet-point lines (share)" value={f.max_bullet_point_ratio} fallback={0.9}
            needsDpk dpkMissing={dpkMissing} max={1}
            onChange={(v) => setFilter('max_bullet_point_ratio', v)} />
          <RuleInput label="Min words with letters (share)" value={f.min_alphabet_word_ratio} fallback={0.8}
            description="Off by default: tables and numeric data fail it." needsDpk dpkMissing={dpkMissing} max={1}
            onChange={(v) => setFilter('min_alphabet_word_ratio', v)} />
          <RuleInput label="Min language confidence" value={f.min_language_score} fallback={0.5}
            onChange={(v) => setFilter('min_language_score', v)} />
        </div>
        <div className="grid gap-x-8 gap-y-3 pt-1 md:grid-cols-2">
          <div>
            <label className="mb-1 block text-sm font-medium text-slate-700">Keep languages</label>
            <input
              className={inputClass}
              placeholder="any (e.g. en, de)"
              defaultValue={f.languages.join(', ')}
              onChange={(e) =>
                setFilter('languages', parseLanguages(e.target.value))
              }
            />
            <p className="mt-1 text-xs text-slate-500">ISO 639 codes. Empty keeps every language.</p>
          </div>
          <div className="space-y-3">
            <Toggle checked={f.reject_lorem_ipsum} onChange={(v) => setFilter('reject_lorem_ipsum', v)}
              label="Reject placeholder text (lorem ipsum)" description={dpkMissing ? 'Needs IBM Data Prep Kit.' : undefined} />
            <Toggle checked={f.reject_bad_words} onChange={(v) => setFilter('reject_bad_words', v)}
              label="Reject documents with listed bad words"
              description="Off by default: the list also matches legitimate technical text." />
          </div>
        </div>
      </fieldset>
    </div>
  )
}
