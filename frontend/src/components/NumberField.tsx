import { useEffect, useState } from 'react'
import { cx, inputClass } from './ui'

interface Props {
  value: number
  onChange: (value: number) => void
  min: number
  max: number
  integer?: boolean
  step?: number
  disabled?: boolean
  className?: string
  'aria-label'?: string
  id?: string
}

function parse(text: string, integer: boolean): number | null {
  if (text.trim() === '') return null
  const n = Number(text)
  if (!Number.isFinite(n)) return null
  return integer ? Math.round(n) : n
}

/** A number input that only ever reports values inside [min, max] (and whole
 *  numbers when `integer`). What the user types is kept as a draft: valid
 *  values are committed as they are typed; on blur an out-of-range value is
 *  clamped and an empty/unparseable one reverts to the last valid value. So a
 *  cleared or half-typed field can never send something the server rejects. */
export function NumberField({ value, onChange, min, max, integer = false, step, disabled, className, ...rest }: Props) {
  const [draft, setDraft] = useState(String(value))

  // Follow outside changes (e.g. options reset) unless the draft already means the same number.
  useEffect(() => {
    setDraft((d) => (parse(d, integer) === value ? d : String(value)))
  }, [value, integer])

  const n = parse(draft, integer)
  const valid = n !== null && n >= min && n <= max && (!integer || Number.isInteger(Number(draft)))

  return (
    <input
      {...rest}
      type="number"
      inputMode={integer ? 'numeric' : 'decimal'}
      className={cx(inputClass, className, !valid && !disabled && 'border-amber-400 focus:border-amber-500 focus:ring-amber-500/20')}
      value={draft}
      min={min}
      max={max}
      step={step ?? (integer ? 1 : 'any')}
      disabled={disabled}
      aria-invalid={!valid}
      title={valid ? undefined : `Enter ${integer ? 'a whole number' : 'a number'} from ${min} to ${max}`}
      onChange={(e) => {
        setDraft(e.target.value)
        const next = parse(e.target.value, integer)
        if (next !== null && next >= min && next <= max && (!integer || Number.isInteger(Number(e.target.value)))) {
          onChange(next)
        }
      }}
      onBlur={() => {
        const parsed = parse(draft, integer)
        const final = parsed === null ? value : Math.min(max, Math.max(min, parsed))
        setDraft(String(final))
        if (final !== value) onChange(final)
      }}
    />
  )
}
