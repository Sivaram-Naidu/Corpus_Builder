import type { TrainingObjective } from '../types'

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`
  const units = ['KB', 'MB', 'GB', 'TB']
  let value = bytes / 1024
  let unit = 0
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024
    unit++
  }
  return `${value.toFixed(value < 10 ? 1 : 0)} ${units[unit]}`
}

export function formatNumber(value: number): string {
  return new Intl.NumberFormat().format(value)
}

export function formatCompact(value: number): string {
  return new Intl.NumberFormat(undefined, { notation: 'compact', maximumFractionDigits: 1 }).format(value)
}

export function formatDate(iso: string | null | undefined): string {
  if (!iso) return '—'
  return new Date(iso).toLocaleString(undefined, {
    dateStyle: 'medium',
    timeStyle: 'short',
  })
}

export function formatDuration(start: string | null, end: string | null): string {
  if (!start) return '—'
  const ms = (end ? new Date(end).getTime() : Date.now()) - new Date(start).getTime()
  if (ms < 1000) return `${ms} ms`
  const s = ms / 1000
  if (s < 60) return `${s.toFixed(1)} s`
  return `${Math.floor(s / 60)}m ${Math.round(s % 60)}s`
}

export const OBJECTIVES: Record<TrainingObjective, { label: string; short: string; description: string }> = {
  cpt: {
    label: 'Continued Pre-training',
    short: 'CPT',
    description: 'Raw cleaned text for domain-adaptive pre-training.',
  },
  sft: {
    label: 'Supervised Fine-Tuning',
    short: 'SFT',
    description: 'Instruction / response pairs (Alpaca or chat messages).',
  },
  dpo: {
    label: 'Preference Alignment',
    short: 'DPO',
    description: 'Prompt with chosen and rejected responses from a real preference source.',
  },
  evaluation: {
    label: 'Evaluation Dataset',
    short: 'Eval',
    description: 'Held-out question / expected answer pairs, kept separate from training data.',
  },
}

export const MODEL_PRESETS = [
  'Qwen/Qwen3-8B',
  'Qwen/Qwen2.5-7B-Instruct',
  'meta-llama/Llama-3.1-8B-Instruct',
  'meta-llama/Llama-3.2-3B-Instruct',
]
