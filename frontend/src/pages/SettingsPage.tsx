import { useEffect, useId, useState } from 'react'
import { CircleCheck, CircleX, Cloud, KeyRound, Laptop, PlugZap, RefreshCw, Save } from 'lucide-react'
import { useApi } from '../hooks/useApi'
import { api, errorMessage } from '../services/api'
import type { ApiProvider, LlmMode, LlmSettings, LlmSettingsUpdate, LlmTestResult, LocalModels } from '../types'
import { Button, Card, CardHeader, ErrorBanner, PageHeader, Spinner, cx, inputClass } from '../components/ui'

interface Draft {
  mode: LlmMode
  api_provider: ApiProvider
  api_base_url: string
  api_model: string
  local_base_url: string
  local_model: string
}

const draftOf = (s: LlmSettings): Draft => ({
  mode: s.mode,
  api_provider: s.api_provider,
  api_base_url: s.api_base_url,
  api_model: s.api_model,
  local_base_url: s.local_base_url,
  local_model: s.local_model,
})

export function SettingsPage() {
  const settings = useApi(() => api.llmSettings(), [])
  const [draft, setDraft] = useState<Draft>()
  const [newKey, setNewKey] = useState('')
  const [saving, setSaving] = useState(false)
  const [testing, setTesting] = useState(false)
  const [error, setError] = useState<string>()
  const [saved, setSaved] = useState(false)
  const [test, setTest] = useState<LlmTestResult>()
  const [local, setLocal] = useState<LocalModels>()
  const [findingModels, setFindingModels] = useState(false)
  const ids = { url: useId(), model: useId(), key: useId(), lurl: useId(), lmodel: useId(), provider: useId(), list: useId() }

  useEffect(() => {
    if (settings.data && !draft) setDraft(draftOf(settings.data))
  }, [settings.data, draft])

  if (settings.error && !settings.data) return <ErrorBanner message={settings.error} />
  if (!settings.data || !draft) return <Spinner />
  const s = settings.data
  const providerChanged = draft.api_provider !== s.api_provider
  const dirty = JSON.stringify(draft) !== JSON.stringify(draftOf(s)) || newKey.trim() !== ''

  const set = <K extends keyof Draft>(key: K, value: Draft[K]) => {
    setDraft({ ...draft, [key]: value })
    setSaved(false)
    setTest(undefined)
  }
  const setProvider = (provider: ApiProvider) => {
    const preset = s.presets[provider]
    setDraft({ ...draft, api_provider: provider, api_base_url: preset.base_url, api_model: preset.model })
    setSaved(false)
    setTest(undefined)
  }

  const save = async (extra: LlmSettingsUpdate = {}): Promise<boolean> => {
    setError(undefined)
    setSaving(true)
    try {
      const body: LlmSettingsUpdate = { ...draft, ...extra }
      if (newKey.trim()) body.api_key = newKey.trim()
      const updated = await api.updateLlmSettings(body)
      await settings.reload()
      setDraft(draftOf(updated))
      setNewKey('')
      setSaved(true)
      return true
    } catch (err) {
      setError(errorMessage(err))
      return false
    } finally {
      setSaving(false)
    }
  }

  const saveAndTest = async () => {
    if (dirty && !(await save())) return
    setTesting(true)
    setTest(undefined)
    try {
      setTest(await api.testLlm(draft.mode))
    } catch (err) {
      setError(errorMessage(err))
    } finally {
      setTesting(false)
    }
  }

  const findModels = async () => {
    setFindingModels(true)
    try {
      if (draft.local_base_url !== s.local_base_url) await save()
      setLocal(await api.localModels())
    } catch (err) {
      setError(errorMessage(err))
    } finally {
      setFindingModels(false)
    }
  }

  const removeKey = async () => {
    if (!window.confirm('Remove the saved API key?')) return
    await save({ api_key: '' })
  }

  const providerLabel = s.presets[draft.api_provider]?.label ?? 'the API'

  return (
    <>
      <PageHeader title="Settings" description="Connections CorpusForge uses on this computer." />
      <Card className="max-w-3xl">
        <CardHeader
          title="Language model"
          description="Used only to generate and rate synthetic Q&A pairs (Meta Synthetic Data Kit). Extraction, curation and dataset building never need it."
        />
        <div className="space-y-6 p-5">
          {error && <ErrorBanner message={error} />}

          <div role="radiogroup" aria-label="Model source" className="grid gap-3 sm:grid-cols-2">
            <ModeOption active={draft.mode === 'api'} onSelect={() => set('mode', 'api')} icon={<Cloud className="h-5 w-5" />}
              title="Cloud API (default)" text="OpenAI, Groq, OpenRouter, Together or any OpenAI-compatible API. Fast, best quality; billed by the provider." />
            <ModeOption active={draft.mode === 'local'} onSelect={() => set('mode', 'local')} icon={<Laptop className="h-5 w-5" />}
              title="Local model" text="Ollama or LM Studio on this computer. Free and private; slower on a CPU, and small models write simpler pairs." />
          </div>

          {draft.mode === 'api' ? (
            <div className="grid gap-4 sm:grid-cols-2">
              <div>
                <label className="mb-1 block text-sm font-medium text-slate-700" htmlFor={ids.provider}>Provider</label>
                <select id={ids.provider} className={inputClass} value={draft.api_provider}
                  onChange={(e) => setProvider(e.target.value as ApiProvider)}>
                  {(Object.keys(s.presets) as ApiProvider[]).map((p) => (
                    <option key={p} value={p}>{s.presets[p].label}</option>
                  ))}
                </select>
              </div>
              <div>
                <label className="mb-1 block text-sm font-medium text-slate-700" htmlFor={ids.model}>Model</label>
                <input id={ids.model} className={inputClass} value={draft.api_model} maxLength={200}
                  placeholder="e.g. gpt-4o-mini" onChange={(e) => set('api_model', e.target.value)} />
              </div>
              <div className="sm:col-span-2">
                <label className="mb-1 block text-sm font-medium text-slate-700" htmlFor={ids.url}>API URL</label>
                <input id={ids.url} className={inputClass} value={draft.api_base_url} maxLength={500}
                  placeholder="https://…/v1" onChange={(e) => set('api_base_url', e.target.value)} />
                <p className="mt-1 text-xs text-slate-500">The OpenAI-compatible base URL, ending in /v1. Must use https.</p>
              </div>
              <div className="sm:col-span-2">
                <label className="mb-1 block text-sm font-medium text-slate-700" htmlFor={ids.key}>API key</label>
                {s.api_key_from_env ? (
                  <p className="text-sm text-slate-600">Using the key from the CORPUSFORGE_LLM_API_KEY environment variable.</p>
                ) : (
                  <>
                    <input id={ids.key} type="password" autoComplete="off" className={inputClass} value={newKey} maxLength={500}
                      placeholder={s.has_api_key && !providerChanged ? 'Paste a new key to replace the saved one' : 'Paste your API key'}
                      onChange={(e) => { setNewKey(e.target.value); setSaved(false); setTest(undefined) }} />
                    <div className="mt-1 flex flex-wrap items-center gap-x-3 text-xs text-slate-500">
                      {s.has_api_key && !providerChanged ? (
                        <>
                          <span className="inline-flex items-center gap-1"><KeyRound className="h-3.5 w-3.5" /> Saved key{s.api_key_hint ? ` ending in ${s.api_key_hint}` : ''}.</span>
                          <button type="button" className="text-red-600 hover:underline" onClick={() => void removeKey()}>Remove key</button>
                        </>
                      ) : providerChanged && s.has_api_key ? (
                        <span className="text-amber-700">Switching provider removes the saved key: paste the {providerLabel} key.</span>
                      ) : (
                        <span>No key saved.</span>
                      )}
                    </div>
                    <p className="mt-1 text-xs text-slate-500">Stored only in this computer's CorpusForge database and never shown again.</p>
                  </>
                )}
              </div>
              <p className="rounded-lg bg-amber-50 px-3 py-2 text-xs text-amber-800 sm:col-span-2">
                When you generate, the text of the selected documents is sent to {providerLabel}. Use the local model for confidential documents.
              </p>
            </div>
          ) : (
            <div className="grid gap-4 sm:grid-cols-2">
              <div className="sm:col-span-2">
                <label className="mb-1 block text-sm font-medium text-slate-700" htmlFor={ids.lurl}>Server URL</label>
                <input id={ids.lurl} className={inputClass} value={draft.local_base_url} maxLength={500}
                  onChange={(e) => set('local_base_url', e.target.value)} />
                <p className="mt-1 text-xs text-slate-500">
                  Ollama: {s.local_defaults.base_url} · LM Studio: http://127.0.0.1:1234/v1
                </p>
              </div>
              <div className="sm:col-span-2">
                <label className="mb-1 block text-sm font-medium text-slate-700" htmlFor={ids.lmodel}>Model</label>
                <div className="flex gap-2">
                  <input id={ids.lmodel} list={ids.list} className={inputClass} value={draft.local_model} maxLength={200}
                    onChange={(e) => set('local_model', e.target.value)} />
                  <datalist id={ids.list}>{local?.models.map((m) => <option key={m} value={m} />)}</datalist>
                  <Button variant="secondary" onClick={() => void findModels()} loading={findingModels} className="shrink-0">
                    <RefreshCw className="h-4 w-4" /> Find models
                  </Button>
                </div>
                {local && (
                  <p className={cx('mt-1 text-xs', local.reachable ? 'text-slate-500' : 'text-red-600')}>
                    {local.reachable
                      ? local.models.length ? `Installed: ${local.models.join(', ')}` : 'The server has no models yet.'
                      : `Can't reach the server (${local.error}). Is Ollama running?`}
                  </p>
                )}
                <p className="mt-1 text-xs text-slate-500">
                  To add a model with Ollama: <code className="rounded bg-slate-100 px-1">ollama pull {s.local_defaults.model}</code>.
                  On a laptop CPU expect about 1–2 minutes per document.
                </p>
              </div>
            </div>
          )}

          <div className="flex flex-wrap items-center gap-3 border-t border-slate-100 pt-4">
            <Button onClick={() => void save()} loading={saving} disabled={!dirty}>
              <Save className="h-4 w-4" /> Save
            </Button>
            <Button variant="secondary" onClick={() => void saveAndTest()} loading={testing} disabled={saving}>
              <PlugZap className="h-4 w-4" /> {dirty ? 'Save & test' : 'Test connection'}
            </Button>
            {saved && !dirty && !test && <span className="text-sm text-emerald-700">Saved.</span>}
            {!dirty && !s.configured && !test && (
              <span className="text-sm text-amber-700">
                {s.mode === 'api' ? 'Add an API key, or switch to the local model.' : 'Set a server URL and model.'}
              </span>
            )}
          </div>
          {test && (
            <div role="status" className={cx('flex items-start gap-2 rounded-lg px-4 py-3 text-sm',
              test.ok ? 'bg-emerald-50 text-emerald-800' : 'bg-red-50 text-red-700')}>
              {test.ok ? <CircleCheck className="mt-0.5 h-4 w-4 shrink-0" /> : <CircleX className="mt-0.5 h-4 w-4 shrink-0" />}
              <span>
                {test.ok
                  ? `${test.model} answered "${test.reply}" in ${test.seconds}s.`
                  : test.error}
              </span>
            </div>
          )}
        </div>
      </Card>
    </>
  )
}

function ModeOption({ active, onSelect, icon, title, text }: {
  active: boolean; onSelect: () => void; icon: React.ReactNode; title: string; text: string
}) {
  return (
    <button type="button" role="radio" aria-checked={active} onClick={onSelect}
      className={cx('flex gap-3 rounded-lg border p-4 text-left transition-colors',
        active ? 'border-indigo-500 bg-indigo-50/50 ring-2 ring-indigo-500/20' : 'border-slate-200 hover:bg-slate-50')}>
      <span className={active ? 'text-indigo-600' : 'text-slate-400'}>{icon}</span>
      <span>
        <span className="block text-sm font-medium text-slate-900">{title}</span>
        <span className="mt-0.5 block text-xs text-slate-500">{text}</span>
      </span>
    </button>
  )
}
