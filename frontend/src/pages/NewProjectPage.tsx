import { useState, type FormEvent } from 'react'
import { useNavigate } from 'react-router-dom'
import { api, errorMessage } from '../services/api'
import type { TrainingObjective, UploadRejection } from '../types'
import { FileDropzone } from '../components/FileDropzone'
import { Button, Card, CardHeader, ErrorBanner, PageHeader, ProgressBar, cx, inputClass } from '../components/ui'
import { MODEL_PRESETS, OBJECTIVES } from '../utils/format'

export function NewProjectPage() {
  const navigate = useNavigate()
  const [name, setName] = useState('')
  const [description, setDescription] = useState('')
  const [targetModel, setTargetModel] = useState(MODEL_PRESETS[0])
  const [objective, setObjective] = useState<TrainingObjective>('cpt')
  const [files, setFiles] = useState<File[]>([])
  const [submitting, setSubmitting] = useState(false)
  const [uploadProgress, setUploadProgress] = useState<number | null>(null)
  const [error, setError] = useState<string>()
  const [rejections, setRejections] = useState<UploadRejection[]>([])
  const [createdId, setCreatedId] = useState<string>()

  const onSubmit = async (event: FormEvent) => {
    event.preventDefault()
    setSubmitting(true)
    setError(undefined)
    try {
      const project =
        createdId !== undefined
          ? { id: createdId }
          : await api.createProject({ name, description, target_model: targetModel, training_objective: objective })
      setCreatedId(project.id)
      if (files.length > 0) {
        setUploadProgress(0)
        const result = await api.uploadFiles(project.id, files, setUploadProgress)
        if (result.rejected.length > 0) {
          // Show what was rejected before moving on, so nothing is silently dropped.
          setRejections(result.rejected)
          setFiles([])
          setSubmitting(false)
          return
        }
      }
      navigate(`/projects/${project.id}`)
    } catch (err) {
      setError(errorMessage(err))
      setSubmitting(false)
    } finally {
      setUploadProgress(null)
    }
  }

  return (
    <>
      <PageHeader title="New project" description="Define the corpus, its training objective and upload source documents." />
      <form onSubmit={onSubmit} className="grid gap-6 lg:grid-cols-5">
        <Card className="lg:col-span-3">
          <CardHeader title="Project details" />
          <div className="space-y-5 p-5">
            <div>
              <label className="mb-1 block text-sm font-medium text-slate-700" htmlFor="name">
                Project name
              </label>
              <input
                id="name"
                required
                maxLength={200}
                className={inputClass}
                value={name}
                onChange={(e) => setName(e.target.value)}
                placeholder="e.g. AWS documentation corpus"
                disabled={createdId !== undefined}
              />
            </div>
            <div>
              <label className="mb-1 block text-sm font-medium text-slate-700" htmlFor="description">
                Description
              </label>
              <textarea
                id="description"
                rows={3}
                maxLength={5000}
                className={inputClass}
                value={description}
                onChange={(e) => setDescription(e.target.value)}
                placeholder="What is this corpus for?"
                disabled={createdId !== undefined}
              />
            </div>
            <div>
              <label className="mb-1 block text-sm font-medium text-slate-700" htmlFor="model">
                Target model
              </label>
              <input
                id="model"
                list="model-presets"
                className={`${inputClass} font-mono`}
                value={targetModel}
                onChange={(e) => setTargetModel(e.target.value)}
                placeholder="Hugging Face model id"
                disabled={createdId !== undefined}
              />
              <datalist id="model-presets">
                {MODEL_PRESETS.map((m) => (
                  <option key={m} value={m} />
                ))}
              </datalist>
              <p className="mt-1 text-xs text-slate-500">Used later to pick the tokenizer for token statistics (Qwen and Llama families).</p>
            </div>
            <div>
              <span className="mb-2 block text-sm font-medium text-slate-700">Training objective</span>
              <div className="grid gap-2 sm:grid-cols-2">
                {(Object.keys(OBJECTIVES) as TrainingObjective[]).map((key) => (
                  <button
                    type="button"
                    key={key}
                    disabled={createdId !== undefined}
                    onClick={() => setObjective(key)}
                    className={cx(
                      'rounded-lg border p-3 text-left transition-colors',
                      objective === key
                        ? 'border-indigo-500 bg-indigo-50 ring-1 ring-indigo-500'
                        : 'border-slate-200 hover:border-slate-300',
                    )}
                  >
                    <div className="text-sm font-medium text-slate-800">
                      {OBJECTIVES[key].label} <span className="text-slate-400">({OBJECTIVES[key].short})</span>
                    </div>
                    <div className="mt-0.5 text-xs text-slate-500">{OBJECTIVES[key].description}</div>
                  </button>
                ))}
              </div>
            </div>
          </div>
        </Card>

        <div className="space-y-6 lg:col-span-2">
          <Card>
            <CardHeader title="Source documents" description="Optional now; you can add more later." />
            <div className="p-5">
              <FileDropzone files={files} onChange={setFiles} disabled={submitting} />
              {uploadProgress !== null && (
                <div className="mt-3">
                  <ProgressBar value={uploadProgress} />
                  <p className="mt-1 text-xs text-slate-500">Uploading… {Math.round(uploadProgress * 100)}%</p>
                </div>
              )}
            </div>
          </Card>

          {rejections.length > 0 && createdId && (
            <Card className="border-amber-200">
              <div className="p-5 text-sm">
                <p className="font-medium text-amber-800">The project was created, but some files were rejected:</p>
                <ul className="mt-2 space-y-1 text-amber-700">
                  {rejections.map((r, idx) => (
                    <li key={`${idx}-${r.filename}`}>
                      <span className="font-medium">{r.filename}</span>: {r.error}
                    </li>
                  ))}
                </ul>
                <Button type="button" className="mt-4" onClick={() => navigate(`/projects/${createdId}`)}>
                  Continue to project
                </Button>
              </div>
            </Card>
          )}

          {error && <ErrorBanner message={error} />}
          <Button type="submit" loading={submitting} disabled={!name.trim()} className="w-full">
            {createdId ? 'Upload files' : files.length ? `Create project & upload ${files.length} file(s)` : 'Create project'}
          </Button>
        </div>
      </form>
    </>
  )
}
