import { useEffect, useMemo, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import { ArrowLeft, Play, RefreshCw, SlidersHorizontal, Upload } from 'lucide-react'
import { api, errorMessage } from '../services/api'
import { useApi, usePolling } from '../hooks/useApi'
import type { CurationRequest, CurationStatus, DatasetRequest, ExtractionOptions, Job, SyntheticRequest, UploadResponse } from '../types'
import { CurationCard } from '../components/CurationCard'
import { DatasetCard } from '../components/DatasetCard'
import { DocumentExplorer } from '../components/DocumentExplorer'
import { ExtractionOptionsPanel } from '../components/ExtractionOptionsPanel'
import { FileDropzone } from '../components/FileDropzone'
import { FilesTable } from '../components/FilesTable'
import { JobsTable } from '../components/JobsTable'
import { PipelineStatus } from '../components/PipelineStatus'
import { QualityCard } from '../components/QualityCard'
import { ScaleNotice } from '../components/ScaleNotice'
import { SyntheticCard } from '../components/SyntheticCard'
import { Button, Card, CardHeader, EmptyState, ErrorBanner, PageHeader, ProgressBar, Spinner, Toggle } from '../components/ui'
import { OBJECTIVES, formatDate, formatNumber } from '../utils/format'

const isActive = (job?: Job) => !!job && (job.status === 'queued' || job.status === 'running')

export function ProjectDetailPage() {
  const { projectId = '' } = useParams()
  const project = useApi(() => api.getProject(projectId), [projectId])
  const files = useApi(() => api.listFiles(projectId), [projectId])
  // Enough history to still find the latest extraction after many curation runs.
  const jobs = useApi(() => api.listProjectJobs(projectId, 100), [projectId])
  const system = useApi(() => api.systemInfo(), [])
  const curation = useApi(() => api.curationSummary(projectId), [projectId])
  const llm = useApi(() => api.llmSettings(), [])

  const [pending, setPending] = useState<File[]>([])
  const [uploadProgress, setUploadProgress] = useState<number | null>(null)
  const [uploadResult, setUploadResult] = useState<UploadResponse>()
  const [actionError, setActionError] = useState<string>()
  const [options, setOptions] = useState<ExtractionOptions>()
  const [showOptions, setShowOptions] = useState(false)
  const [reprocess, setReprocess] = useState(false)
  const [starting, setStarting] = useState(false)
  const [fileFilter, setFileFilter] = useState('')
  const [docsRefreshKey, setDocsRefreshKey] = useState(0)
  const [curationOptions, setCurationOptions] = useState<CurationRequest>()
  const [curationFilter, setCurationFilter] = useState<CurationStatus | 'uncurated' | ''>('')
  const [startingCuration, setStartingCuration] = useState(false)
  const [datasetOptions, setDatasetOptions] = useState<DatasetRequest>()
  const [startingDataset, setStartingDataset] = useState(false)
  const [syntheticOptions, setSyntheticOptions] = useState<SyntheticRequest>()
  const [startingSynthetic, setStartingSynthetic] = useState(false)
  const [syntheticKey, setSyntheticKey] = useState(0)

  useEffect(() => {
    if (system.data && !options) setOptions(system.data.extraction_defaults)
    if (system.data && !curationOptions) setCurationOptions(system.data.curation_defaults)
    if (system.data && !datasetOptions) setDatasetOptions(system.data.dataset_defaults)
    if (system.data && !syntheticOptions) setSyntheticOptions(system.data.synthetic_defaults)
  }, [system.data, options, curationOptions, datasetOptions, syntheticOptions])

  const latestJob = jobs.data?.[0]
  const latestExtraction = jobs.data?.find((j) => j.job_type === 'process')
  const latestCuration = jobs.data?.find((j) => j.job_type === 'curate')
  const latestDataset = jobs.data?.find((j) => j.job_type === 'dataset')
  const running = isActive(latestJob)

  const refreshAll = async () => {
    await Promise.all([project.reload(), files.reload(), jobs.reload(), curation.reload()])
  }

  // Poll while a job runs; when it finishes, refresh everything once more: the
  // poll that saw the job finish may have read the summary before it was committed.
  usePolling(refreshAll, 1500, running)
  const [wasRunning, setWasRunning] = useState(false)
  useEffect(() => {
    if (running) setWasRunning(true)
    else if (wasRunning) {
      setWasRunning(false)
      setDocsRefreshKey((k) => k + 1)
      void Promise.all([project.reload(), files.reload(), curation.reload()])
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [running, wasRunning])

  const pendingCount = useMemo(
    () => (files.data ?? []).filter((f) => f.status === 'uploaded' || f.status === 'failed').length,
    [files.data],
  )

  const upload = async () => {
    setActionError(undefined)
    setUploadResult(undefined)
    setUploadProgress(0)
    try {
      const result = await api.uploadFiles(projectId, pending, setUploadProgress)
      setUploadResult(result)
      setPending([])
      await Promise.all([files.reload(), project.reload()])
    } catch (err) {
      setActionError(errorMessage(err))
    } finally {
      setUploadProgress(null)
    }
  }

  const startProcessing = async () => {
    setActionError(undefined)
    setStarting(true)
    try {
      await api.process(projectId, { reprocess, extraction: options })
      await refreshAll()
    } catch (err) {
      setActionError(errorMessage(err))
    } finally {
      setStarting(false)
    }
  }

  const startCuration = async () => {
    if (!curationOptions) return
    setActionError(undefined)
    setStartingCuration(true)
    try {
      await api.curate(projectId, curationOptions)
      await refreshAll()
    } catch (err) {
      setActionError(errorMessage(err))
    } finally {
      setStartingCuration(false)
    }
  }

  const startDataset = async () => {
    if (!datasetOptions) return
    setActionError(undefined)
    setStartingDataset(true)
    try {
      await api.buildDataset(projectId, datasetOptions)
      await refreshAll()
    } catch (err) {
      setActionError(errorMessage(err))
    } finally {
      setStartingDataset(false)
    }
  }

  const startSynthetic = async () => {
    if (!syntheticOptions) return
    setActionError(undefined)
    setStartingSynthetic(true)
    try {
      await api.generateSynthetic(projectId, syntheticOptions)
      await refreshAll()
    } catch (err) {
      setActionError(errorMessage(err))
    } finally {
      setStartingSynthetic(false)
    }
  }

  const showCurated = (status: CurationStatus | 'uncurated') => {
    setCurationFilter(status)
    document.getElementById('documents')?.scrollIntoView({ behavior: 'smooth', block: 'start' })
  }

  // Only a failed first load replaces the page; a failed background refresh shows a banner.
  if (project.error && !project.data) return <ErrorBanner message={project.error} />
  if (!project.data) return <Spinner />
  const p = project.data
  const canProcess = !running && (reprocess ? (files.data?.length ?? 0) > 0 : pendingCount > 0)

  return (
    <>
      <Link to="/projects" className="mb-3 inline-flex items-center gap-1 text-sm text-slate-500 hover:text-slate-700">
        <ArrowLeft className="h-4 w-4" /> Projects
      </Link>
      <PageHeader
        title={p.name}
        description={
          <span className="flex flex-wrap items-center gap-x-3 gap-y-1">
            <span className="rounded-full bg-indigo-50 px-2 py-0.5 text-xs font-medium text-indigo-700">
              {OBJECTIVES[p.training_objective]?.label ?? p.training_objective}
            </span>
            {p.target_model && <span className="font-mono text-xs">{p.target_model}</span>}
            <span className="text-xs">Created {formatDate(p.created_at)}</span>
          </span>
        }
        action={
          <div className="flex gap-6 text-right">
            <HeaderStat label="Files" value={p.file_count} />
            <HeaderStat label="Processed" value={p.processed_file_count} />
            <HeaderStat label="Documents" value={p.document_count} />
          </div>
        }
      />
      {p.description && <p className="-mt-3 mb-6 max-w-3xl text-sm text-slate-600">{p.description}</p>}

      <div className="space-y-6">
        {actionError && <ErrorBanner message={actionError} />}
        {project.error && <ErrorBanner message={`Could not refresh the project: ${project.error}`} />}
        {system.error && (
          <div className="space-y-2">
            <ErrorBanner message={`Could not load the processing options, so jobs can't be started: ${system.error}`} />
            <Button variant="secondary" onClick={() => void system.reload()}>
              <RefreshCw className="h-4 w-4" /> Retry
            </Button>
          </div>
        )}

        <div className="grid gap-6 lg:grid-cols-5">
          <Card className="lg:col-span-2">
            <CardHeader title="Upload documents" description="Files are validated, hashed and stored read-only." />
            <div className="p-5">
              <FileDropzone files={pending} onChange={setPending} disabled={uploadProgress !== null} />
              {uploadProgress !== null && (
                <div className="mt-3">
                  <ProgressBar value={uploadProgress} />
                  <p className="mt-1 text-xs text-slate-500">Uploading… {Math.round(uploadProgress * 100)}%</p>
                </div>
              )}
              {pending.length > 0 && (
                <Button className="mt-3 w-full" onClick={upload} loading={uploadProgress !== null}>
                  <Upload className="h-4 w-4" /> Upload {pending.length} file(s)
                </Button>
              )}
              {uploadResult && (
                <div className="mt-3 space-y-1 text-sm">
                  {uploadResult.accepted.length > 0 && (
                    <p className="text-emerald-700">{uploadResult.accepted.length} file(s) uploaded.</p>
                  )}
                  {uploadResult.rejected.map((r, i) => (
                    <p key={`${i}-${r.filename}`} className="text-red-600">
                      <span className="font-medium">{r.filename}</span>: {r.error}
                    </p>
                  ))}
                </div>
              )}
            </div>
          </Card>

          <Card className="lg:col-span-3">
            <CardHeader
              title="Processing pipeline"
              description={
                pendingCount > 0 ? `${pendingCount} file(s) waiting for extraction` : 'All files have been processed'
              }
              action={
                <div className="flex items-center gap-2">
                  <Button variant="ghost" onClick={() => setShowOptions((s) => !s)} aria-expanded={showOptions}>
                    <SlidersHorizontal className="h-4 w-4" /> Options
                  </Button>
                  <Button onClick={startProcessing} loading={starting} disabled={!canProcess || !options}>
                    {reprocess ? <RefreshCw className="h-4 w-4" /> : <Play className="h-4 w-4" />}
                    {running ? 'Running…' : reprocess ? 'Re-process all' : 'Run extraction'}
                  </Button>
                </div>
              }
            />
            <div className="space-y-5 p-5">
              {showOptions && options && (
                <div className="rounded-lg border border-slate-200 bg-slate-50/50 p-4">
                  <ExtractionOptionsPanel
                    value={options}
                    onChange={setOptions}
                    capabilities={system.data?.capabilities}
                    disabled={running}
                  />
                  <div className="mt-5 border-t border-slate-200 pt-4">
                    <Toggle
                      checked={reprocess}
                      onChange={setReprocess}
                      label="Re-process already extracted files"
                      description="Re-runs extraction on every file with the options above. Raw files are never modified."
                    />
                  </div>
                </div>
              )}
              <PipelineStatus job={latestJob} extractionJob={latestExtraction} curationJob={latestCuration} datasetJob={latestDataset} />
            </div>
          </Card>
        </div>

        <ScaleNotice projectId={projectId} refreshKey={docsRefreshKey} />

        <CurationCard
          summary={curation.data}
          options={curationOptions}
          onOptionsChange={setCurationOptions}
          capabilities={system.data?.capabilities}
          busy={running}
          starting={startingCuration}
          documentCount={p.document_count}
          onRun={startCuration}
          onShow={showCurated}
        />

        <SyntheticCard
          projectId={projectId}
          value={syntheticOptions}
          onChange={setSyntheticOptions}
          system={system.data}
          llm={llm.data}
          busy={running}
          starting={startingSynthetic}
          canGenerate={p.document_count > 0}
          curated={!!curation.data?.curated}
          refreshKey={docsRefreshKey}
          onGenerate={startSynthetic}
          onReviewed={() => setSyntheticKey((k) => k + 1)}
          onError={setActionError}
        />

        <DatasetCard
          projectId={projectId}
          value={datasetOptions}
          onChange={setDatasetOptions}
          system={system.data}
          busy={running}
          starting={startingDataset}
          canBuild={p.document_count > 0}
          curated={!!curation.data?.curated}
          refreshKey={docsRefreshKey}
          syntheticKey={syntheticKey}
          onBuild={startDataset}
          onError={setActionError}
        />

        <QualityCard projectId={projectId} refreshKey={docsRefreshKey * 1000 + syntheticKey} />

        <Card>
          <CardHeader title="Source files" description="Original uploads with validation and extraction status." />
          {files.loading && !files.data && <Spinner />}
          {files.data && files.data.length === 0 && (
            <EmptyState title="No files uploaded" description="Drop documents into the upload panel to get started." />
          )}
          {files.data && files.data.length > 0 && <FilesTable files={files.data} onSelectFile={setFileFilter} />}
        </Card>

        <div id="documents" className="scroll-mt-4">
          <Card>
            <CardHeader
              title="Documents"
              description="Extracted records in the common schema with their curation verdict. Open one to compare the extracted and cleaned text."
            />
            <DocumentExplorer
              projectId={projectId}
              files={files.data ?? []}
              fileFilter={fileFilter}
              onFileFilterChange={setFileFilter}
              curationFilter={curationFilter}
              onCurationFilterChange={setCurationFilter}
              refreshKey={docsRefreshKey}
            />
          </Card>
        </div>

        {jobs.data && jobs.data.length > 0 && (
          <Card>
            <CardHeader title="Job history" description="Each job stores its full configuration and a config hash for reproducibility." />
            <JobsTable jobs={jobs.data.slice(0, 10)} showProject={false} />
          </Card>
        )}
      </div>
    </>
  )
}

function HeaderStat({ label, value }: { label: string; value: number }) {
  return (
    <div>
      <div className="text-xl font-semibold tabular-nums text-slate-900">{formatNumber(value)}</div>
      <div className="text-xs text-slate-500">{label}</div>
    </div>
  )
}
