import type {
  ProjectQuality,
  ScaleAdvice,
  TrainingKitRequest,
  TrainingPlan,
  TrainingPresets,
  BulkReview,
  CurationRequest,
  CurationStatus,
  CurationSummary,
  DashboardStats,
  DatasetDetail,
  DatasetRequest,
  DatasetSummary,
  DocumentDetail,
  DocumentSummary,
  FrameworkStatus,
  Job,
  LlmSettings,
  LlmSettingsUpdate,
  LlmTestResult,
  LocalModels,
  PairStatus,
  PairUpdate,
  Paginated,
  ProcessRequest,
  Project,
  ProjectCreate,
  SourceFile,
  SyntheticKind,
  SyntheticPair,
  SyntheticRequest,
  SyntheticSummary,
  SystemInfo,
  UploadResponse,
} from '../types'

const BASE = '/api'

export class ApiError extends Error {
  readonly status: number

  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

function formatDetail(detail: unknown): string {
  if (typeof detail === 'string') return detail
  if (Array.isArray(detail)) {
    return detail
      .map((err: { loc?: unknown[]; msg?: string }) => {
        const loc = (err.loc ?? []).filter((p) => p !== 'body').join('.')
        const msg = (err.msg ?? 'Invalid request').replace(/^Value error, /, '')
        return loc ? `${loc}: ${msg}` : msg
      })
      .join('; ')
  }
  return 'Request failed'
}

async function parseError(res: Response): Promise<ApiError> {
  let message = `${res.status} ${res.statusText}`
  try {
    const body = await res.json()
    if (body?.detail) message = formatDetail(body.detail)
  } catch {
    /* non-JSON error body */
  }
  return new ApiError(res.status, message)
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    ...init,
    headers: { 'Content-Type': 'application/json', ...(init?.headers ?? {}) },
  })
  if (!res.ok) throw await parseError(res)
  if (res.status === 204) return undefined as T
  return (await res.json()) as T
}

function query(params: Record<string, string | number | undefined | null>): string {
  const search = new URLSearchParams()
  for (const [key, value] of Object.entries(params)) {
    if (value !== undefined && value !== null && value !== '') search.set(key, String(value))
  }
  const qs = search.toString()
  return qs ? `?${qs}` : ''
}

/** Multipart upload via XHR so we can report upload progress. */
function uploadFiles(
  projectId: string,
  files: File[],
  onProgress?: (fraction: number) => void,
): Promise<UploadResponse> {
  return new Promise((resolve, reject) => {
    const form = new FormData()
    files.forEach((file) => form.append('files', file, file.name))
    const xhr = new XMLHttpRequest()
    xhr.open('POST', `${BASE}/projects/${projectId}/upload`)
    xhr.responseType = 'json'
    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable && onProgress) onProgress(event.loaded / event.total)
    }
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) resolve(xhr.response as UploadResponse)
      else reject(new ApiError(xhr.status, formatDetail(xhr.response?.detail) || 'Upload failed'))
    }
    xhr.onerror = () => reject(new ApiError(0, 'Network error during upload'))
    xhr.send(form)
  })
}

export const api = {
  stats: () => request<DashboardStats>('/stats'),
  systemInfo: () => request<SystemInfo>('/system/info'),
  integrations: (refresh = false) => request<FrameworkStatus[]>(`/integrations${query({ refresh: refresh ? 'true' : undefined })}`),

  listProjects: () => request<Project[]>('/projects'),
  getProject: (id: string) => request<Project>(`/projects/${id}`),
  createProject: (body: ProjectCreate) =>
    request<Project>('/projects', { method: 'POST', body: JSON.stringify(body) }),

  listFiles: (projectId: string) => request<SourceFile[]>(`/projects/${projectId}/files`),
  uploadFiles,

  process: (projectId: string, body: ProcessRequest) =>
    request<Job>(`/projects/${projectId}/process`, { method: 'POST', body: JSON.stringify(body) }),
  listProjectJobs: (projectId: string, limit = 10) =>
    request<Job[]>(`/projects/${projectId}/jobs${query({ limit })}`),
  listJobs: (limit = 20) => request<Job[]>(`/jobs${query({ limit })}`),
  getJob: (id: string) => request<Job>(`/jobs/${id}`),

  curate: (projectId: string, body: CurationRequest) =>
    request<Job>(`/projects/${projectId}/curate`, { method: 'POST', body: JSON.stringify(body) }),
  curationSummary: (projectId: string) => request<CurationSummary>(`/projects/${projectId}/curation`),

  listDocuments: (
    projectId: string,
    params: {
      offset?: number
      limit?: number
      source_file_id?: string
      language?: string
      q?: string
      curation?: CurationStatus | 'uncurated'
    },
  ) => request<Paginated<DocumentSummary>>(`/projects/${projectId}/documents${query(params)}`),
  getDocument: (id: string) => request<DocumentDetail>(`/documents/${id}`),

  buildDataset: (projectId: string, body: DatasetRequest) =>
    request<Job>(`/projects/${projectId}/datasets`, { method: 'POST', body: JSON.stringify(body) }),
  listDatasets: (projectId: string) => request<DatasetSummary[]>(`/projects/${projectId}/datasets`),
  getDataset: (id: string) => request<DatasetDetail>(`/datasets/${id}`),
  deleteDataset: (id: string) => request<void>(`/datasets/${id}`, { method: 'DELETE' }),
  datasetDownloadUrl: (id: string) => `${BASE}/datasets/${id}/download`,
  cancelJob: (jobId: string) => request<Job>(`/jobs/${jobId}/cancel`, { method: 'POST' }),
  projectScale: (projectId: string) => request<ScaleAdvice>(`/projects/${projectId}/scale`),
  projectQuality: (projectId: string) => request<ProjectQuality>(`/projects/${projectId}/quality`),
  reportUrl: (projectId: string, format: 'md' | 'json') => `${BASE}/projects/${projectId}/report?format=${format}`,
  trainingPresets: () => request<TrainingPresets>('/training/presets'),
  trainingPlan: (datasetId: string, body: TrainingKitRequest) =>
    request<TrainingPlan>(`/datasets/${datasetId}/training-plan`, { method: 'POST', body: JSON.stringify(body) }),
  /** POST, so the kit zip is fetched as a blob and saved through a temporary link. */
  downloadTrainingKit: async (datasetId: string, body: TrainingKitRequest): Promise<string> => {
    const res = await fetch(`${BASE}/datasets/${datasetId}/training-kit`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
    })
    if (!res.ok) throw await parseError(res)
    const name = /filename="?([^";]+)"?/.exec(res.headers.get('Content-Disposition') ?? '')?.[1] ?? 'training-kit.zip'
    const url = URL.createObjectURL(await res.blob())
    const link = Object.assign(document.createElement('a'), { href: url, download: name })
    document.body.appendChild(link)
    link.click()
    link.remove()
    setTimeout(() => URL.revokeObjectURL(url), 10_000)
    return name
  },

  llmSettings: () => request<LlmSettings>('/settings/llm'),
  updateLlmSettings: (body: LlmSettingsUpdate) =>
    request<LlmSettings>('/settings/llm', { method: 'PUT', body: JSON.stringify(body) }),
  testLlm: (mode?: 'api' | 'local') =>
    request<LlmTestResult>('/settings/llm/test', { method: 'POST', body: JSON.stringify(mode ? { mode } : {}) }),
  localModels: () => request<LocalModels>('/settings/llm/local-models'),

  generateSynthetic: (projectId: string, body: SyntheticRequest) =>
    request<Job>(`/projects/${projectId}/synthetic`, { method: 'POST', body: JSON.stringify(body) }),
  syntheticSummary: (projectId: string) => request<SyntheticSummary>(`/projects/${projectId}/synthetic/summary`),
  listPairs: (
    projectId: string,
    params: { status?: PairStatus; kind?: SyntheticKind; q?: string; min_rating?: number; offset?: number; limit?: number },
  ) => request<Paginated<SyntheticPair>>(`/projects/${projectId}/synthetic/pairs${query(params)}`),
  updatePair: (id: string, body: PairUpdate) =>
    request<SyntheticPair>(`/synthetic/pairs/${id}`, { method: 'PATCH', body: JSON.stringify(body) }),
  deletePair: (id: string) => request<void>(`/synthetic/pairs/${id}`, { method: 'DELETE' }),
  reviewPairs: (projectId: string, body: BulkReview) =>
    request<{ updated: number }>(`/projects/${projectId}/synthetic/review`, { method: 'POST', body: JSON.stringify(body) }),
}

export function errorMessage(error: unknown): string {
  if (error instanceof Error) return error.message
  return String(error)
}
