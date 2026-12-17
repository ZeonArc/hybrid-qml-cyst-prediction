import {
  ApiError,
  type HealthResponse,
  type ModelInfo,
  type PredictionResponse,
  type ScanTypeStatus,
} from '@/types/prediction'

const DEFAULT_BASE_URL = 'http://127.0.0.1:8000'

/** Backend base URL (no trailing slash), configured through VITE_API_BASE_URL. */
export const API_BASE_URL: string = (
  import.meta.env.VITE_API_BASE_URL?.trim() || DEFAULT_BASE_URL
).replace(/\/+$/, '')

const HEALTH_TIMEOUT_MS = 5_000
const PREDICT_TIMEOUT_MS = 120_000 // quantum simulation + Grad-CAM on CPU can be slow on first request

const PNG_DATA_URI = /^data:image\/png;base64,[A-Za-z0-9+/=]+$/

// ---------------------------------------------------------------------------
// runtime validation (the network boundary is untyped)
// ---------------------------------------------------------------------------
const isRecord = (v: unknown): v is Record<string, unknown> =>
  typeof v === 'object' && v !== null && !Array.isArray(v)

const isNumberArray = (v: unknown, length?: number): v is number[] =>
  Array.isArray(v) &&
  (length === undefined || v.length === length) &&
  v.every((x) => typeof x === 'number' && Number.isFinite(x))

export function isPredictionResponse(v: unknown): v is PredictionResponse {
  if (!isRecord(v)) return false
  if (typeof v.diagnosis !== 'string' || typeof v.class_index !== 'number') return false
  if (typeof v.confidence_percent !== 'number' || typeof v.inference_latency_ms !== 'number') return false
  if (!isRecord(v.class_probabilities)) return false
  if (!Object.values(v.class_probabilities).every((x) => typeof x === 'number')) return false
  if (typeof v.preprocessed_image_base64 !== 'string') return false
  if (v.gradcam_image_base64 !== null && typeof v.gradcam_image_base64 !== 'string') return false
  if (!isRecord(v.latency_breakdown_ms)) return false
  if (v.quantum_telemetry !== null) {
    const q = v.quantum_telemetry
    if (!isRecord(q) || typeof q.num_qubits !== 'number' || typeof q.num_layers !== 'number') return false
    if (!isNumberArray(q.encoding_angles_rad, q.num_qubits)) return false
    if (!isNumberArray(q.pauli_z_expectations, q.num_qubits)) return false
  }
  return true
}

/** Images from the API are only displayed if they are PNG data URIs (never arbitrary URLs). */
export const isSafeImageUri = (uri: string | null | undefined): uri is string =>
  typeof uri === 'string' && PNG_DATA_URI.test(uri)

// ---------------------------------------------------------------------------
// fetch helper
// ---------------------------------------------------------------------------
async function request(
  path: string,
  init: RequestInit,
  timeoutMs: number,
  outerSignal?: AbortSignal,
): Promise<Response> {
  const controller = new AbortController()
  const onAbort = () => controller.abort(new DOMException('aborted', 'AbortError'))
  outerSignal?.addEventListener('abort', onAbort, { once: true })
  let timedOut = false
  const timer = setTimeout(() => {
    timedOut = true
    controller.abort()
  }, timeoutMs)
  try {
    return await fetch(`${API_BASE_URL}${path}`, { ...init, signal: controller.signal })
  } catch {
    if (timedOut) throw new ApiError('timeout', 'The backend did not answer in time.')
    if (outerSignal?.aborted) throw new ApiError('aborted', 'Request cancelled.')
    throw new ApiError(
      'network',
      `Cannot reach the backend at ${API_BASE_URL}. Is the API running and are CORS origins configured?`,
    )
  } finally {
    clearTimeout(timer)
    outerSignal?.removeEventListener('abort', onAbort)
  }
}

async function errorFromResponse(res: Response): Promise<ApiError> {
  let detail = `The server responded with HTTP ${res.status}.`
  try {
    const body: unknown = await res.json()
    if (isRecord(body)) {
      if (typeof body.detail === 'string') detail = body.detail
      // FastAPI validation errors: detail is a list of {msg: string}
      else if (Array.isArray(body.detail) && isRecord(body.detail[0]) && typeof body.detail[0].msg === 'string')
        detail = `Invalid request: ${body.detail[0].msg}`
    }
  } catch {
    /* body was not JSON - keep the generic message */
  }
  return new ApiError('http', detail, res.status)
}

async function getJson<T>(path: string, timeoutMs: number, signal?: AbortSignal): Promise<T> {
  const res = await request(path, { method: 'GET', headers: { Accept: 'application/json' } }, timeoutMs, signal)
  if (!res.ok) throw await errorFromResponse(res)
  try {
    return (await res.json()) as T
  } catch {
    throw new ApiError('invalid-response', 'The backend returned a response that is not valid JSON.')
  }
}

// ---------------------------------------------------------------------------
// public API
// ---------------------------------------------------------------------------
export async function getHealth(signal?: AbortSignal): Promise<HealthResponse> {
  const body = await getJson<unknown>('/health', HEALTH_TIMEOUT_MS, signal)
  if (!isRecord(body) || typeof body.model_ready !== 'boolean') {
    throw new ApiError('invalid-response', 'Unexpected /health response.')
  }
  return body as unknown as HealthResponse
}

const scanQuery = (scanType?: string) => (scanType ? `scan_type=${encodeURIComponent(scanType)}` : '')

export async function getScanTypes(signal?: AbortSignal): Promise<ScanTypeStatus[]> {
  const body = await getJson<unknown>('/api/v1/scan-types', HEALTH_TIMEOUT_MS, signal)
  const ok =
    Array.isArray(body) &&
    body.every(
      (s) =>
        isRecord(s) &&
        typeof s.key === 'string' &&
        typeof s.title === 'string' &&
        typeof s.model_ready === 'boolean' &&
        Array.isArray(s.classes) &&
        Array.isArray(s.kinds) &&
        s.classes.length === s.kinds.length,
    )
  if (!ok) throw new ApiError('invalid-response', 'Unexpected /api/v1/scan-types response.')
  return body as ScanTypeStatus[]
}

export async function getModelInfo(scanType?: string, signal?: AbortSignal): Promise<ModelInfo> {
  const q = scanQuery(scanType)
  const body = await getJson<unknown>(`/api/v1/model-info${q ? `?${q}` : ''}`, HEALTH_TIMEOUT_MS, signal)
  if (!isRecord(body) || !Array.isArray(body.classes)) {
    throw new ApiError('invalid-response', 'Unexpected /api/v1/model-info response.')
  }
  return body as unknown as ModelInfo
}

export async function predict(
  file: File,
  options: { gradcam?: boolean; scanType?: string; signal?: AbortSignal } = {},
): Promise<PredictionResponse> {
  const form = new FormData()
  form.append('file', file) // field name required by the backend
  const params = [options.gradcam === undefined ? '' : `gradcam=${options.gradcam}`, scanQuery(options.scanType)].filter(Boolean)
  const query = params.length ? `?${params.join('&')}` : ''
  const res = await request(
    `/api/v1/predict${query}`,
    { method: 'POST', body: form, headers: { Accept: 'application/json' } },
    PREDICT_TIMEOUT_MS,
    options.signal,
  )
  if (!res.ok) throw await errorFromResponse(res)
  let body: unknown
  try {
    body = await res.json()
  } catch {
    throw new ApiError('invalid-response', 'The backend returned a response that is not valid JSON.')
  }
  if (!isPredictionResponse(body)) {
    throw new ApiError(
      'invalid-response',
      'The backend response does not match the expected schema. Frontend and backend versions may differ.',
    )
  }
  return body
}
