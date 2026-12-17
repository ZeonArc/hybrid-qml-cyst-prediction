/**
 * API contract with the FastAPI backend (backend/schemas.py).
 * Field names must match exactly - tests/test_api.py checks this file against the backend schema.
 */

export interface QuantumTelemetry {
  num_qubits: number
  num_layers: number
  /** Bottleneck angles fed to the RY embedding, in [-pi, pi]. */
  encoding_angles_rad: number[]
  /** Pauli-Z expectation values per qubit, in [-1, 1]. NOT class probabilities. */
  pauli_z_expectations: number[]
}

export interface LatencyBreakdown {
  preprocess_ms: number
  model_ms: number
  render_ms: number
}

export interface PredictionResponse {
  diagnosis: string
  class_index: number
  confidence_percent: number
  /** Softmax probabilities in percent, keyed by class display name. */
  class_probabilities: Record<string, number>
  /** null when the loaded checkpoint uses the classical baseline head. */
  quantum_telemetry: QuantumTelemetry | null
  /** PNG data URI, or null if Grad-CAM was disabled or failed. */
  gradcam_image_base64: string | null
  gradcam_error: string | null
  /** PNG data URI of the 224x224 CLAHE image the model actually received. */
  preprocessed_image_base64: string
  inference_latency_ms: number
  latency_breakdown_ms: LatencyBreakdown
  /** True when the checkpoint comes from a pipeline smoke test: predictions are meaningless. */
  is_smoke_test_checkpoint: boolean
}

export interface HealthResponse {
  status: string
  model_ready: boolean
  detail: string | null
  device: string | null
}

export interface ModelArchitecture {
  backbone: string
  head: 'quantum' | 'classical'
  n_qubits: number
  n_layers: number
  quantum_device: string
  use_hadamard: boolean
  bottleneck_hidden: number
}

export interface CheckpointInfo {
  provenance: string | null
  is_smoke_test: boolean
  created_utc: string | null
  best_epoch: number | null
}

export interface ClassEvaluation {
  class_name: string
  precision: number
  recall: number
  f1: number
  support: number
  roc_auc: number | null
}

/** Held-out test metrics of the loaded checkpoint (served only when verified against it). */
export interface Evaluation {
  split: string
  n_samples: number
  accuracy: number
  f1_macro: number
  roc_auc_ovr_macro: number | null
  per_class: ClassEvaluation[]
  confusion_matrix: number[][]
}

/** How the dashboard colours a class (colour only; no clinical meaning). */
export type ClassKind = 'normal' | 'cyst' | 'solid'

/** One registered scan type (imaging modality + organ + label set). GET /api/v1/scan-types */
export interface ScanTypeInfo {
  key: string
  title: string
  modality: string
  organ: string
  classes: string[]
  short_names: string[]
  kinds: ClassKind[]
  source: string
  note: string | null
}

export interface ScanTypeStatus extends ScanTypeInfo {
  model_ready: boolean
  detail: string | null
  is_default: boolean
}

export interface ModelInfo {
  model_ready: boolean
  detail: string | null
  device: string | null
  classes: string[]
  scan_type: ScanTypeInfo | null
  architecture: ModelArchitecture | null
  parameters: Record<string, number> | null
  image_size: number
  max_upload_mb: number
  supported_formats: string[]
  checkpoint: CheckpointInfo | null
  evaluation: Evaluation | null
  evaluation_note: string | null
}

/** Connection state shown in the header. */
export type BackendStatus = 'checking' | 'offline' | 'no-model' | 'ready'

export type ApiErrorKind = 'network' | 'timeout' | 'http' | 'invalid-response' | 'aborted'

export class ApiError extends Error {
  readonly kind: ApiErrorKind
  readonly status?: number

  constructor(kind: ApiErrorKind, message: string, status?: number) {
    super(message)
    this.name = 'ApiError'
    this.kind = kind
    this.status = status
  }
}
