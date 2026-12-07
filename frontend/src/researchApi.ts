export type ApiPage<T> = {
  items: T[]
  limit: number
  offset: number
  total: number
  has_more: boolean
}

export type ApiErrorShape = {
  detail?: string | { code?: string; message?: string; errors?: Array<{ message?: string; loc?: unknown[] }> }
}

export class ApiError extends Error {
  readonly status: number
  readonly code?: string

  constructor(status: number, message: string, code?: string) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.code = code
  }
}

async function parseError(response: Response): Promise<ApiError> {
  let message = `Request failed (${response.status})`
  let code: string | undefined
  try {
    const body = (await response.json()) as ApiErrorShape
    const detail = body.detail
    if (typeof detail === 'string') message = detail
    else if (detail && typeof detail === 'object') {
      code = detail.code
      if (detail.message) message = detail.message
      else if (detail.errors?.length) {
        message = detail.errors
          .map((item) => `${Array.isArray(item.loc) ? item.loc.join('.') : 'request'}: ${item.message ?? 'Invalid value'}`)
          .join('; ')
      }
    }
  } catch {
    // Keep the HTTP status when the server returned a non-JSON error.
  }
  return new ApiError(response.status, message, code)
}

export async function apiGet<T>(path: string): Promise<T> {
  let lastError: unknown
  for (let attempt = 0; attempt < 2; attempt += 1) {
    try {
      const response = await fetch(path, { headers: { accept: 'application/json' } })
      if (!response.ok) throw await parseError(response)
      return (await response.json()) as T
    } catch (error) {
      if (error instanceof ApiError || attempt === 1) throw error
      lastError = error
      await new Promise((resolve) => setTimeout(resolve, 150))
    }
  }
  throw lastError instanceof Error ? lastError : new Error('Request failed')
}

export async function apiPost<T>(path: string, body?: unknown): Promise<T> {
  const response = await fetch(path, {
    method: 'POST',
    headers: { accept: 'application/json', 'content-type': 'application/json' },
    ...(body === undefined ? {} : { body: JSON.stringify(body) }),
  })
  if (!response.ok) throw await parseError(response)
  return (await response.json()) as T
}

export type DatasetRecord = {
  dataset_id: string
  name: string
  schema_version: string
}

export type ImportRecord = {
  dataset_id: string
  import_id: string
  format_version: string
  observation_count: number
  payload_count: number
  created_at: string
}

export type ApiObservation = {
  dataset_id: string
  import_id: string | null
  kind: string
  observation_id: string
  record: Record<string, unknown>
  payload: { sha256: string; source_path: string } | null
}

export type ReconstructionRecord = {
  run_id: string
  created_at: string
  status: string
  algorithm_id: string
  result: {
    status: string
    metadata?: {
      scale_status: string
      coordinate?: { kind: string; pose_direction: string | null; unit: string | null } | null
      geometry_representations: string[]
    } | null
    selection: {
      dataset_id: string
      import_id: string | null
      image_observation_ids: string[]
      calibration_observation_id?: string | null
    }
    outputs?: { camera_pose_observation_ids?: string[] } | null
    camera_poses?: Array<{ observation_id: string }>
    issues: Array<{ reason: string; message: string }>
  }
}

export type AdapterCapability = {
  adapter_id: string
  name: string
  version: string | null
  supports_calibration: boolean
  supports_multiple_images: boolean
  geometry_representations: string[]
  artifact_kinds: string[]
  scale_statuses: string[]
  minimum_images: number
  maximum_images: number | null
  requires_calibration: boolean
  supported_image_formats: string[]
  implemented: boolean
}

export type MetricCapability = {
  metric_id: string
  name: string
  version: string
  coordinate_frames: string[]
  scale_statuses: string[]
  pose_directions: string[]
  alignments: string[]
  minimum_valid_samples: number
  output_units: Record<string, string>
}

export type Capabilities = {
  adapters: AdapterCapability[]
  metrics: MetricCapability[]
  unsupported: Record<string, string>
}

export type EvaluationPose = {
  frame_id: string
  transform: {
    source_frame: string
    destination_frame: string
    matrix: number[][]
  }
  pose_direction: 'cam2w' | 'world2cam'
  coordinate_frame: string
  translation_unit: string
  scale_status: string
  timestamp?: unknown
}

export type EvaluationReport = {
  evaluation_id: string
  created_at: string
  status: string
  request: {
    dataset_id: string
    dataset_import_id: string | null
    reconstruction_run_id: string
    prediction: { frame_ids: string[]; coordinate_frame: string; pose_direction: string; translation_unit: string; scale_status: string }
    ground_truth: { frame_ids: string[]; coordinate_frame: string; pose_direction: string; translation_unit: string; scale_status: string }
  }
  validation: {
    status: string
    issues: Array<{ reason: string; message: string; frame_id?: string | null }>
    correspondence?: {
      correspondences: Array<{ frame_id: string }>
      missing_prediction_frames: string[]
      missing_ground_truth_frames: string[]
      unmatched_prediction_frames: string[]
      unmatched_ground_truth_frames: string[]
      duplicate_prediction_frame_ids: string[]
      duplicate_ground_truth_frame_ids: string[]
    } | null
  }
  metric_report: { results: Array<{ metric_id: string; metric_name: string; metric_version: string; status: string; valid_sample_count: number; rejected_sample_count: number; diagnostics: Array<{ code: string; message: string }>; numeric_result: Record<string, number>; output_unit: string | null }> }
  provenance: Record<string, unknown>
  input_snapshot?: { sha256: string } | null
  warnings: Array<{ code: string; message: string }>
}

export type DefinitionEnvelope = {
  definition: Record<string, unknown>
  reference: { benchmark_id: string; version: string; definition_sha256: string }
  definition_sha256: string
}

export type PlanRecord = {
  plan_sha256: string
  experiment_id: string
  status: string
  definition_reference: { benchmark_id: string; version: string; definition_sha256: string }
  validation: { status: string; issues: Array<{ code: string; message: string; severity: string; variant_id?: string | null }> }
  variants: Array<{
    variant_id: string
    resolved_dataset: { dataset_id: string; schema_version: string; import_id: string; image_count: number; calibration_count: number }
    adapter: AdapterCapability
    effective_model_identity: Record<string, unknown>
    required_inputs: { minimum_image_count: number; maximum_image_count: number | null; calibration_required: boolean; supported_image_formats: string[] }
  }>
  metrics: Array<Record<string, unknown>>
  acceptance_criteria: Array<Record<string, unknown>>
}

export type TrialRecord = {
  trial_id: string
  experiment_id: string
  variant_id: string
  status: string
  plan_sha256: string
  dataset: { dataset_id: string; import_id: string | null }
  reconstruction_run_id: string | null
  evaluation_run_id: string | null
  failures: Array<{ code: string; message: string }>
  warnings: Array<{ code: string; message: string }>
  source_references: Array<{ observation_id: string; payload_sha256: string }>
  artifact_references: Array<{ kind: string; sha256: string }>
}

export type AggregateRecord = {
  aggregation_id: string
  plan_sha256: string
  selected_trial_ids: string[]
  aggregation_status: string
  acceptance_status: string
  inputs_sha256: string
  trial_eligibility: Array<{ trial_id: string; classification: string; reason: string | null; metric_eligibility: Array<{ metric_id: string; status: string; reason: string | null }> }>
  metric_eligibility: Array<{ trial_id: string; metric_id: string; status: string; reason: string | null }>
  metric_groups: Array<{
    group_id: string
    metric_id: string
    metric_version: string
    comparability: string
    comparability_basis: Record<string, unknown> | null
    sources: Array<Record<string, unknown>>
    distributions: Array<{ value_id: string; unit: string | null; count: number; mean: number; median: number; minimum: number; maximum: number; standard_deviation: number; quantiles: Array<{ probability: number; value: number }> }>
  }>
  acceptance_outcomes: Array<{ status: string; evidence: string[]; reason: string | null }>
  provenance: Record<string, unknown>
}