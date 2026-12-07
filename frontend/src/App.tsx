import { FormEvent, useEffect, useMemo, useRef, useState } from 'react'
import { BenchmarkWorkspace, EvaluationWorkspace } from './ResearchWorkspaces'

type Dataset = {
  dataset_id: string
  name: string
  description: string | null
  schema_version: string
  created_at: string
  modified_at: string
  status: string
  validation_status: string
}

type Observation = {
  dataset_id: string
  kind: string
  observation_id: string
  record: Record<string, unknown>
  payload: { sha256: string; source_path: string } | null
}

type DatasetDetail = {
  dataset: Dataset
  stats: {
    observation_counts: Record<string, number>
    payload_count: number
    payload_bytes: number
  }
}

type QualityReport = {
  overall_status: string
  profile: string
  checks: Array<{
    code: string
    category: string
    status: string
    severity: string
    description: string
    observation_ids: string[]
    metrics: Record<string, string | number | boolean | null>
  }>
  readiness: {
    status: string
    requirements: Array<{
      code: string
      required: boolean
      status: string
      description: string
    }>
  }
}

type StoredQualityReport = {
  report_id: string
  profile: QualityProfile
  created_at: string
  report: QualityReport
}

type ReconstructionRun = {
  run_id: string
  created_at: string
  status: string
  algorithm_id: string
  result: {
    status: string
    algorithm_id: string
    algorithm_version: string | null
    sources: Array<{ observation_id: string; payload_sha256: string }>
    points: Array<Record<string, unknown>>
    camera_poses: Array<Record<string, unknown>>
    quality: {
      first_feature_count: number
      second_feature_count: number
      candidate_correspondence_count: number
      geometric_inlier_count: number
      triangulated_point_count: number
      median_reprojection_error_px: number | null
      median_parallax_degrees: number | null
      essential_matrix_inlier_count?: number | null
      pose_support_ratio?: number | null
      positive_depth_support_ratio?: number | null
      first_inlier_spatial_bin_count?: number | null
      second_inlier_spatial_bin_count?: number | null
      first_inlier_hull_area_ratio?: number | null
      second_inlier_hull_area_ratio?: number | null
    } | null
    artifacts: Array<{ artifact_id: string; kind: string; sha256: string }>
    issues: Array<{ reason: string; message: string; observation_id: string | null }>
  }
}

type ProcessingRun = {
  run_id: string
  observation_id: string
  source_payload_sha256: string
  created_at: string
  result: {
    status: string
    pixels_decoded: boolean
    decoder_name: string | null
    decoder_version: string | null
    errors: Array<{ code: string; message: string }>
    derived_outputs: Array<{
      sha256: string
      media_type: string
      size_bytes: number
      width: number
      height: number
      pixel_format: string
      source_format: string
    }>
  }
}

type Section = 'overview' | 'observations' | 'quality' | 'processing' | 'evaluation' | 'benchmarks'
type QualityProfile =
  | 'general_inspection'
  | 'image_sequence'
  | 'image_imu_synchronization'
  | 'pose_trajectory_analysis'

const sections: Array<{ id: Section; label: string }> = [
  { id: 'overview', label: 'Overview' },
  { id: 'observations', label: 'Observations' },
  { id: 'quality', label: 'Quality & preflight' },
  { id: 'processing', label: 'Processing results' },
  { id: 'evaluation', label: 'Evaluation' },
  { id: 'benchmarks', label: 'Benchmarks' },
]

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, init)
  if (!response.ok) {
    let detail = `Request failed (${response.status})`
    try {
      const body = (await response.json()) as { detail?: unknown }
      if (typeof body.detail === 'string') detail = body.detail
    } catch {
      // The response body may not be JSON; keep the useful HTTP status.
    }
    throw new Error(detail)
  }
  return (await response.json()) as T
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KiB`
  return `${(bytes / (1024 * 1024)).toFixed(1)} MiB`
}

function statusClass(status: string): string {
  return `status status-${status.toLowerCase().replace(/_/g, '-')}`
}

function humanize(value: string): string {
  return value.replace(/_/g, ' ')
}

function formatPercentage(value: number | null | undefined): string {
  return typeof value === 'number' && Number.isFinite(value)
    ? `${(value * 100).toFixed(1)}%`
    : 'Not recorded'
}

function formatSpatialCoverage(
  bins: number | null | undefined,
  hullAreaRatio: number | null | undefined,
): string {
  const binCount = typeof bins === 'number' ? `${bins}/16 bins` : 'Not recorded'
  return `${binCount} · ${formatPercentage(hullAreaRatio)} hull`
}

export default function App() {
  const [datasets, setDatasets] = useState<Dataset[]>([])
  const [selectedDatasetId, setSelectedDatasetId] = useState('')
  const selectedDatasetIdRef = useRef(selectedDatasetId)
  selectedDatasetIdRef.current = selectedDatasetId
  const [detail, setDetail] = useState<DatasetDetail | null>(null)
  const [observations, setObservations] = useState<Observation[]>([])
  const [observationsOffset, setObservationsOffset] = useState(0)
  const [hasMoreObservations, setHasMoreObservations] = useState(false)
  const [quality, setQuality] = useState<QualityReport | null>(null)
  const [qualityHistory, setQualityHistory] = useState<StoredQualityReport[]>([])
  const [profile, setProfile] = useState<QualityProfile>('general_inspection')
  const [runs, setRuns] = useState<ProcessingRun[]>([])
  const [reconstructionRuns, setReconstructionRuns] = useState<ReconstructionRun[]>([])
  const [selectedObservationKey, setSelectedObservationKey] = useState('')
  const [imageUrl, setImageUrl] = useState('')
  const [imageError, setImageError] = useState('')
  const [section, setSection] = useState<Section>('overview')
  const [loading, setLoading] = useState(false)
  const [busyAction, setBusyAction] = useState('')
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [datasetName, setDatasetName] = useState('')
  const [datasetDescription, setDatasetDescription] = useState('')
  const [archive, setArchive] = useState<File | null>(null)

  const selectedDataset = datasets.find((dataset) => dataset.dataset_id === selectedDatasetId)
  const selectedObservation = useMemo(
    () =>
      observations.find(
        (item) => `${item.kind}:${item.observation_id}` === selectedObservationKey,
      ),
    [observations, selectedObservationKey],
  )

  function selectDataset(datasetId: string) {
    selectedDatasetIdRef.current = datasetId
    setSelectedDatasetId(datasetId)
    setDetail(null)
    setObservations([])
    setObservationsOffset(0)
    setHasMoreObservations(false)
    setQuality(null)
    setQualityHistory([])
    setRuns([])
    setReconstructionRuns([])
    setSelectedObservationKey('')
    setImageUrl('')
    setImageError('')
  }

  async function refreshDatasets(preferredId?: string) {
    const items = await requestJson<Dataset[]>('/api/datasets')
    setDatasets(items)
    if (preferredId && items.some((item) => item.dataset_id === preferredId)) {
      selectDataset(preferredId)
    } else if (!items.some((item) => item.dataset_id === selectedDatasetId)) {
      selectDataset(items[0]?.dataset_id ?? '')
    }
  }

  useEffect(() => {
    let cancelled = false
    setLoading(true)
    requestJson<Dataset[]>('/api/datasets')
      .then((items) => {
        if (cancelled) return
        setDatasets(items)
        selectDataset(items[0]?.dataset_id ?? '')
      })
      .catch((cause: unknown) => {
        if (!cancelled) setError(cause instanceof Error ? cause.message : 'Could not load datasets.')
      })
      .finally(() => {
        if (!cancelled) setLoading(false)
      })
    return () => {
      cancelled = true
    }
  }, [])

  useEffect(() => {
    if (!selectedDatasetId) {
      setDetail(null)
      setObservations([])
      setObservationsOffset(0)
      setHasMoreObservations(false)
      setQuality(null)
      setQualityHistory([])
      setRuns([])
      setReconstructionRuns([])
      setSelectedObservationKey('')
      setImageUrl('')
      return
    }
    let cancelled = false
    setLoading(true)
    setError('')
    Promise.all([
      requestJson<DatasetDetail>(`/api/datasets/${encodeURIComponent(selectedDatasetId)}`),
      requestJson<{ items: Observation[]; has_more: boolean }>(
        `/api/datasets/${encodeURIComponent(selectedDatasetId)}/observations?limit=500`,
      ),
      requestJson<ProcessingRun[]>(
        `/api/datasets/${encodeURIComponent(selectedDatasetId)}/runs`,
      ),
      requestJson<StoredQualityReport[]>(
        `/api/datasets/${encodeURIComponent(selectedDatasetId)}/quality/history`,
      ),
      requestJson<ReconstructionRun[]>(
        `/api/datasets/${encodeURIComponent(selectedDatasetId)}/reconstruction/runs`,
      ),
    ])
      .then(([nextDetail, observationPage, nextRuns, nextQualityHistory, nextReconstructionRuns]) => {
        if (cancelled) return
        setDetail(nextDetail)
        setObservations(observationPage.items)
        setObservationsOffset(observationPage.items.length)
        setHasMoreObservations(observationPage.has_more)
        setRuns(nextRuns)
        setReconstructionRuns(nextReconstructionRuns)
        setQualityHistory(nextQualityHistory)
        setQuality(nextQualityHistory[nextQualityHistory.length - 1]?.report ?? null)
        if (nextQualityHistory.length) {
          setProfile(nextQualityHistory[nextQualityHistory.length - 1].profile)
        }
        const firstImage = observationPage.items.find((item) => item.kind === 'image_frame')
        setSelectedObservationKey(
          firstImage ? `${firstImage.kind}:${firstImage.observation_id}` : '',
        )
      })
      .catch((cause: unknown) => {
        if (!cancelled) setError(cause instanceof Error ? cause.message : 'Could not load dataset.')
      })
      .finally(() => {
        if (!cancelled) setLoading(false)
      })
    return () => {
      cancelled = true
    }
  }, [selectedDatasetId])

  async function refreshSelectedDataset() {
    if (!selectedDatasetId) return
    const datasetId = selectedDatasetId
    const encodedId = encodeURIComponent(datasetId)
    const [nextDetail, observationPage, nextRuns, nextQualityHistory, nextReconstructionRuns] = await Promise.all([
      requestJson<DatasetDetail>(`/api/datasets/${encodedId}`),
      requestJson<{ items: Observation[]; has_more: boolean }>(
        `/api/datasets/${encodedId}/observations?limit=500`,
      ),
      requestJson<ProcessingRun[]>(`/api/datasets/${encodedId}/runs`),
      requestJson<StoredQualityReport[]>(`/api/datasets/${encodedId}/quality/history`),
      requestJson<ReconstructionRun[]>(`/api/datasets/${encodedId}/reconstruction/runs`),
    ])
    if (selectedDatasetIdRef.current !== datasetId) return
    setDetail(nextDetail)
    setObservations(observationPage.items)
    setObservationsOffset(observationPage.items.length)
    setHasMoreObservations(observationPage.has_more)
    setRuns(nextRuns)
    setReconstructionRuns(nextReconstructionRuns)
    setQualityHistory(nextQualityHistory)
    setQuality(nextQualityHistory[nextQualityHistory.length - 1]?.report ?? null)
    if (nextQualityHistory.length) {
      setProfile(nextQualityHistory[nextQualityHistory.length - 1].profile)
    }
    const firstImage = observationPage.items.find((item) => item.kind === 'image_frame')
    setSelectedObservationKey(firstImage ? `${firstImage.kind}:${firstImage.observation_id}` : '')
  }

  async function loadMoreObservations() {
    if (!selectedDatasetId || !hasMoreObservations || busyAction) return
    const datasetId = selectedDatasetId
    setError('')
    setBusyAction('observations')
    try {
      const page = await requestJson<{ items: Observation[]; has_more: boolean }>(
        `/api/datasets/${encodeURIComponent(datasetId)}/observations?limit=500&offset=${observationsOffset}`,
      )
      if (selectedDatasetIdRef.current !== datasetId) return
      setObservations((current) => [...current, ...page.items])
      setObservationsOffset((offset) => offset + page.items.length)
      setHasMoreObservations(page.has_more)
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Could not load more observations.')
    } finally {
      setBusyAction('')
    }
  }

  useEffect(() => {
    if (!selectedObservation || selectedObservation.kind !== 'image_frame') {
      setImageUrl('')
      setImageError('')
      return
    }
    setImageUrl('')
    setImageError('')
    const query = new URLSearchParams({ kind: selectedObservation.kind })
    const url = `/api/datasets/${encodeURIComponent(selectedDatasetId)}/observations/${encodeURIComponent(selectedObservation.observation_id)}/media?${query}`
    let objectUrl = ''
    let cancelled = false
    fetch(url)
      .then(async (response) => {
        if (!response.ok) {
          let reason = `Image preview unavailable (${response.status})`
          try {
            const body = (await response.json()) as { detail?: unknown }
            if (typeof body.detail === 'string') reason = body.detail
          } catch {
            // The status remains enough to explain a non-JSON media failure.
          }
          throw new Error(reason)
        }
        return response.blob()
      })
      .then((blob) => {
        if (cancelled) return
        objectUrl = URL.createObjectURL(blob)
        setImageUrl(objectUrl)
        setImageError('')
      })
      .catch((cause: unknown) => {
        if (!cancelled) setImageUrl('')
        if (!cancelled && cause instanceof Error) {
          setImageError(cause.message)
        }
      })
    return () => {
      cancelled = true
      if (objectUrl) URL.revokeObjectURL(objectUrl)
    }
  }, [selectedDatasetId, selectedObservation])

  async function createDataset(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    setError('')
    setNotice('')
    setBusyAction('create')
    try {
      const dataset = await requestJson<Dataset>('/api/datasets', {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ name: datasetName, description: datasetDescription }),
      })
      await refreshDatasets(dataset.dataset_id)
      setDatasetName('')
      setDatasetDescription('')
      setNotice(`Created “${dataset.name}”.`)
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Could not create dataset.')
    } finally {
      setBusyAction('')
    }
  }

  async function importPackage(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!selectedDatasetId) {
      setError('Create or select a dataset before importing a package.')
      return
    }
    if (!archive) {
      setError('Choose a ZIP package to import.')
      return
    }
    setError('')
    setNotice('')
    setBusyAction('import')
    try {
      const result = await requestJson<{
        added_observations: number
        payload_count: number
      }>(
        `/api/datasets/${encodeURIComponent(selectedDatasetId)}/import`,
        {
          method: 'POST',
          headers: { 'content-type': 'application/zip' },
          body: archive,
        },
      )
      await refreshDatasets(selectedDatasetId)
      await refreshSelectedDataset()
      setArchive(null)
      const input = document.getElementById('package-file') as HTMLInputElement | null
      if (input) input.value = ''
      setNotice(
        `Imported ${result.added_observations} observations and ${result.payload_count} payloads.`,
      )
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Could not import package.')
    } finally {
      setBusyAction('')
    }
  }

  async function assessQuality() {
    if (!selectedDatasetId) return
    setError('')
    setBusyAction('quality')
    try {
      const query = new URLSearchParams({ profile })
      const report = await requestJson<QualityReport>(
        `/api/datasets/${encodeURIComponent(selectedDatasetId)}/quality?${query}`,
        { method: 'POST' },
      )
      setQuality(report)
      setQualityHistory(
        await requestJson<StoredQualityReport[]>(
          `/api/datasets/${encodeURIComponent(selectedDatasetId)}/quality/history`,
        ),
      )
      setSection('quality')
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Quality assessment failed.')
    } finally {
      setBusyAction('')
    }
  }

  async function processSelectedImage() {
    if (!selectedDatasetId || !selectedObservation) return
    setError('')
    setNotice('')
    setBusyAction('process')
    try {
      const query = new URLSearchParams({ kind: selectedObservation.kind })
      const response = await requestJson<{ result: ProcessingRun['result'] }>(
        `/api/datasets/${encodeURIComponent(selectedDatasetId)}/observations/${encodeURIComponent(selectedObservation.observation_id)}/process?${query}`,
        { method: 'POST' },
      )
      const nextRuns = await requestJson<ProcessingRun[]>(
        `/api/datasets/${encodeURIComponent(selectedDatasetId)}/runs`,
      )
      setRuns(nextRuns)
      if (response.result.status === 'succeeded') {
        setNotice('Image decoded successfully. Result metadata has been saved.')
      } else {
        setError(response.result.errors[0]?.message ?? 'Image processing did not complete.')
      }
      setSection('processing')
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Image processing failed.')
    } finally {
      setBusyAction('')
    }
  }

  async function runReconstruction() {
    if (!selectedDatasetId) return
    const imageIds = observations
      .filter((item) => item.kind === 'image_frame')
      .map((item) => item.observation_id)
    if (imageIds.length === 0) {
      setError('Reconstruction preflight requires at least one image observation.')
      return
    }
    const calibrationId = observations.find((item) => item.kind === 'camera_calibration')?.observation_id
    setError('')
    setNotice('')
    setBusyAction('reconstruction')
    try {
      const response = await requestJson<{ run_id: string; result: ReconstructionRun['result'] }>(
        `/api/datasets/${encodeURIComponent(selectedDatasetId)}/reconstruction/run`,
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            dataset_id: selectedDatasetId,
            image_observation_ids: imageIds,
            calibration_observation_id: calibrationId,
          }),
        },
      )
      setReconstructionRuns(
        await requestJson<ReconstructionRun[]>(
          `/api/datasets/${encodeURIComponent(selectedDatasetId)}/reconstruction/runs`,
        ),
      )
      if (response.result.status === 'not_implemented') {
        setError('Reconstruction is not implemented: no reconstruction algorithm is configured.')
      } else if (response.result.status !== 'succeeded') {
        const message = response.result.issues[0]?.message ?? 'Reconstruction did not complete.'
        setError(
          response.result.status === 'quality_rejected'
            ? `Reconstruction quality rejected: ${message}`
            : message,
        )
      }
      setSection('processing')
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Reconstruction run failed.')
    } finally {
      setBusyAction('')
    }
  }

  return (
    <div className="app-shell">
      <aside className="sidebar" aria-label="Application sidebar">
        <a className="brand" href="#main-content" aria-label="DRONE LAB 3.0 home">
          <span className="brand-mark" aria-hidden="true">D3</span>
          <span><strong>DRONE LAB</strong><small>Research workstation</small></span>
        </a>
        <label className="field-label" htmlFor="dataset-select">Active dataset</label>
        <select
          id="dataset-select"
          value={selectedDatasetId}
          onChange={(event) => {
            selectDataset(event.target.value)
            setError('')
            setNotice('')
          }}
          disabled={datasets.length === 0 || Boolean(busyAction)}
        >
          {datasets.length === 0 && <option value="">No datasets yet</option>}
          {datasets.map((dataset) => (
            <option key={dataset.dataset_id} value={dataset.dataset_id}>
              {dataset.name}
            </option>
          ))}
        </select>
        <nav className="primary-nav" aria-label="Main navigation">
          {sections.map((item) => (
            <button
              key={item.id}
              type="button"
              className={section === item.id ? 'nav-item active' : 'nav-item'}
              aria-current={section === item.id ? 'page' : undefined}
              onClick={() => setSection(item.id)}
              disabled={!selectedDatasetId && !['overview', 'evaluation', 'benchmarks'].includes(item.id)}
            >
              <span className={`nav-icon icon-${item.id}`} aria-hidden="true" />
              {item.label}
            </button>
          ))}
        </nav>
        <div className="sidebar-foot">
          <span className="online-indicator" />
          Offline workspace
          <span className="version-label">v3.0 · CPU baseline</span>
        </div>
      </aside>

      <main id="main-content" className="main-content">
        <header className="topbar">
          <div className="breadcrumb">Workspace <span>/</span> {selectedDataset?.name ?? 'Datasets'}</div>
          <span className="offline-badge"><span /> Local data only</span>
        </header>
        <div className="page-content">
          <div className="page-heading">
            <div>
              <p className="eyebrow">DRONE LAB 3.0 / OFFLINE DATA</p>
              <h1>{section === 'overview' ? 'Dataset workspace' : sections.find((item) => item.id === section)?.label}</h1>
              <p className="lede">{section === 'evaluation'
                ? 'Validate explicit pose inputs and inspect reproducible metric reports.'
                : section === 'benchmarks'
                  ? 'Plan and execute explicit trials, then inspect comparable aggregate groups.'
                  : 'Inspect recordings, validate their quality, and run bounded still-image decoding.'}</p>
            </div>
            {selectedDataset && (
              <span className="dataset-state">{humanize(selectedDataset.status)}</span>
            )}
          </div>

          {error && <div className="alert alert-error" role="alert">{error}</div>}
          {notice && <div className="alert alert-success" role="status">{notice}</div>}
          {loading && <div className="loading-line" role="status">Loading dataset…</div>}

          {!selectedDatasetId && !loading && ['overview', 'observations', 'quality', 'processing'].includes(section) && (
            <section className="empty-workspace">
              <div className="empty-icon" aria-hidden="true">＋</div>
              <h2>Start with a dataset</h2>
              <p>Create a local dataset, then import a versioned DRONE LAB ZIP package.</p>
              <a href="#create-dataset">Create dataset</a>
            </section>
          )}

          {section === 'evaluation' && <EvaluationWorkspace />}
          {section === 'benchmarks' && <BenchmarkWorkspace />}

          {section === 'overview' && (
            <div className="overview-layout">
              <section className="panel create-panel" id="create-dataset">
                <div className="panel-heading">
                  <div><p className="eyebrow">LOCAL CATALOG</p><h2>Create a dataset</h2></div>
                  <span className="panel-index">01</span>
                </div>
                <form onSubmit={createDataset} className="stack-form">
                  <label htmlFor="dataset-name">Dataset name</label>
                  <input
                    id="dataset-name"
                    value={datasetName}
                    onChange={(event) => setDatasetName(event.target.value)}
                    maxLength={200}
                    required
                    disabled={Boolean(busyAction)}
                    placeholder="e.g. indoor-flight-01"
                  />
                  <label htmlFor="dataset-description">Description <span className="optional">Optional</span></label>
                  <textarea
                    id="dataset-description"
                    value={datasetDescription}
                    onChange={(event) => setDatasetDescription(event.target.value)}
                    maxLength={4000}
                    rows={3}
                    disabled={Boolean(busyAction)}
                    placeholder="Recording source, location, or notes"
                  />
                  <button className="button button-primary" type="submit" disabled={Boolean(busyAction)}>
                    {busyAction === 'create' ? 'Creating…' : 'Create dataset'}
                  </button>
                </form>
              </section>

              <section className="panel import-panel">
                <div className="panel-heading">
                  <div><p className="eyebrow">DATA INGESTION</p><h2>Import a package</h2></div>
                  <span className="panel-index">02</span>
                </div>
                <p className="panel-copy">Import a ZIP archive with <code>manifest.json</code> at its root and payload paths relative to it.</p>
                <form onSubmit={importPackage} className="stack-form">
                  <label htmlFor="package-file">Interchange ZIP package</label>
                  <input
                    id="package-file"
                    type="file"
                    accept=".zip,application/zip"
                    disabled={Boolean(busyAction)}
                    onChange={(event) => setArchive(event.target.files?.[0] ?? null)}
                  />
                  <p className="hint">Maximum upload: 512 MiB. ZIP paths and expanded size are validated before import.</p>
                  <button className="button button-secondary" type="submit" disabled={!selectedDatasetId || Boolean(busyAction)}>
                    {busyAction === 'import' ? 'Importing package…' : 'Import into selected dataset'}
                  </button>
                </form>
              </section>

              {selectedDataset && detail && (
                <section className="panel dataset-summary">
                  <div className="panel-heading">
                    <div><p className="eyebrow">SELECTED DATASET</p><h2>{selectedDataset.name}</h2></div>
                    <button className="text-button" type="button" onClick={() => setSection('observations')}>Inspect observations <span aria-hidden="true">→</span></button>
                  </div>
                  <p className="summary-description">{selectedDataset.description || 'No description supplied.'}</p>
                  <div className="metric-grid">
                    <Metric label="Observations" value={Object.values(detail.stats.observation_counts).reduce((sum, count) => sum + count, 0).toLocaleString()} />
                    <Metric label="Payloads" value={detail.stats.payload_count.toLocaleString()} />
                    <Metric label="Payload storage" value={formatBytes(detail.stats.payload_bytes)} />
                    <Metric label="Schema" value={selectedDataset.schema_version} />
                  </div>
                  <p className="subtle">Created {new Date(selectedDataset.created_at).toLocaleString()} · Catalog validation: {humanize(selectedDataset.validation_status)}</p>
                </section>
              )}
            </div>
          )}

          {section === 'observations' && selectedDatasetId && (
            <div className="content-grid">
              <section className="panel observation-panel">
                <div className="panel-heading">
                  <div><p className="eyebrow">CATALOG INVENTORY</p><h2>Observations</h2></div>
                  <span className="count-badge">{observations.length} loaded</span>
                </div>
                {observations.length === 0 ? (
                  <EmptyState title="No observations imported" text="Import a dataset package from the workspace overview." />
                ) : (
                  <div className="observation-list" role="group" aria-label="Dataset observations">
                    {observations.map((observation) => {
                      const key = `${observation.kind}:${observation.observation_id}`
                      return (
                        <button
                          key={key}
                          type="button"
                          disabled={Boolean(busyAction)}
                          aria-pressed={selectedObservationKey === key}
                          className={selectedObservationKey === key ? 'observation-row selected' : 'observation-row'}
                          onClick={() => setSelectedObservationKey(key)}
                        >
                          <span className="observation-type">{observation.kind === 'image_frame' ? 'IMG' : observation.kind.slice(0, 3).toUpperCase()}</span>
                          <span className="observation-name"><strong>{observation.observation_id}</strong><small>{humanize(observation.kind)}</small></span>
                          <span className={observation.payload ? 'payload-dot present' : 'payload-dot'} title={observation.payload ? 'Payload referenced' : 'No payload'} />
                        </button>
                      )
                    })}
                  </div>
                )}
                {hasMoreObservations && (
                  <button className="button button-secondary load-more" type="button" onClick={loadMoreObservations} disabled={Boolean(busyAction)}>
                    {busyAction === 'observations' ? 'Loading…' : 'Load more observations'}
                  </button>
                )}
              </section>

              <section className="panel detail-panel">
                {selectedObservation ? (
                  <>
                    <div className="panel-heading">
                      <div><p className="eyebrow">OBSERVATION DETAIL</p><h2>{selectedObservation.observation_id}</h2></div>
                      <span className="kind-label">{humanize(selectedObservation.kind)}</span>
                    </div>
                    {selectedObservation.kind === 'image_frame' && (
                      <div className="image-preview">
                        {imageUrl ? <img src={imageUrl} alt={`Image observation ${selectedObservation.observation_id}`} /> : <p role={imageError ? 'alert' : 'status'}>{imageError || 'Verifying source image…'}</p>}
                      </div>
                    )}
                    <div className="metadata-block">
                      <h3>Record metadata</h3>
                      <MetadataView record={selectedObservation.record} />
                    </div>
                    {selectedObservation.payload && (
                      <div className="hash-line"><span>Payload SHA-256</span><code>{selectedObservation.payload.sha256}</code></div>
                    )}
                    {selectedObservation.kind === 'image_frame' && (
                      <button className="button button-primary process-button" type="button" onClick={processSelectedImage} disabled={Boolean(busyAction)}>
                        {busyAction === 'process' ? 'Verifying & decoding…' : 'Decode image and save result'}
                      </button>
                    )}
                  </>
                ) : (
                  <EmptyState title="Select an observation" text="Choose a row to inspect its metadata and available payload." />
                )}
              </section>
            </div>
          )}

          {section === 'quality' && selectedDatasetId && (
            <section className="panel quality-panel">
              <div className="panel-heading">
                <div><p className="eyebrow">DATASET PREFLIGHT</p><h2>Quality & readiness</h2></div>
                {quality && <span className={statusClass(quality.overall_status)}>{humanize(quality.overall_status)}</span>}
              </div>
              <div className="quality-controls">
                <label htmlFor="quality-profile">Readiness profile</label>
                <select id="quality-profile" value={profile} onChange={(event) => setProfile(event.target.value as QualityProfile)} disabled={Boolean(busyAction)}>
                  <option value="general_inspection">General dataset inspection</option>
                  <option value="image_sequence">Image-sequence processing</option>
                  <option value="image_imu_synchronization">Image + IMU synchronization</option>
                  <option value="pose_trajectory_analysis">Pose / trajectory analysis</option>
                </select>
                <button className="button button-primary" type="button" onClick={assessQuality} disabled={Boolean(busyAction)}>
                  {busyAction === 'quality' ? 'Assessing…' : 'Run quality assessment'}
                </button>
              </div>
              {!quality ? (
                <EmptyState title="Assessment not run" text="Choose a profile and run checks. Unavailable information will remain NOT_EVALUATED." />
              ) : (
                <>
                  <div className="readiness-box">
                    <div><span className="eyebrow">PROFILE READINESS</span><strong className={statusClass(quality.readiness.status)}>{humanize(quality.readiness.status)}</strong></div>
                    <ul>
                      {quality.readiness.requirements.map((requirement) => (
                        <li key={requirement.code}>
                          <span className={statusClass(requirement.status)}>{humanize(requirement.status)}</span>
                          <span><strong>{humanize(requirement.code)}</strong><small>{requirement.description}</small></span>
                          <em>{requirement.required ? 'Required' : 'Optional'}</em>
                        </li>
                      ))}
                    </ul>
                  </div>
                  <div className="check-list">
                    <h3>Assessment checks <span>{quality.checks.length}</span></h3>
                    {quality.checks.map((check) => (
                      <article key={`${check.category}:${check.code}`} className="check-row">
                        <span className={statusClass(check.status)}>{humanize(check.status)}</span>
                        <div><strong>{humanize(check.code)}</strong><p>{check.description}</p></div>
                        <code>{check.category}</code>
                      </article>
                    ))}
                  </div>
                  {qualityHistory.length > 1 && (
                    <div className="history-list">
                      <h3>Saved assessments <span>{qualityHistory.length}</span></h3>
                      {qualityHistory.slice(0, -1).reverse().map((entry) => (
                        <div className="history-row" key={entry.report_id}>
                          <span>{new Date(entry.created_at).toLocaleString()}</span>
                          <strong>{humanize(entry.profile)}</strong>
                          <span className={statusClass(entry.report.overall_status)}>{humanize(entry.report.overall_status)}</span>
                        </div>
                      ))}
                    </div>
                  )}
                  <p className="subtle quality-note">Integrity and metadata checks do not establish reconstruction or algorithmic quality.</p>
                </>
              )}
            </section>
          )}

          {section === 'processing' && selectedDatasetId && (
            <section className="panel processing-panel">
              <div className="panel-heading">
                <div><p className="eyebrow">REPRODUCIBLE METADATA</p><h2>Image processing runs</h2></div>
                <span className="count-badge">{runs.length} saved</span>
              </div>
              <p className="panel-copy">Runs verify source hashes, decode supported still images with Pillow, and persist result metadata separately from original dataset payloads.</p>
              <div className="quality-controls">
                <button className="button button-primary" type="button" onClick={runReconstruction} disabled={Boolean(busyAction)}>
                  {busyAction === 'reconstruction' ? 'Running reconstruction…' : 'Run reconstruction'}
                </button>
              </div>
              {reconstructionRuns.length > 0 && (
                <div className="history-list">
                  <h3>Reconstruction history <span>{reconstructionRuns.length}</span></h3>
                  {reconstructionRuns.slice().reverse().map((run) => (
                    <div
                      className="history-row reconstruction-history-row"
                      data-reconstruction-status={run.result.status}
                      key={run.run_id}
                    >
                      <div>
                        <strong className={statusClass(run.result.status)} role="status">
                          {humanize(run.result.status)}
                        </strong>
                        <span>{run.algorithm_id} · {new Date(run.created_at).toLocaleString()}</span>
                      </div>
                      <span className="reconstruction-summary">
                        {run.result.status === 'succeeded'
                          ? `${run.result.points.length} accepted points · ${run.result.artifacts.length} saved artifacts`
                          : run.result.status === 'running'
                            ? 'Reconstruction is running'
                            : run.result.status === 'pending'
                              ? 'Reconstruction is pending'
                              : 'No accepted reconstruction or downloadable artifacts'}
                      </span>
                      {run.result.status === 'succeeded' && run.result.artifacts.map((artifact) => (
                        <a
                          className="button button-secondary reconstruction-artifact-link"
                          key={artifact.sha256}
                          href={`/api/datasets/${encodeURIComponent(selectedDatasetId)}/reconstruction/runs/${encodeURIComponent(run.run_id)}/artifacts/${encodeURIComponent(artifact.sha256)}`}
                          download={artifact.kind === 'sparse_point_cloud' ? 'point-cloud.ply' : 'manifest.json'}
                        >
                          Download {artifact.kind === 'sparse_point_cloud' ? 'PLY' : 'manifest'}
                        </a>
                      ))}
                      {run.result.quality && (
                        <div className="hash-line reconstruction-diagnostics">
                          <span>{run.result.quality.first_feature_count} / {run.result.quality.second_feature_count} features · {run.result.quality.candidate_correspondence_count} candidates · {run.result.quality.geometric_inlier_count} geometric inliers</span>
                          {run.result.status === 'succeeded' && (
                            <span>{run.result.quality.triangulated_point_count} triangulated points · unknown relative scale</span>
                          )}
                          <dl className="geometry-diagnostics">
                            <div>
                              <dt>Essential-matrix inliers</dt>
                              <dd>{run.result.quality.essential_matrix_inlier_count ?? 'Not recorded'}</dd>
                            </div>
                            <div>
                              <dt>Pose support</dt>
                              <dd>{formatPercentage(run.result.quality.pose_support_ratio)}</dd>
                            </div>
                            <div>
                              <dt>Positive-depth support</dt>
                              <dd>{formatPercentage(run.result.quality.positive_depth_support_ratio)}</dd>
                            </div>
                            <div>
                              <dt>First image inlier coverage</dt>
                              <dd>{formatSpatialCoverage(
                                run.result.quality.first_inlier_spatial_bin_count,
                                run.result.quality.first_inlier_hull_area_ratio,
                              )}</dd>
                            </div>
                            <div>
                              <dt>Second image inlier coverage</dt>
                              <dd>{formatSpatialCoverage(
                                run.result.quality.second_inlier_spatial_bin_count,
                                run.result.quality.second_inlier_hull_area_ratio,
                              )}</dd>
                            </div>
                            <div>
                              <dt>Parallax / reprojection</dt>
                              <dd>{run.result.quality.median_parallax_degrees?.toFixed(2) ?? 'Not recorded'}° / {run.result.quality.median_reprojection_error_px?.toFixed(2) ?? 'Not recorded'} px</dd>
                            </div>
                          </dl>
                        </div>
                      )}
                      {run.result.issues.map((issue) => (
                        <p className="inline-error reconstruction-issue" role="alert" key={`${issue.reason}:${issue.message}`}>
                          {humanize(issue.reason)}: {issue.message}
                        </p>
                      ))}
                    </div>
                  ))}
                </div>
              )}
              {runs.length === 0 ? (
                <EmptyState title="No processing runs yet" text="Select a verified image observation and run the decoder to save a result." />
              ) : (
                <div className="run-list">
                  {runs.map((run) => (
                    <article key={run.run_id} className="run-card">
                      <div className="run-heading">
                        <div><span className="eyebrow">OBSERVATION</span><h3>{run.observation_id}</h3></div>
                        <span className={statusClass(run.result.status)}>{humanize(run.result.status)}</span>
                      </div>
                      <p className="subtle">{new Date(run.created_at).toLocaleString()} · run {run.run_id.slice(0, 10)}</p>
                      <div className="hash-line"><span>Source hash</span><code>{run.source_payload_sha256}</code></div>
                      {run.result.derived_outputs.map((output) => (
                        <div className="derived-output" key={output.sha256}>
                          <strong>{output.width} × {output.height} {output.pixel_format}</strong>
                          <span>{output.source_format.toUpperCase()} · {formatBytes(output.size_bytes)} decoded bytes</span>
                          <code>Derived pixel SHA-256: {output.sha256}</code>
                          <span>Decoder: {run.result.decoder_name} {run.result.decoder_version}</span>
                        </div>
                      ))}
                      {run.result.errors.map((item) => <p className="inline-error" key={item.code}>{item.code}: {item.message}</p>)}
                    </article>
                  ))}
                </div>
              )}
            </section>
          )}

          <footer className="page-footer">
            <span>Source payloads remain immutable</span>
            <span>·</span>
            <span>Offline-first · no drone connection required</span>
          </footer>
        </div>
      </main>
    </div>
  )
}

function Metric({ label, value }: { label: string; value: string }) {
  return <div className="metric"><span>{label}</span><strong>{value}</strong></div>
}

function EmptyState({ title, text }: { title: string; text: string }) {
  return <div className="empty-state"><span className="empty-state-mark" aria-hidden="true" /><h3>{title}</h3><p>{text}</p></div>
}

function MetadataView({ record }: { record: Record<string, unknown> }) {
  const timestamp = record.capture_timestamp as
    | { source_timestamp?: { value_ns?: string; clock_domain?: string; clock_id?: string; semantics?: string } }
    | undefined
  const dimensions = record.resolution as { width?: number; height?: number } | undefined
  const fields: Array<[string, string]> = []
  if (timestamp?.source_timestamp) {
    const value = timestamp.source_timestamp
    fields.push(['Timestamp', `${value.value_ns ?? 'unknown'} ns`])
    fields.push(['Clock domain', value.clock_domain ?? 'unknown'])
    fields.push(['Clock ID', value.clock_id ?? 'unknown'])
    fields.push(['Timestamp meaning', value.semantics ?? 'unknown'])
  }
  if (dimensions) fields.push(['Resolution', `${dimensions.width ?? '?'} × ${dimensions.height ?? '?'}`])
  for (const [key, value] of Object.entries(record)) {
    if (key === 'capture_timestamp' || key === 'resolution') continue
    fields.push([humanize(key), typeof value === 'string' ? value : JSON.stringify(value)])
  }
  return (
    <dl className="metadata-grid">
      {fields.map(([label, value]) => <div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}
    </dl>
  )
}
