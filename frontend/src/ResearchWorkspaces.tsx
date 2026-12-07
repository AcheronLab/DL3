import { FormEvent, useEffect, useMemo, useState } from 'react'
import {
  AggregateRecord,
  AdapterCapability,
  ApiError,
  ApiPage,
  apiGet,
  apiPost,
  ApiObservation,
  Capabilities,
  DatasetRecord,
  DefinitionEnvelope,
  EvaluationPose,
  EvaluationReport,
  ImportRecord,
  MetricCapability,
  PlanRecord,
  ReconstructionRecord,
  TrialRecord,
} from './researchApi'

type WorkspaceMode = 'evaluation' | 'benchmark'
type BenchmarkTab = 'definitions' | 'planning' | 'trials' | 'aggregates'

type Props = { mode: WorkspaceMode }

const ERROR_STATUS = new Set(['invalid_input', 'insufficient_data', 'failed', 'not_supported', 'partial'])

function display(value: unknown): string {
  if (value === null || value === undefined || value === '') return 'Not recorded'
  if (typeof value === 'string') return value.replace(/_/g, ' ')
  return String(value)
}

function Status({ value }: { value: string | null | undefined }) {
  const status = value ?? 'not_recorded'
  return <span className={`status status-${status.toLowerCase().replace(/_/g, '-')}`}>{display(status)}</span>
}

function Alert({ error, notice }: { error: string; notice: string }) {
  return <>
    {error && <div className="alert alert-error" role="alert">{error}</div>}
    {notice && <div className="alert alert-success" role="status">{notice}</div>}
  </>
}

function useDatasets() {
  const [datasets, setDatasets] = useState<DatasetRecord[]>([])
  const [datasetId, setDatasetId] = useState('')
  const [imports, setImports] = useState<ImportRecord[]>([])
  const [importId, setImportId] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  useEffect(() => {
    let active = true
    setLoading(true)
    apiGet<DatasetRecord[]>('/api/datasets')
      .then((items) => {
        if (!active) return
        setDatasets(items)
        setDatasetId((current) => current && items.some((item) => item.dataset_id === current) ? current : items[0]?.dataset_id ?? '')
      })
      .catch((cause: unknown) => active && setError(cause instanceof Error ? cause.message : 'Could not load datasets.'))
      .finally(() => active && setLoading(false))
    return () => { active = false }
  }, [])

  useEffect(() => {
    if (!datasetId) {
      setImports([])
      setImportId('')
      return
    }
    let active = true
    setLoading(true)
    apiGet<ApiPage<ImportRecord>>(`/api/datasets/${encodeURIComponent(datasetId)}/imports?limit=100&offset=0`)
      .then((page) => {
        if (!active) return
        setImports(page.items)
        setImportId((current) => current && page.items.some((item) => item.import_id === current) ? current : page.items.length === 1 ? page.items[0].import_id : '')
      })
      .catch((cause: unknown) => active && setError(cause instanceof Error ? cause.message : 'Could not load dataset revisions.'))
      .finally(() => active && setLoading(false))
    return () => { active = false }
  }, [datasetId])

  return { datasets, datasetId, setDatasetId, imports, importId, setImportId, loading, error }
}

function DatasetRevisionControls({
  datasets, datasetId, setDatasetId, imports, importId, setImportId,
}: {
  datasets: DatasetRecord[]
  datasetId: string
  setDatasetId: (id: string) => void
  imports: ImportRecord[]
  importId: string
  setImportId: (id: string) => void
}) {
  return <div className="research-controls">
    <label>Dataset
      <select aria-label="Research dataset" value={datasetId} onChange={(event) => setDatasetId(event.target.value)}>
        <option value="">Select a dataset</option>
        {datasets.map((dataset) => <option key={dataset.dataset_id} value={dataset.dataset_id}>{dataset.name} · {dataset.dataset_id}</option>)}
      </select>
    </label>
    <label>Exact import revision
      <select aria-label="Exact import revision" value={importId} onChange={(event) => setImportId(event.target.value)} disabled={!imports.length}>
        <option value="">Select an import</option>
        {imports.map((item) => <option key={item.import_id} value={item.import_id}>{item.import_id.slice(0, 12)} · {item.observation_count} observations · {new Date(item.created_at).toLocaleString()}</option>)}
      </select>
    </label>
  </div>
}

function parsePoseText(value: string): EvaluationPose[] {
  const parsed: unknown = JSON.parse(value)
  if (!Array.isArray(parsed)) throw new Error('Pose inputs must be a JSON array.')
  return parsed as EvaluationPose[]
}

export function EvaluationWorkspace() {
  const source = useDatasets()
  const { datasets, datasetId, setDatasetId, imports, importId, setImportId } = source
  const [runs, setRuns] = useState<ReconstructionRecord[]>([])
  const [runId, setRunId] = useState('')
  const [capabilities, setCapabilities] = useState<Capabilities | null>(null)
  const [metricIds, setMetricIds] = useState<string[]>(['ate'])
  const [coordinateFrame, setCoordinateFrame] = useState('world_enu')
  const [poseDirection, setPoseDirection] = useState('cam2w')
  const [translationUnit, setTranslationUnit] = useState('meter')
  const [scaleStatus, setScaleStatus] = useState('metric')
  const [alignment, setAlignment] = useState('se3')
  const [exactCoverage, setExactCoverage] = useState(true)
  const [predictionJson, setPredictionJson] = useState('')
  const [groundTruthJson, setGroundTruthJson] = useState('')
  const [report, setReport] = useState<EvaluationReport | null>(null)
  const [history, setHistory] = useState<EvaluationReport[]>([])
  const [selectedHistoryId, setSelectedHistoryId] = useState('')
  const [validation, setValidation] = useState<Record<string, unknown> | null>(null)
  const [busy, setBusy] = useState('')
  const [error, setError] = useState(source.error)
  const [notice, setNotice] = useState('')

  useEffect(() => {
    apiGet<Capabilities>('/api/benchmarks/capabilities').then(setCapabilities).catch((cause: unknown) => setError(cause instanceof Error ? cause.message : 'Could not load metric capabilities.'))
  }, [])

  useEffect(() => {
    if (!datasetId || !importId) { setRuns([]); setRunId(''); return }
    let active = true
    setBusy('loading')
    apiGet<ReconstructionRecord[]>(`/api/datasets/${encodeURIComponent(datasetId)}/reconstruction/runs`)
      .then((items) => {
        if (!active) return
        const exact = items.filter((item) => item.result.selection?.import_id === importId)
        setRuns(exact)
        setRunId((current) => current && exact.some((item) => item.run_id === current) ? current : exact.find((item) => item.result.status === 'succeeded')?.run_id ?? '')
      })
      .catch((cause: unknown) => active && setError(cause instanceof Error ? cause.message : 'Could not load reconstruction history.'))
      .finally(() => active && setBusy(''))
    return () => { active = false }
  }, [datasetId, importId])

  useEffect(() => {
    if (!datasetId) { setHistory([]); return }
    let active = true
    apiGet<ApiPage<EvaluationReport>>(`/api/evaluations?dataset_id=${encodeURIComponent(datasetId)}&limit=100&offset=0`)
      .then((page) => active && setHistory(page.items))
      .catch((cause: unknown) => active && setError(cause instanceof Error ? cause.message : 'Could not load evaluation history.'))
    return () => { active = false }
  }, [datasetId, report?.evaluation_id])

  const availableMetrics = capabilities?.metrics ?? []
  const selectedRun = runs.find((item) => item.run_id === runId)
  const predictionFrameIds = selectedRun?.result.outputs?.camera_pose_observation_ids ?? selectedRun?.result.camera_poses?.map((pose) => pose.observation_id) ?? []
  const selectedImport = imports.find((item) => item.import_id === importId)
  const reconstructionMetadata = selectedRun?.result.metadata
  const outputCoordinateFrame = reconstructionMetadata?.coordinate?.kind === 'world'
    ? 'world_enu'
    : reconstructionMetadata?.coordinate?.kind === 'camera'
      ? 'camera_optical'
      : null
  const eligibleMetricIds = metricIds.filter((id) => {
    const metric = availableMetrics.find((item) => item.metric_id === id)
    return metric !== undefined && metricSupportedBySelectedRun(metric)
  })

  useEffect(() => {
    if (!reconstructionMetadata?.coordinate) return
    if (outputCoordinateFrame) setCoordinateFrame(outputCoordinateFrame)
    if (reconstructionMetadata.coordinate.pose_direction === 'camera_to_world') setPoseDirection('cam2w')
    if (reconstructionMetadata.coordinate.pose_direction === 'world_to_camera') setPoseDirection('world2cam')
    if (reconstructionMetadata.coordinate.unit === 'meter') setTranslationUnit('meter')
    if (reconstructionMetadata.coordinate.unit === 'relative_unknown') setTranslationUnit('relative_unknown')
    if (reconstructionMetadata.coordinate.unit === 'unitless') setTranslationUnit('unitless')
    setScaleStatus(reconstructionMetadata.scale_status)
  }, [runId, reconstructionMetadata, outputCoordinateFrame])

  function metricSupportedBySelectedRun(metric: MetricCapability): boolean {
    if (!reconstructionMetadata || !outputCoordinateFrame) return false
    const outputUnit = reconstructionMetadata.coordinate?.unit === 'meter'
      ? 'meter'
      : reconstructionMetadata.coordinate?.unit === 'relative_unknown'
        ? 'relative_unknown'
        : reconstructionMetadata.coordinate?.unit === 'unitless'
          ? 'unitless'
          : null
    return metric.scale_statuses.includes(reconstructionMetadata.scale_status)
      && metric.coordinate_frames.includes(outputCoordinateFrame)
      && metric.pose_directions.includes(poseDirection)
      && outputUnit === translationUnit
      && reconstructionMetadata.geometry_representations.includes('camera_trajectory')
  }

  function buildRequest(metricList: string[]) {
    if (!datasetId || !importId || !runId || !predictionFrameIds.length) throw new Error('Select a dataset revision and a successful reconstruction run with camera poses.')
    const predictionPoses = parsePoseText(predictionJson)
    const groundTruthPoses = parsePoseText(groundTruthJson)
    if (predictionPoses.length === 0 || groundTruthPoses.length === 0) throw new Error('Provide explicit prediction and ground-truth pose arrays.')
    return {
      request: {
        evaluation_id: `evaluation-${crypto.randomUUID()}`,
        dataset_id: datasetId,
        dataset_import_id: importId,
        reconstruction_run_id: runId,
        ground_truth: {
          ground_truth_id: `inline-${datasetId}`,
          dataset_id: datasetId,
          dataset_import_id: importId,
          frame_ids: groundTruthPoses.map((pose) => pose.frame_id),
          coordinate_frame: coordinateFrame,
          pose_direction: poseDirection,
          translation_unit: translationUnit,
          scale_status: scaleStatus,
        },
        prediction: {
          reconstruction_run_id: runId,
          dataset_id: datasetId,
          dataset_import_id: importId,
          frame_ids: predictionPoses.map((pose) => pose.frame_id),
          trajectory_source: 'inline_trajectory',
          coordinate_frame: coordinateFrame,
          pose_direction: poseDirection,
          translation_unit: translationUnit,
          scale_status: scaleStatus,
        },
        configuration: {
          require_exact_frame_coverage: exactCoverage,
          minimum_correspondence_count: Math.max(1, ...metricList.map((metric) => availableMetrics.find((item) => item.metric_id === metric)?.minimum_valid_samples ?? 1)),
        },
      },
      metric_ids: metricList,
      prediction_poses: predictionPoses,
      ground_truth_poses: groundTruthPoses,
      metric_configuration: Object.fromEntries(metricList.map((metric) => [metric, {
        ...(metric === 'ate' ? { alignment } : {}),
        ...(metric === 'rpe' ? { frame_interval: 'consecutive_correspondences' } : {}),
      }])),
    }
  }

  async function submitValidation(execute: boolean) {
    setError(''); setNotice(''); setBusy(execute ? 'execute' : 'validate')
    try {
      if (!metricIds.length) throw new Error('Select at least one supported metric.')
      if (!eligibleMetricIds.length) throw new Error('No selected metric supports the referenced reconstruction output semantics.')
      const body = buildRequest(eligibleMetricIds)
      const result = execute
        ? await apiPost<EvaluationReport>('/api/evaluations', body)
        : await apiPost<Record<string, unknown>>('/api/evaluations/validate', body)
      if (execute) { setReport(result as EvaluationReport); setSelectedHistoryId((result as EvaluationReport).evaluation_id); setNotice(`Saved evaluation ${(result as EvaluationReport).evaluation_id}.`) }
      else { setValidation(result); setNotice('Backend validation completed; no report was persisted.') }
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Evaluation request failed.')
    } finally { setBusy('') }
  }

  async function openHistorical(evaluationId: string) {
    setSelectedHistoryId(evaluationId); setError(''); setBusy('history')
    try { setReport(await apiGet<EvaluationReport>(`/api/evaluations/${encodeURIComponent(evaluationId)}`)) }
    catch (cause) { setError(cause instanceof Error ? cause.message : 'Could not retrieve evaluation.') }
    finally { setBusy('') }
  }

  function toggleMetric(metricId: string) {
    setMetricIds((current) => current.includes(metricId) ? current.filter((value) => value !== metricId) : [...current, metricId])
  }

  return <div className="research-workspace">
    <div className="page-heading">
      <div><p className="eyebrow">SCIENTIFIC EVALUATION</p><h1>Evaluation workspace</h1><p className="lede">Validate explicit trajectories, run registered metrics, and inspect immutable reports.</p></div>
      {selectedImport && <span className="dataset-state">Revision {selectedImport.import_id.slice(0, 12)}</span>}
    </div>
    <Alert error={error} notice={notice} />
    {source.loading || busy === 'loading' ? <div className="loading-line" role="status">Loading evaluation references…</div> : null}
    <DatasetRevisionControls {...source} />
    <div className="research-layout">
      <section className="panel research-panel">
        <div className="panel-heading"><div><p className="eyebrow">INPUT REFERENCES</p><h2>Evaluation request</h2></div><Status value={validation?.validation && typeof validation.validation === 'object' ? (validation.validation as { status?: string }).status : null} /></div>
        <label>Successful reconstruction run
          <select aria-label="Prediction reconstruction run" value={runId} onChange={(event) => setRunId(event.target.value)} disabled={!runs.length}>
            <option value="">Select a run</option>
            {runs.map((run) => <option key={run.run_id} value={run.run_id}>{run.run_id.slice(0, 12)} · {run.algorithm_id} · {run.result.status}</option>)}
          </select>
        </label>
        {selectedRun?.result.metadata && <div className="capability-summary"><strong>Reconstruction output semantics</strong><p>{selectedRun.result.metadata.geometry_representations.map(display).join(', ') || 'Geometry unavailable'} · {display(selectedRun.result.metadata.scale_status)} scale · {display(selectedRun.result.metadata.coordinate?.kind)} coordinates{selectedRun.result.metadata.coordinate?.pose_direction ? ` · ${display(selectedRun.result.metadata.coordinate.pose_direction)}` : ''}{selectedRun.result.metadata.coordinate?.unit ? ` · ${display(selectedRun.result.metadata.coordinate.unit)}` : ''}</p>{!outputCoordinateFrame && <p className="inline-error">This output uses local reconstruction coordinates, which have no direct evaluation frame mapping. No transform is inferred.</p>}</div>}
        <div className="scientific-fields">
          <label>Coordinate frame<select value={coordinateFrame} onChange={(event) => setCoordinateFrame(event.target.value)}><option value="world_enu">World ENU</option><option value="camera_optical">Camera optical</option><option value="drone_body_flu">Drone body FLU</option></select></label>
          <label>Pose direction<select value={poseDirection} onChange={(event) => setPoseDirection(event.target.value)}><option value="cam2w">Camera to world</option><option value="world2cam">World to camera</option></select></label>
          <label>Translation unit<select value={translationUnit} onChange={(event) => setTranslationUnit(event.target.value)}><option value="meter">Meter</option><option value="relative_unknown">Relative unknown</option><option value="unitless">Unitless</option></select></label>
          <label>Scale semantics<select value={scaleStatus} onChange={(event) => setScaleStatus(event.target.value)}><option value="metric">Metric</option><option value="relative">Relative</option><option value="unknown">Unknown</option><option value="estimated">Estimated</option><option value="externally_calibrated">Externally calibrated</option></select></label>
        </div>
        <label>Prediction pose samples · inline trajectory JSON<textarea aria-label="Prediction pose samples" rows={8} value={predictionJson} onChange={(event) => setPredictionJson(event.target.value)} placeholder="[]" spellCheck={false} /></label>
        <label>Ground-truth pose samples · explicit input JSON<textarea aria-label="Ground truth pose samples" rows={8} value={groundTruthJson} onChange={(event) => setGroundTruthJson(event.target.value)} placeholder="[]" spellCheck={false} /></label>
        <p className="panel-copy">Pose matrices and source identities are caller-provided. No artifact decoding, transform inversion, scale inference, or ground-truth discovery is performed.</p>
        <fieldset className="metric-options"><legend>Registered metrics</legend>
          {availableMetrics.map((metric) => { const eligible = metricSupportedBySelectedRun(metric); return <label key={metric.metric_id} title={eligible ? undefined : 'Unsupported by selected reconstruction semantics'}><input type="checkbox" checked={eligible && metricIds.includes(metric.metric_id)} disabled={!eligible} onChange={() => toggleMetric(metric.metric_id)} />{metric.name} <small>{eligible ? `${metric.version} · min ${metric.minimum_valid_samples}` : 'not eligible for this output'}</small></label> })}
          {availableMetrics.length === 0 && <p>No metrics are registered by this backend.</p>}
        </fieldset>
        {metricIds.includes('ate') && <label>ATE alignment<select value={alignment} onChange={(event) => setAlignment(event.target.value)}><option value="se3">SE(3)</option><option value="sim3">Sim(3)</option></select></label>}
        <label className="checkbox-row"><input type="checkbox" checked={exactCoverage} onChange={(event) => setExactCoverage(event.target.checked)} /> Require exact frame coverage</label>
        <div className="action-row">
          <button className="button button-secondary" type="button" disabled={Boolean(busy) || !runId || !importId || !eligibleMetricIds.length} onClick={() => void submitValidation(false)}>{busy === 'validate' ? 'Validating…' : 'Validate inputs'}</button>
          <button className="button button-primary" type="button" disabled={Boolean(busy) || !runId || !importId || !eligibleMetricIds.length} onClick={() => void submitValidation(true)}>{busy === 'execute' ? 'Executing synchronously…' : 'Run evaluation'}</button>
        </div>
      </section>
      <section className="panel research-panel">
        <div className="panel-heading"><div><p className="eyebrow">REPORT & HISTORY</p><h2>{report ? report.evaluation_id : 'Evaluation report'}</h2></div>{report && <Status value={report.status} />}</div>
        {!report ? <div className="empty-state"><h3>No report selected</h3><p>Validate inputs or run an evaluation. Historical reports appear below.</p></div> : <EvaluationReportView report={report} />}
        <div className="history-list">
          <h3>Evaluation history <span>{history.length}</span></h3>
          {history.length === 0 ? <p className="subtle">No saved evaluations for this dataset.</p> : history.map((item) => <button className={selectedHistoryId === item.evaluation_id ? 'history-button active' : 'history-button'} key={item.evaluation_id} type="button" onClick={() => void openHistorical(item.evaluation_id)}><span>{item.evaluation_id}</span><Status value={item.status} /></button>)}
        </div>
      </section>
    </div>
  </div>
}

function EvaluationReportView({ report }: { report: EvaluationReport }) {
  const correspondence = report.validation.correspondence
  return <div className="report-detail">
    <dl className="metadata-grid">
      <div><dt>Dataset import</dt><dd>{report.request.dataset_import_id ?? 'Not recorded'}</dd></div>
      <div><dt>Reconstruction run</dt><dd>{report.request.reconstruction_run_id}</dd></div>
      <div><dt>Coordinate frame</dt><dd>{display(report.request.prediction.coordinate_frame)}</dd></div>
      <div><dt>Pose direction</dt><dd>{display(report.request.prediction.pose_direction)}</dd></div>
      <div><dt>Translation unit</dt><dd>{display(report.request.prediction.translation_unit)}</dd></div>
      <div><dt>Scale semantics</dt><dd>{display(report.request.prediction.scale_status)}</dd></div>
      <div><dt>Input snapshot SHA-256</dt><dd>{report.input_snapshot?.sha256 ?? 'Unavailable'}</dd></div>
    </dl>
    {correspondence && <section><h3>Frame correspondence</h3><p className="subtle">{correspondence.correspondences.length} matched · {correspondence.missing_prediction_frames.length + correspondence.missing_ground_truth_frames.length} missing · {correspondence.unmatched_prediction_frames.length + correspondence.unmatched_ground_truth_frames.length} unmatched</p><div className="diagnostic-columns">{(['missing_prediction_frames', 'missing_ground_truth_frames', 'unmatched_prediction_frames', 'unmatched_ground_truth_frames', 'duplicate_prediction_frame_ids', 'duplicate_ground_truth_frame_ids'] as const).map((field) => <div key={field}><strong>{display(field)}</strong><p>{correspondence[field].length ? correspondence[field].join(', ') : 'None'}</p></div>)}</div></section>}
    <section><h3>Metric outcomes</h3>{report.metric_report.results.map((result) => <article className="metric-result" key={`${result.metric_id}:${result.metric_version}`}><div className="panel-heading"><strong>{result.metric_name} · {result.metric_version}</strong><Status value={result.status} /></div><p className="subtle">{result.valid_sample_count} valid · {result.rejected_sample_count} rejected samples</p>{Object.entries(result.numeric_result).length ? <dl className="metric-values">{Object.entries(result.numeric_result).map(([name, value]) => <div key={name}><dt>{name.replace(/_/g, ' ')}</dt><dd>{Number.isFinite(value) ? value.toPrecision(6) : 'Not recorded'} <span>{result.output_unit ?? 'unit unavailable'}</span></dd></div>)}</dl> : <p className="subtle">No numeric value reported.</p>}{result.diagnostics.map((diagnostic) => <p className="inline-error" key={diagnostic.code}>{diagnostic.code}: {diagnostic.message}</p>)}</article>)}</section>
    {report.validation.issues.length > 0 && <section><h3>Validation issues</h3>{report.validation.issues.map((issue, index) => <p className="inline-error" key={`${issue.reason}:${index}`}>{issue.reason}: {issue.message}{issue.frame_id ? ` · ${issue.frame_id}` : ''}</p>)}</section>}
    {report.warnings.map((warning, index) => <p className="subtle" key={`${warning.code}:${index}`}>{warning.code}: {warning.message}</p>)}
    <details><summary>Full report provenance</summary><pre className="json-view">{JSON.stringify(report.provenance, null, 2)}</pre></details>
  </div>
}

export function BenchmarkWorkspace() {
  const source = useDatasets()
  const { datasets, datasetId, setDatasetId, imports, importId, setImportId } = source
  const [capabilities, setCapabilities] = useState<Capabilities | null>(null)
  const [definitions, setDefinitions] = useState<DefinitionEnvelope[]>([])
  const [plans, setPlans] = useState<PlanRecord[]>([])
  const [trials, setTrials] = useState<TrialRecord[]>([])
  const [aggregates, setAggregates] = useState<AggregateRecord[]>([])
  const [selectedDefinitionId, setSelectedDefinitionId] = useState('')
  const [experimentsByPlan, setExperimentsByPlan] = useState<Record<string, Record<string, unknown>>>(() => {
    try {
      const saved = localStorage.getItem('drone3d.benchmark-plan-experiments')
      return saved ? JSON.parse(saved) as Record<string, Record<string, unknown>> : {}
    } catch { return {} }
  })
  const [selectedPlanId, setSelectedPlanId] = useState('')
  const [selectedTrialId, setSelectedTrialId] = useState('')
  const [selectedAggregateId, setSelectedAggregateId] = useState('')
  const [observations, setObservations] = useState<ApiObservation[]>([])
  const [selectedImages, setSelectedImages] = useState<string[]>([])
  const [calibrationId, setCalibrationId] = useState('')
  const [tab, setTab] = useState<BenchmarkTab>('definitions')
  const [benchmarkId, setBenchmarkId] = useState('local-benchmark')
  const [version, setVersion] = useState('1.0.0')
  const [benchmarkName, setBenchmarkName] = useState('Local reconstruction evaluation')
  const [selectedAdapterId, setSelectedAdapterId] = useState('')
  const [selectedMetricId, setSelectedMetricId] = useState('ate')
  const [modelName, setModelName] = useState('')
  const [modelVersion, setModelVersion] = useState('')
  const [checkpointSha, setCheckpointSha] = useState('')
  const [definitionDigest, setDefinitionDigest] = useState('')
  const [planDetail, setPlanDetail] = useState<PlanRecord | null>(null)
  const [aggregateDetail, setAggregateDetail] = useState<AggregateRecord | null>(null)
  const [verification, setVerification] = useState('')
  const [busy, setBusy] = useState('')
  const [error, setError] = useState(source.error)
  const [notice, setNotice] = useState('')

  const selectedDefinition = definitions.find((item) => item.reference.definition_sha256 === selectedDefinitionId)
  const selectedPlan = plans.find((item) => item.plan_sha256 === selectedPlanId)
  const selectedTrial = trials.find((item) => item.trial_id === selectedTrialId)
  const selectedAggregate = aggregates.find((item) => item.aggregation_id === selectedAggregateId)
  const selectedAdapter = capabilities?.adapters.find((item) => item.adapter_id === selectedAdapterId)
  const selectedMetric = capabilities?.metrics.find((item) => item.metric_id === selectedMetricId)
  const dataset = datasets.find((item) => item.dataset_id === datasetId)

  async function refreshDefinitions() {
    const page = await apiGet<ApiPage<DefinitionEnvelope>>('/api/benchmarks/definitions?limit=100&offset=0')
    setDefinitions(page.items)
  }

  async function refreshPlans(experimentId?: string) {
    const suffix = experimentId ? `?experiment_id=${encodeURIComponent(experimentId)}&limit=100&offset=0` : '?limit=100&offset=0'
    const page = await apiGet<ApiPage<PlanRecord>>(`/api/benchmarks/plans${suffix}`)
    setPlans(page.items)
  }

  async function refreshTrials(experimentId?: string) {
    const suffix = experimentId ? `?experiment_id=${encodeURIComponent(experimentId)}&limit=100&offset=0` : '?limit=100&offset=0'
    const page = await apiGet<ApiPage<TrialRecord>>(`/api/benchmarks/trials${suffix}`)
    setTrials(page.items)
  }

  useEffect(() => {
    Promise.all([
      apiGet<Capabilities>('/api/benchmarks/capabilities'),
      apiGet<ApiPage<DefinitionEnvelope>>('/api/benchmarks/definitions?limit=100&offset=0'),
      apiGet<ApiPage<PlanRecord>>('/api/benchmarks/plans?limit=100&offset=0'),
      apiGet<ApiPage<TrialRecord>>('/api/benchmarks/trials?limit=100&offset=0'),
    ]).then(([nextCapabilities, definitionPage, planPage, trialPage]) => {
      setCapabilities(nextCapabilities)
      setDefinitions(definitionPage.items)
      setPlans(planPage.items)
      setTrials(trialPage.items)
      if (!selectedAdapterId && nextCapabilities.adapters.length) setSelectedAdapterId(nextCapabilities.adapters[0].adapter_id)
      if (nextCapabilities.metrics.length && !nextCapabilities.metrics.some((item) => item.metric_id === selectedMetricId)) setSelectedMetricId(nextCapabilities.metrics[0].metric_id)
    }).catch((cause: unknown) => setError(cause instanceof Error ? cause.message : 'Could not load benchmark workspace.'))
  }, [])

  useEffect(() => {
    if (!datasetId || !importId) { setObservations([]); setSelectedImages([]); setCalibrationId(''); return }
    let active = true
    const query = `/api/datasets/${encodeURIComponent(datasetId)}/observations?import_id=${encodeURIComponent(importId)}&limit=500&offset=0`
    apiGet<ApiPage<ApiObservation>>(query).then((page) => {
      if (!active) return
      setObservations(page.items)
      const images = page.items.filter((item) => item.kind === 'image_frame').map((item) => item.observation_id)
      setSelectedImages((current) => current.filter((item) => images.includes(item)).length ? current.filter((item) => images.includes(item)) : images.slice(0, Math.max(2, selectedAdapter?.minimum_images ?? 2)))
      const calibration = page.items.find((item) => item.kind === 'camera_calibration')?.observation_id ?? ''
      setCalibrationId(calibration)
    }).catch((cause: unknown) => setError(cause instanceof Error ? cause.message : 'Could not load revision observations.'))
    return () => { active = false }
  }, [datasetId, importId, selectedAdapter?.minimum_images])

  useEffect(() => {
    if (!selectedPlan) { setAggregates([]); return }
    apiGet<ApiPage<AggregateRecord>>(`/api/benchmarks/experiments/${encodeURIComponent(selectedPlan.experiment_id)}/aggregates?limit=100&offset=0`)
      .then((page) => setAggregates(page.items))
      .catch((cause: unknown) => setError(cause instanceof Error ? cause.message : 'Could not load aggregate history.'))
  }, [selectedPlan?.experiment_id, aggregateDetail?.aggregation_id])

  function factsForModel(identity: { algorithm: string; algorithmVersion: string; model: string; modelVersion: string; checkpoint: string }, selectedImportId: string, schemaVersion: string) {
    const available: Array<[string, string | null]> = [
      ['dataset_schema_version', schemaVersion], ['dataset_import_id', selectedImportId],
      ['adapter_version', selectedAdapter?.version ?? null], ['algorithm_version', identity.algorithmVersion || null],
      ['model_name', identity.model || null], ['model_version', identity.modelVersion || null], ['checkpoint_sha256', identity.checkpoint || null],
    ]
    return available.map(([field, value]) => ({
      field,
      availability: value === null ? 'not_captured' : 'available',
      value,
      reason: value === null ? `${field.replace(/_/g, ' ')} is not available for this adapter variant.` : null,
    }))
  }

  function makeDefinition(): Record<string, unknown> {
    if (!dataset || !importId || !selectedAdapter || !selectedMetric) throw new Error('Select a dataset revision, available adapter, and metric.')
    if (!benchmarkId.trim() || !benchmarkName.trim()) throw new Error('Definition ID and name are required.')
    const geometry = selectedAdapter.geometry_representations[0]
    const artifact = selectedAdapter.artifact_kinds[0]
    if (!geometry || !artifact) throw new Error('Selected adapter has no declared geometry and artifact outputs.')
    const metricConfiguration = {
      alignment_mode: selectedMetric.metric_id === 'ate' ? 'se3' : 'none',
      frame_interval: selectedMetric.metric_id === 'rpe' ? 'consecutive_correspondences' : null,
      parameters: [],
    }
    return {
      benchmark_id: benchmarkId.trim(), version, name: benchmarkName.trim(),
      dataset_requirements: { selection_mode: 'explicit', dataset_ids: [datasetId], schema_versions: [dataset.schema_version], minimum_observation_count: selectedAdapter.minimum_images },
      adapter_requirements: { selection_mode: 'explicit', adapter_ids: [selectedAdapter.adapter_id], required_geometry_representations: [geometry], required_artifact_kinds: [artifact] },
      evaluation_configuration: { require_exact_frame_coverage: false, minimum_correspondence_count: selectedMetric.minimum_valid_samples },
      metrics: [{ metric_id: selectedMetric.metric_id, definition_version: selectedMetric.version, configuration: metricConfiguration, required: false }],
      provenance_requirements: ['dataset_import_id'],
      scientific_constraints: {
        required_scale_statuses: selectedMetric.scale_statuses.slice(0, 1),
        required_coordinate_frames: selectedMetric.coordinate_frames.slice(0, 1),
        required_pose_directions: selectedMetric.pose_directions.slice(0, 1),
      },
      acceptance_criteria: [],
    }
  }

  async function registerDefinition(event: FormEvent<HTMLFormElement>) {
    event.preventDefault(); setBusy('register'); setError(''); setNotice('')
    try {
      const response = await apiPost<{ reference: { definition_sha256: string }; definition_sha256: string }>('/api/benchmarks/definitions', makeDefinition())
      setDefinitionDigest(response.definition_sha256)
      await refreshDefinitions()
      setSelectedDefinitionId(response.definition_sha256)
      setNotice(`Registered immutable ${benchmarkId} ${version}.`)
    } catch (cause) { setError(cause instanceof Error ? cause.message : 'Definition registration failed.') }
    finally { setBusy('') }
  }

  async function inspectDefinition(digest: string) {
    setSelectedDefinitionId(digest); setError('')
    const item = definitions.find((entry) => entry.reference.definition_sha256 === digest)
    if (!item) return
    try {
      const response = await apiGet<DefinitionEnvelope>(`/api/benchmarks/definitions/${encodeURIComponent(item.reference.benchmark_id)}/${encodeURIComponent(item.reference.version)}`)
      setDefinitionDigest(response.definition_sha256)
    } catch (cause) { setError(cause instanceof Error ? cause.message : 'Definition retrieval failed.') }
  }

  async function createPlan(event: FormEvent<HTMLFormElement>) {
    event.preventDefault(); setBusy('plan'); setError(''); setNotice('')
    try {
      if (!dataset || !importId || !selectedAdapter || !selectedDefinition) throw new Error('Select a registered definition, dataset revision, and adapter.')
      const identity = { algorithm: selectedAdapter.adapter_id, algorithmVersion: selectedAdapter.version ?? '', model: modelName.trim(), modelVersion: modelVersion.trim(), checkpoint: checkpointSha.trim() }
      const variant = {
        variant_id: 'baseline',
        dataset: { dataset_id: datasetId, schema_version: dataset.schema_version, import_id: importId },
        adapter_id: selectedAdapter.adapter_id,
        adapter_version: selectedAdapter.version,
        model_identity: {
          algorithm_name: identity.algorithm,
          algorithm_version: identity.algorithmVersion || null,
          model_name: identity.model || null,
          model_version: identity.modelVersion || null,
          checkpoint_sha256: identity.checkpoint || null,
          effective_config: {},
        },
        provenance: { facts: factsForModel(identity, importId, dataset.schema_version) },
      }
      const experiment = {
        experiment_id: `experiment-${crypto.randomUUID()}`,
        benchmark_definition: selectedDefinition.reference,
        created_at: new Date().toISOString(),
        execution_intent: 'execute',
        status: 'planned',
        configuration_overrides: [],
        variants: [variant],
        trial_ids: [],
        provenance: { facts: [{ field: 'software_version', availability: 'available', value: '3.10B-frontend', reason: null }] },
      }
      const plan = await apiPost<PlanRecord>('/api/benchmarks/plans', experiment)
      const savedExperiments = { ...experimentsByPlan, [plan.plan_sha256]: experiment }
      setExperimentsByPlan(savedExperiments)
      localStorage.setItem('drone3d.benchmark-plan-experiments', JSON.stringify(savedExperiments))
      setPlanDetail(plan); setSelectedPlanId(plan.plan_sha256)
      await refreshPlans()
      setTab('planning')
      setNotice(`Persisted plan ${plan.plan_sha256.slice(0, 16)} · ${plan.status}.`)
    } catch (cause) { setError(cause instanceof Error ? cause.message : 'Plan creation failed.') }
    finally { setBusy('') }
  }

  async function openPlan(planSha: string) {
    setSelectedPlanId(planSha); setError(''); setBusy('plan-read')
    try { setPlanDetail(await apiGet<PlanRecord>(`/api/benchmarks/plans/${encodeURIComponent(planSha)}`)) }
    catch (cause) { setError(cause instanceof Error ? cause.message : 'Could not retrieve plan.') }
    finally { setBusy('') }
  }

  function toggleImage(id: string) {
    setSelectedImages((current) => current.includes(id) ? current.filter((value) => value !== id) : [...current, id])
  }

  async function materializeTrials() {
    if (!selectedPlan || !selectedAdapter) { setError('Select a persisted plan first.'); return }
    setBusy('materialize'); setError(''); setNotice('')
    try {
      const variants = selectedPlan.variants
      const selections = Object.fromEntries(variants.map((variant) => [variant.variant_id, {
        dataset_id: variant.resolved_dataset.dataset_id,
        import_id: variant.resolved_dataset.import_id,
        image_observation_ids: selectedImages,
        calibration_observation_id: variant.required_inputs.calibration_required ? calibrationId || null : null,
      }]))
      const experiment = experimentsByPlan[selectedPlan.plan_sha256]
      if (!experiment) throw new Error('The original experiment request is not available in this browser. Recreate the plan here before materializing its trials.')
      const response = await apiPost<{ items: TrialRecord[] }>('/api/benchmarks/trials', { experiment, plan_sha256: selectedPlan.plan_sha256, selections })
      setTrials((current) => [...response.items, ...current.filter((item) => !response.items.some((next) => next.trial_id === item.trial_id))])
      setSelectedTrialId(response.items[0]?.trial_id ?? '')
      setTab('trials')
      setNotice(`Materialized ${response.items.length} pending trial(s).`)
    } catch (cause) { setError(cause instanceof Error ? cause.message : 'Trial materialization failed.') }
    finally { setBusy('') }
  }

  async function executeTrial(trial: TrialRecord) {
    if (trial.status !== 'pending') return
    if (!window.confirm(`Execute trial ${trial.trial_id}? This is synchronous and will not be automatically retried.`)) return
    setBusy(`execute:${trial.trial_id}`); setError(''); setNotice('')
    try {
      const result = await apiPost<TrialRecord>(`/api/benchmarks/trials/${encodeURIComponent(trial.trial_id)}/execute`)
      setTrials((current) => current.map((item) => item.trial_id === result.trial_id ? result : item))
      setSelectedTrialId(result.trial_id)
      setNotice(`Trial completed with status ${result.status}.`)
    } catch (cause) { setError(cause instanceof Error ? cause.message : 'Trial execution failed.') }
    finally { setBusy('') }
  }

  async function createAggregate() {
    if (!selectedPlan) { setError('Select a persisted plan.'); return }
    setBusy('aggregate'); setError(''); setNotice('')
    try {
      const aggregate = await apiPost<AggregateRecord>('/api/benchmarks/aggregates', { plan_sha256: selectedPlan.plan_sha256, scope: 'all_plan_trials' })
      setAggregateDetail(aggregate); setSelectedAggregateId(aggregate.aggregation_id)
      setAggregates((current) => [aggregate, ...current.filter((item) => item.aggregation_id !== aggregate.aggregation_id)])
      setTab('aggregates')
      setNotice(`Aggregate created · ${aggregate.aggregation_status} · acceptance ${aggregate.acceptance_status}.`)
    } catch (cause) { setError(cause instanceof Error ? cause.message : 'Aggregation failed.') }
    finally { setBusy('') }
  }

  async function verifyAggregate(id: string) {
    setBusy(`verify:${id}`); setError(''); setVerification('')
    try {
      const result = await apiPost<{ valid: boolean; inputs_sha256: string }>(`/api/benchmarks/aggregates/${encodeURIComponent(id)}/verify`)
      setVerification(result.valid ? `Snapshot verified · ${result.inputs_sha256}` : 'Snapshot verification failed.')
    } catch (cause) { setError(cause instanceof Error ? cause.message : 'Snapshot verification failed.') }
    finally { setBusy('') }
  }

  async function openAggregate(id: string) {
    setSelectedAggregateId(id); setError(''); setBusy('aggregate-read')
    try { setAggregateDetail(await apiGet<AggregateRecord>(`/api/benchmarks/aggregates/${encodeURIComponent(id)}`)) }
    catch (cause) { setError(cause instanceof Error ? cause.message : 'Could not retrieve aggregate.') }
    finally { setBusy('') }
  }

  const tabs: Array<[BenchmarkTab, string]> = [['definitions', 'Definitions'], ['planning', 'Plans'], ['trials', 'Trials'], ['aggregates', 'Aggregates']]
  return <div className="research-workspace">
    <div className="page-heading"><div><p className="eyebrow">REPRODUCIBLE EXPERIMENTS</p><h1>Benchmark workspace</h1><p className="lede">Register immutable definitions, inspect plans, execute explicit trials, and verify aggregate snapshots.</p></div></div>
    <Alert error={error} notice={notice} />
    <DatasetRevisionControls {...source} />
    <div className="research-tabs" role="tablist" aria-label="Benchmark workspace sections">{tabs.map(([id, label]) => <button key={id} role="tab" aria-selected={tab === id} className={tab === id ? 'research-tab active' : 'research-tab'} type="button" onClick={() => setTab(id)}>{label}</button>)}</div>

    {tab === 'definitions' && <div className="research-layout">
      <section className="panel research-panel"><div className="panel-heading"><div><p className="eyebrow">IMMUTABLE REGISTRY</p><h2>Registered definitions</h2></div><span className="count-badge">{definitions.length} versions</span></div>
        {!definitions.length ? <div className="empty-state"><h3>No definitions registered</h3><p>Build a definition against a selected dataset and registered capabilities.</p></div> : definitions.map((entry) => <button key={entry.reference.definition_sha256} className={selectedDefinitionId === entry.reference.definition_sha256 ? 'history-button active' : 'history-button'} type="button" onClick={() => void inspectDefinition(entry.reference.definition_sha256)}><span>{entry.reference.benchmark_id} · {entry.reference.version}<small>{entry.definition_sha256}</small></span><Status value="registered" /></button>)}
        {selectedDefinition && <details open><summary>Definition detail · {selectedDefinition.reference.version}</summary><pre className="json-view">{JSON.stringify(selectedDefinition.definition, null, 2)}</pre><div className="hash-line"><span>Immutable definition SHA-256</span><code>{definitionDigest || selectedDefinition.reference.definition_sha256}</code></div></details>}
      </section>
      <section className="panel research-panel"><div className="panel-heading"><div><p className="eyebrow">NEW VERSION</p><h2>Register definition</h2></div></div>
        <form className="research-form" onSubmit={(event) => void registerDefinition(event)}>
          <label>Definition ID<input value={benchmarkId} onChange={(event) => setBenchmarkId(event.target.value)} required /></label>
          <label>Immutable version<input value={version} onChange={(event) => setVersion(event.target.value)} pattern="[0-9]+\.[0-9]+\.[0-9]+" required /></label>
          <label>Name<input value={benchmarkName} onChange={(event) => setBenchmarkName(event.target.value)} required /></label>
          <label>Dataset and exact import<select aria-label="Definition dataset revision" value={datasetId && importId ? `${datasetId}|${importId}` : ''} onChange={(event) => { const [nextDataset, nextImport] = event.target.value.split('|'); setDatasetId(nextDataset); setImportId(nextImport) }}><option value="">Select a pinned dataset revision</option>{imports.map((item) => <option key={item.import_id} value={`${datasetId}|${item.import_id}`}>{dataset?.name} · {item.import_id.slice(0, 12)}</option>)}</select></label>
          <label>Adapter<select value={selectedAdapterId} onChange={(event) => setSelectedAdapterId(event.target.value)}><option value="">Select a registered adapter</option>{(capabilities?.adapters ?? []).map((adapter) => <option key={adapter.adapter_id} value={adapter.adapter_id}>{adapter.name} · {adapter.version ?? 'version unavailable'}{adapter.implemented ? '' : ' · declared only'}</option>)}</select></label>
          <label>Metric<select value={selectedMetricId} onChange={(event) => setSelectedMetricId(event.target.value)}>{(capabilities?.metrics ?? []).map((metric) => <option key={metric.metric_id} value={metric.metric_id}>{metric.name} · {metric.version}</option>)}</select></label>
          {selectedAdapter && <CapabilitySummary adapter={selectedAdapter} metric={selectedMetric} />}
          {selectedAdapter && !selectedAdapter.implemented && <p className="inline-error" role="status">This adapter is declared but unavailable for execution in the current app.</p>}
          <button className="button button-primary" type="submit" disabled={Boolean(busy) || !selectedAdapter || !selectedMetric}>{busy === 'register' ? 'Registering…' : 'Register immutable definition'}</button>
        </form>
      </section>
    </div>}

    {tab === 'planning' && <div className="research-layout">
      <section className="panel research-panel"><div className="panel-heading"><div><p className="eyebrow">RESOLVED INPUTS</p><h2>Create a plan</h2></div></div>
        <form className="research-form" onSubmit={(event) => void createPlan(event)}>
          <label>Definition and version<select value={selectedDefinitionId} onChange={(event) => setSelectedDefinitionId(event.target.value)}><option value="">Select a registered immutable definition</option>{definitions.map((item) => <option key={item.reference.definition_sha256} value={item.reference.definition_sha256}>{item.reference.benchmark_id} · {item.reference.version}</option>)}</select></label>
          <label>Adapter<select value={selectedAdapterId} onChange={(event) => setSelectedAdapterId(event.target.value)}>{(capabilities?.adapters ?? []).map((item) => <option key={item.adapter_id} value={item.adapter_id}>{item.name} · {item.version ?? 'unversioned'}</option>)}</select></label>
          <label>Model name (if applicable)<input value={modelName} onChange={(event) => setModelName(event.target.value)} placeholder="Leave blank when not captured" /></label>
          <label>Model version (if applicable)<input value={modelVersion} onChange={(event) => setModelVersion(event.target.value)} placeholder="Leave blank when not captured" /></label>
          <label>Checkpoint SHA-256 (if applicable)<input value={checkpointSha} onChange={(event) => setCheckpointSha(event.target.value)} pattern="[0-9a-f]{64}" placeholder="64 lowercase hexadecimal characters" /></label>
          {selectedAdapter && <CapabilitySummary adapter={selectedAdapter} metric={selectedMetric} />}
          <p className="panel-copy">Planning stores resolved dataset revision, adapter capabilities, metric requirements, and model identity. It does not execute reconstruction or evaluation.</p>
          <button className="button button-primary" type="submit" disabled={Boolean(busy) || !selectedDefinition || !selectedAdapter}>{busy === 'plan' ? 'Planning…' : 'Create persisted plan'}</button>
        </form>
      </section>
      <section className="panel research-panel"><div className="panel-heading"><div><p className="eyebrow">PLAN HISTORY</p><h2>{plans.length} saved plans</h2></div><button className="button button-secondary" type="button" onClick={() => void refreshPlans()} disabled={Boolean(busy)}>Refresh</button></div>
        {plans.length ? plans.map((item) => <button key={item.plan_sha256} type="button" className={selectedPlanId === item.plan_sha256 ? 'history-button active' : 'history-button'} onClick={() => void openPlan(item.plan_sha256)}><span>{item.experiment_id}<small>{item.plan_sha256}</small></span><Status value={item.status} /></button>) : <div className="empty-state"><h3>No plans yet</h3><p>Persisted plans appear here with their resolved identities.</p></div>}
        {planDetail && <PlanDetail plan={planDetail} />}
      </section>
    </div>}

    {tab === 'trials' && <div className="research-layout">
      <section className="panel research-panel"><div className="panel-heading"><div><p className="eyebrow">MATERIALIZE</p><h2>Explicit source selection</h2></div></div>
        <label>Persisted plan<select value={selectedPlanId} onChange={(event) => void openPlan(event.target.value)}><option value="">Select a plan</option>{plans.map((item) => <option key={item.plan_sha256} value={item.plan_sha256}>{item.experiment_id} · {item.plan_sha256.slice(0, 12)} · {item.status}</option>)}</select></label>
        {selectedPlan && <><p className="panel-copy">Plan revision: <code>{selectedPlan.variants[0]?.resolved_dataset.import_id}</code>. Select image observations from that exact import.</p>
          <div className="image-selection">{observations.filter((item) => item.kind === 'image_frame').map((item) => <label key={item.observation_id}><input type="checkbox" checked={selectedImages.includes(item.observation_id)} onChange={() => toggleImage(item.observation_id)} />{item.observation_id}</label>)}</div>
          {selectedPlan.variants.some((variant) => variant.required_inputs.calibration_required) && <label>Calibration observation<select value={calibrationId} onChange={(event) => setCalibrationId(event.target.value)}><option value="">Select calibration</option>{observations.filter((item) => item.kind === 'camera_calibration').map((item) => <option key={item.observation_id} value={item.observation_id}>{item.observation_id}</option>)}</select></label>}
          <p className="subtle">Inputs: {selectedPlan.variants[0]?.required_inputs.minimum_image_count}–{selectedPlan.variants[0]?.required_inputs.maximum_image_count ?? 'unbounded'} images · formats {selectedPlan.variants[0]?.required_inputs.supported_image_formats.join(', ')}</p>
          {!experimentsByPlan[selectedPlan.plan_sha256] && <p className="subtle">This browser has no original experiment payload for this historical plan. Recreate the plan here to materialize trials.</p>}
          <button className="button button-primary" type="button" disabled={Boolean(busy) || !experimentsByPlan[selectedPlan.plan_sha256] || selectedPlan.status !== 'valid' && selectedPlan.status !== 'valid_with_warnings'} onClick={() => void materializeTrials()}>{busy === 'materialize' ? 'Materializing…' : 'Materialize pending trials'}</button>
        </>}
      </section>
      <section className="panel research-panel"><div className="panel-heading"><div><p className="eyebrow">TRIAL HISTORY</p><h2>{trials.length} trials</h2></div><button className="button button-secondary" type="button" onClick={() => void refreshTrials()} disabled={Boolean(busy)}>Refresh</button></div>
        {trials.map((trial) => <article className="trial-card" key={trial.trial_id}><div className="panel-heading"><div><strong>{trial.variant_id}</strong><small>{trial.trial_id}</small></div><Status value={trial.status} /></div><p>Dataset {trial.dataset?.dataset_id} · import {trial.dataset?.import_id}</p><p>Reconstruction {trial.reconstruction_run_id ?? 'Not run'} · evaluation {trial.evaluation_run_id ?? 'Not run'}</p>{trial.failures.map((item, index) => <p role="alert" className="inline-error" key={`${item.code}:${index}`}>{item.code}: {item.message}</p>)}{trial.warnings.map((item, index) => <p className="subtle" key={`${item.code}:${index}`}>{item.code}: {item.message}</p>)}<div className="action-row"><button className="button button-secondary" type="button" onClick={() => setSelectedTrialId(trial.trial_id)}>Inspect</button><button className="button button-primary" type="button" disabled={trial.status !== 'pending' || Boolean(busy)} onClick={() => void executeTrial(trial)}>{busy === `execute:${trial.trial_id}` ? 'Executing synchronously…' : 'Execute pending trial'}</button></div>{trial.status === 'outcome_unknown' && <p className="inline-error">Outcome is unknown. This attempt is not automatically retried.</p>}</article>)}
        {selectedTrial && <details><summary>Selected trial source and artifact references</summary><pre className="json-view">{JSON.stringify(selectedTrial, null, 2)}</pre></details>}
      </section>
    </div>}

    {tab === 'aggregates' && <div className="research-layout">
      <section className="panel research-panel"><div className="panel-heading"><div><p className="eyebrow">IMMUTABLE AGGREGATES</p><h2>Create and browse</h2></div></div>
        <label>Plan<select value={selectedPlanId} onChange={(event) => void openPlan(event.target.value)}><option value="">Select a plan</option>{plans.map((item) => <option key={item.plan_sha256} value={item.plan_sha256}>{item.experiment_id} · {item.plan_sha256.slice(0, 12)}</option>)}</select></label>
        <button className="button button-primary" type="button" disabled={!selectedPlan || !['valid', 'valid_with_warnings'].includes(selectedPlan.status) || Boolean(busy)} onClick={() => void createAggregate()}>{busy === 'aggregate' ? 'Aggregating…' : 'Aggregate selected plan trials'}</button>
        {selectedPlan && !['valid', 'valid_with_warnings'].includes(selectedPlan.status) && <p className="subtle">This plan is not valid for aggregation. Review its capability and validation diagnostics.</p>}
        <div className="history-list"><h3>Aggregate history <span>{aggregates.length}</span></h3>{aggregates.map((item) => <button className={selectedAggregateId === item.aggregation_id ? 'history-button active' : 'history-button'} type="button" key={item.aggregation_id} onClick={() => void openAggregate(item.aggregation_id)}><span>{item.aggregation_id}<small>{item.inputs_sha256}</small></span><Status value={item.aggregation_status} /></button>)}</div>
      </section>
      <section className="panel research-panel"><div className="panel-heading"><div><p className="eyebrow">AGGREGATE DETAIL</p><h2>{aggregateDetail?.aggregation_id ?? 'No aggregate selected'}</h2></div>{aggregateDetail && <Status value={aggregateDetail.acceptance_status} />}</div>
        {aggregateDetail ? <><div className="metric-grid"><Metric label="Aggregation" value={display(aggregateDetail.aggregation_status)} /><Metric label="Acceptance" value={display(aggregateDetail.acceptance_status)} /><Metric label="Selected trials" value={String(aggregateDetail.selected_trial_ids.length)} /><Metric label="Groups" value={String(aggregateDetail.metric_groups.length)} /></div><div className="hash-line"><span>Input snapshot SHA-256</span><code>{aggregateDetail.inputs_sha256}</code></div><button className="button button-secondary" type="button" disabled={Boolean(busy)} onClick={() => void verifyAggregate(aggregateDetail.aggregation_id)}>{busy.startsWith('verify:') ? 'Verifying…' : 'Verify snapshot'}</button>{verification && <p role="status" className="subtle">{verification}</p>}
          <section><h3>Trial eligibility and exclusions</h3>{aggregateDetail.trial_eligibility.map((item) => <article className="history-row" key={item.trial_id}><strong>{item.trial_id}</strong><Status value={item.classification} /><span>{item.reason ?? 'Included'}</span></article>)}</section>
          <section><h3>Comparability groups</h3>{aggregateDetail.metric_groups.length ? aggregateDetail.metric_groups.map((group) => <article className="metric-result" key={group.group_id}><div className="panel-heading"><strong>{group.metric_id} · {group.metric_version}</strong><Status value={group.comparability} /></div><p className="subtle">Group {group.group_id} · {group.sources.length} sources</p>{group.distributions.map((distribution) => <dl className="metric-values" key={distribution.value_id}><div><dt>{distribution.value_id.replace(/_/g, ' ')}</dt><dd>{distribution.mean.toPrecision(6)} <span>{distribution.unit ?? 'unit unavailable'}</span></dd></div><div><dt>Median · n</dt><dd>{distribution.median.toPrecision(6)} · {distribution.count}</dd></div><div><dt>Range</dt><dd>{distribution.minimum.toPrecision(6)} – {distribution.maximum.toPrecision(6)} {distribution.unit ?? ''}</dd></div></dl>)}</article>) : <p className="subtle">No comparable numeric metric groups; missing data is not treated as zero.</p>}</section>
          <section><h3>Acceptance outcomes</h3>{aggregateDetail.acceptance_outcomes.length ? aggregateDetail.acceptance_outcomes.map((item, index) => <article className="history-row" key={`${item.status}:${index}`}><Status value={item.status} /><span>{item.reason ?? item.evidence.join(' · ')}</span></article>) : <p className="subtle">No acceptance criteria were configured.</p>}</section>
          <details><summary>Full aggregate provenance and eligibility</summary><pre className="json-view">{JSON.stringify(aggregateDetail, null, 2)}</pre></details>
        </> : <div className="empty-state"><h3>Select an aggregate</h3><p>Groups remain separate when backend comparability decisions say they are incompatible.</p></div>}
      </section>
    </div>}
  </div>
}

function CapabilitySummary({ adapter, metric }: { adapter: AdapterCapability; metric?: MetricCapability }) {
  return <div className="capability-summary"><div><strong>Adapter contract</strong><Status value={adapter.implemented ? 'available' : 'declared_only'} /></div><p>{adapter.minimum_images}–{adapter.maximum_images ?? 'unbounded'} images · {adapter.requires_calibration ? 'calibration required' : 'no calibration requirement'} · {adapter.supported_image_formats.join(', ') || 'formats unreported'}</p><p>Outputs: {adapter.geometry_representations.map(display).join(', ') || 'none declared'} · artifacts: {adapter.artifact_kinds.map(display).join(', ') || 'none declared'}</p>{metric && <p>Metric {metric.metric_id} v{metric.version} · minimum {metric.minimum_valid_samples} samples · scales {metric.scale_statuses.map(display).join(', ')}</p>}</div>
}

function PlanDetail({ plan }: { plan: PlanRecord }) {
  return <details open className="plan-detail"><summary>Resolved plan · {plan.plan_sha256.slice(0, 16)}</summary><Status value={plan.validation.status} />{plan.validation.issues.map((issue, index) => <p className={issue.severity === 'error' ? 'inline-error' : 'subtle'} key={`${issue.code}:${index}`}>{issue.code}: {issue.message}</p>)}{plan.variants.map((variant) => <div className="hash-line" key={variant.variant_id}><span>{variant.variant_id} · {variant.adapter.name} · dataset {variant.resolved_dataset.dataset_id} · revision {variant.resolved_dataset.import_id}</span><code>{JSON.stringify(variant.effective_model_identity)}</code></div>)}<details><summary>Full resolved plan</summary><pre className="json-view">{JSON.stringify(plan, null, 2)}</pre></details></details>
}

function Metric({ label, value }: { label: string; value: string }) {
  return <div className="metric"><span>{label}</span><strong>{value}</strong></div>
}
