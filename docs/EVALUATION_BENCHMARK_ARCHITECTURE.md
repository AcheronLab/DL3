# DRONE LAB 3.0 — Evaluation and Benchmark Architecture

Status: evaluation orchestration, benchmark registry/planning/trial/aggregation services, and the Phase 3.10A local API lifecycle are implemented. The frontend remains dataset/reconstruction focused.

## Phase 3.10A API

The API uses the existing `EvaluationOrchestrationService`, `BenchmarkExperimentPlanner`, `BenchmarkTrialMaterializer`, `BenchmarkTrialExecutionService`, `BenchmarkAggregationService`, and `ApplicationResultStore`. Handlers validate API identity and persistence boundaries; metric and aggregate math remain in the existing services.

| Method and path | Operation |
| --- | --- |
| `POST /api/evaluations/validate` | Validate request semantics, revision references, stable frame correspondence, and supplied pose collections without persistence or metric execution. |
| `POST /api/evaluations` | Execute requested metrics and persist an immutable report plus the canonical typed pose-input snapshot and SHA-256. Invalid/partial/unsupported outcomes are returned as reports. |
| `GET /api/evaluations?dataset_id=&limit=&offset=` | List evaluation history in stable `(created_at, evaluation_id)` order. |
| `GET /api/evaluations/{evaluation_id}` | Retrieve a stored report; input snapshot validation runs during deserialization. |
| `POST /api/benchmarks/definitions` | Register an immutable definition; duplicate identity/version is a `409`; response includes its exact reference and digest. |
| `GET /api/benchmarks/definitions` | Paginated registry listing with exact references and recomputed digests. |
| `GET /api/benchmarks/definitions/{benchmark_id}/{version}` | Retrieve the digest-verified definition and exact reference envelope. |
| `POST /api/benchmarks/plans` | Resolve and persist a plan; planning does not execute reconstruction or evaluation. |
| `GET /api/benchmarks/plans` and `GET /api/benchmarks/plans/{plan_sha256}` | Paginated plan history and exact plan retrieval. |
| `POST /api/benchmarks/trials` | Materialize trials using the persisted plan, original experiment, and explicit revision-pinned selections. |
| `POST /api/benchmarks/trials/{trial_id}/execute` | Explicitly execute a pending trial; outcome-unknown records are not retried. |
| `GET /api/benchmarks/trials` and `GET /api/benchmarks/trials/{trial_id}` | Paginated trial history and status/failure retrieval. |
| `POST /api/benchmarks/aggregates` | Aggregate using the persisted service and retain the schema-8 immutable input snapshot. |
| `GET /api/benchmarks/aggregates/{aggregation_id}` | Retrieve and verify the aggregate and snapshot. |
| `POST /api/benchmarks/aggregates/{aggregation_id}/verify` | Explicit integrity verification. |
| `GET /api/benchmarks/experiments/{experiment_id}/aggregates` | Paginated aggregate history. |

Evaluation JSON uses an `EvaluationExecutionRequest` envelope: `request` is the canonical `EvaluationRequest`; `metric_ids`, `prediction_poses`, `ground_truth_poses`, and optional per-metric `metric_configuration` provide the explicit evaluation inputs. For this API path, `prediction.trajectory_source` must be `inline_trajectory`; artifact-backed trajectory decoding is not implemented. Pose inputs are caller-supplied, retained in `EvaluationReport.input_snapshot`, and hash-checked. The API verifies that the referenced reconstruction succeeded, matches the exact dataset/import, and declares the requested prediction frame IDs. It does not infer pose arrays from artifacts or convert coordinate systems. Ground-truth discovery remains caller-owned; missing or inconsistent identities fail explicitly.

Example outline:

```json
{
  "request": {"evaluation_id":"eval-1","dataset_id":"drive-1","dataset_import_id":"<exact-import>","reconstruction_run_id":"<run-id>","ground_truth":{},"prediction":{}},
  "metric_ids": ["ate"],
  "prediction_poses": [],
  "ground_truth_poses": [],
  "metric_configuration": {"ate":{"alignment":"se3"}}
}
```

Benchmark execution uses the default registered ORB/SfM adapter or an adapter catalog explicitly injected by an embedding application. Unknown adapters and unsupported metric capabilities remain explicit planner/metric outcomes. Metric-required trial execution requires an injected evaluation service and request factory; without them the trial is invalid rather than silently considered evaluated. Execution is synchronous and local; there is no scheduler, cancellation, authentication, or automatic retry. Mutating execution operations use POST; GET routes only read persisted state and verify its integrity. Validation errors return `422`, missing resources `404`, identity/state conflicts `409`, and successful creation `201`.

## 1. Current implementation inventory

### Implemented

- `RigidTransform` represents homogeneous row-major `T_destination_source` SE(3).
- `SimilarityTransform` represents positive-scale Sim(3) with metric translation.
- `CameraPose` represents canonical `T_world_camera`, with source timestamp association and provenance.
- `DronePose` represents canonical `T_world_body`.
- `CoordinateFrame` defines `world_enu`, `camera_optical`, and `drone_body_flu`.
- `ScaleStatus` defines metric, relative, unknown, estimated, and externally calibrated scale states.
- `TimestampAssociation` preserves source timestamps and an explicit synchronization mapping, with no implicit clock correction.
- `evaluate_trajectory()` implements paired-frame ATE after explicit SE(3) or Sim(3) fitting.
- The trajectory evaluator requires at least three paired positions, equal sequence lengths, matching coordinate frames, and a trajectory spanning at least a plane.
- The trajectory evaluator reports RMSE, mean, median, maximum error, sample count, alignment mode, and fitted alignment in meters.
- `evaluate_depth()` implements positive finite metric depth differences, relative errors, log RMSE, and delta 1/2/3 thresholds.
- The depth evaluator rejects mismatched arrays and all-missing validity; masked invalid samples are ignored only when explicitly masked.
- Dataset catalog, observation IDs, payload hashes, frame IDs, timestamps, calibration, reconstruction runs, and reconstruction artifacts have persistent contracts.
- Reconstruction run and artifact metadata contain source observation IDs, run/dataset identity, scale and coordinate declarations, algorithm identity, and optional execution provenance.
- Dataset quality reports implement integrity, calibration, timestamp, synchronization, and pose-scale readiness checks. They are quality/preflight reports, not scientific reconstruction evaluation.

### Declared or partial

- Point-cloud and reconstruction completeness contracts are not implemented as evaluation APIs.
- Reprojection error exists only as a reconstruction quality diagnostic.
- Runtime/resource consumption is recorded in design conventions but not standardized as evaluation metrics.
- `CameraPose` has no persisted trajectory collection or frame-correspondence contract.
- Reconstruction `RelativeCameraPose` is a local, unknown-relative representation, not a canonical world metric pose.
- Artifact metadata identifies coordinate and scale when supplied, but does not establish ground-truth availability or metric validity.

### Missing or deferred

- General ground-truth discovery and dataset-wide association; the evaluation request currently accepts explicit frame IDs and references.
- Evaluation API or frontend workflow.
- Benchmark API and frontend workflows.
- Statistical significance, confidence intervals, repeat-design analysis, and exportable benchmark reports.
- Point-cloud Chamfer, Hausdorff, completeness, precision/recall, or coverage metrics.
- Dense depth per-frame result contracts beyond basic array statistics.
- Runtime/resource and repeat aggregation contracts.
- Forced cross-group ranking and exportable benchmark reports.

A reconstruction run or quality report is not an evaluation result.

## 2.3 Phase 3.7D implemented orchestration and persistence

`EvaluationOrchestrationService` resolves prediction and ground-truth pose samples through injected resolvers, validates scientific identities, generates frame correspondence once, executes independent metrics, and creates a typed `EvaluationReport`. It has no FastAPI, NumPy, OpenCV, PyTorch, dataset, or reconstruction dependency.

`EvaluationReport` retains evaluation ID, creation timestamp, request references, validation/correspondence coverage, metric aggregate results, provenance, and structured warnings. Dataset schema/import identity is included only when resolvers provide it; missing provenance is explicit rather than fabricated.

`ApplicationResultStore` persists reports in an additive schema-v4 `evaluation_runs` table. Reports are stored once by evaluation ID, ordered by created timestamp, retrievable individually or by dataset, and terminal records cannot be replaced. Reconstruction tables and legacy reconstruction JSON remain unchanged.

RPE interval semantics are now explicit: a candidate is a pair of consecutive entries in the canonical prediction-frame correspondence sequence. Numeric-looking frame IDs are not parsed or used for adjacency. A pair is valid only when the two source frames are adjacent in both the prediction and ground-truth original frame-ID lists. Missing frames, unmatched frames, duplicate IDs, or differing source positions invalidate that interval instead of allowing a bridge across a gap. Irregular IDs and reversed ground-truth storage order remain representable; timestamps are never used. Prediction correspondence order defines pair direction. Ground-truth indices are used only for adjacency validation and never reverse the pair. Duplicate frame IDs are excluded, and missing intermediate frames prevent a pair from bridging the gap.

## 2.2 Phase 3.7C implemented metric engine

A dependency-free metric engine is implemented:

- `MetricCapability` declares identifier, name, version, coordinate/scale requirements, alignment support, and minimum samples.
- `MetricResult` distinguishes success, partial success, invalid input, insufficient data, failure, and unsupported metric status.
- Numeric values are prohibited for unavailable/invalid statuses.
- `MetricEngine` resolves requested metric IDs in deterministic order and isolates one metric exception from other metrics.
- `ATEMetric` wraps the existing `evaluate_trajectory()` function and does not duplicate its fit mathematics.
- `RPEMetric` computes paired relative-pose translation and rotation errors using only Python math and existing rigid-transform data.

Existing ATE regressions remain unchanged. ATE SE(3) alignment is limited to metric or explicitly calibrated/estimated metric scale; similarity alignment is the only ATE mode that can report a scale-adjusted result for unknown/relative input with an explicit result label. The existing ATE implementation still requires at least three plane-spanning paired positions.

RPE convention: for camera-to-world poses, each interval uses $T_i^{-1}T_j$. For world-to-camera poses, it uses $T_jT_i^{-1}$. The error relative transform is $T_{GT,i:j}^{-1}T_{Pred,i:j}$. Translation error is the Euclidean norm of the error transform translation in meters. Rotation error is the principal angle of the error rotation in degrees. This convention is documented but is not claimed compatible with an external implementation until independently verified.

RPE frame intervals are currently only `consecutive_correspondences`: candidate pairs follow the prediction reference's frame-ID order and include only uniquely matched poses. Both IDs must be adjacent in the original prediction and ground-truth frame-ID lists; ground-truth source indices validate adjacency but never reverse pair direction. Irregular or non-numeric frame IDs are not parsed, and timestamps, interpolation, or time-distance intervals are not used. Missing or unmatched intermediate frames prevent bridging a gap, and duplicate IDs are excluded by correspondence validation. Unknown-relative and relative RPE is rejected because direct meter/degree relative errors require metric or externally calibrated scale. Alignment is none for RPE.

Future depth, point-cloud, coverage, and external RPE conventions remain unimplemented. Evaluation persistence, API, frontend, and benchmark execution remain outside this phase.

## 2.1 Phase 3.7B implemented contracts and correspondence

The following contracts are implemented independently of reconstruction adapters:

- `EvaluationRequest`, `EvaluationConfiguration`, `GroundTruthReference`, and `PredictionReference` identify datasets, reconstruction runs, frame lists, coordinate frames, pose direction, translation unit, scale status, and optional source artifacts/timestamps.
- `EvaluationPoseSample` reuses `RigidTransform` and adds stable frame ID, pose direction, coordinate frame, unit, scale, and optional timestamp association.
- `FrameCorrespondence` preserves frame ID and original prediction/ground-truth indices.
- `FrameCorrespondenceReport` contains sorted accepted correspondences plus duplicates, missing/unmatched prediction and ground-truth frame lists.
- `EvaluationInputValidationReport` distinguishes invalid requests, coordinate mismatches, insufficient coverage, invalid prediction data, and invalid ground-truth data.

`correspond_frames()` performs exact stable frame-ID matching only. It never matches by array position or timestamp, never silently reorders source data, preserves original source indices, rejects duplicate IDs from accepted correspondence, and returns deterministic sorted output. Timestamp matching remains deferred.

`validate_evaluation_inputs()` validates reference identity, exact frame coverage when requested, minimum correspondence count, coordinate frame, pose direction, translation unit, scale status, pose frame direction, and finite/right-handed rigid pose matrices. It never inverts, converts, interpolates, or infers data.

## Phase 3.8A audit: reuse and gaps

The contract audit found canonical existing representations for the lower-level concepts: `EvaluationConfiguration`, `MetricResult`, `MetricStatus`, `EvaluationReport`, and `EvaluationProvenance`; `ReconstructionAlgorithmIdentity`, `ReconstructionExecutionEnvironment`, `ReconstructionRunResult`, `ReconstructionStatus`, and `ReconstructionProvenance`; and dataset catalog `dataset_id`, schema version, import ID, and observation IDs. `BenchmarkEvaluationConfiguration` is a frozen specialization of the shared evaluation configuration, not a second schema. Adapter identity and capability declarations remain owned by the reconstruction adapter boundary. Benchmark contracts reference and compose these types rather than redefining evaluation outputs, model identity, dataset identity, or run payloads.

Before Phase 3.8A, the architecture had no versioned reusable benchmark definition, immutable definition reference, explicit dataset/model/configuration variant, trial-to-run references, typed provenance availability, or pairwise metric-comparability record. These are the new responsibilities; execution, persistence, and aggregation are not.

## Phase 3.8A benchmark model

- **Benchmark definition** is a result-free, frozen specification containing benchmark ID and semantic version, dataset and adapter selection requirements, evaluation settings, requested metric identities/configurations, provenance requirements, scientific constraints, and optional acceptance criteria. Its reference pins ID, version, and a canonical content SHA-256. A material change requires a new definition version.
- **Benchmark experiment** pins one definition reference, creation time, explicit execution intent and lifecycle state, typed experiment overrides, execution provenance, explicit variants, and trial IDs.
- **Experiment variant** pairs one dataset selection with one adapter and an existing `ReconstructionAlgorithmIdentity`, including its effective model configuration and any supplied model/checkpoint metadata. Variants are explicitly enumerated; no dataset-by-model Cartesian product or unsupported capability claim is inferred.
- **Benchmark trial** identifies one experiment and variant, an explicit lifecycle/outcome, optional reconstruction and evaluation run IDs, and structured warnings/failure diagnostics. Run payloads are referenced, not copied.
- **Benchmark result** identifies experiment, trial, variant, dataset, and model, records correspondence coverage, and contains metric observations that reference evaluation reports and reuse the canonical `MetricResult`. Missing observations have an explicit state and no numeric value.

```mermaid
flowchart LR
  D[Versioned benchmark definition] -->|ID, version, digest| E[Experiment]
  E --> V[Explicit dataset/model variants]
  V --> T[Benchmark trial]
  T -->|run reference| R[Reconstruction run]
  R -->|run reference| X[Evaluation report]
  X --> M[MetricResult observation]
  M --> B[Benchmark result and comparability metadata]
```

### Pairwise metric comparability

Comparability is a pairwise compatibility decision, not a metric calculation or aggregation. Direct comparison requires matching metric ID and definition version, effective configuration, per-output-key units, scale semantics, alignment mode, coordinate frame, pose direction, correspondence policy, and dataset identity/revision. Successful/partial observations validate their typed settings and alignment against the source `MetricResult`; a mismatch is rejected rather than trusting caller-supplied compatibility metadata. A missing dataset revision or output unit is not assumed to match. Variant IDs remain attached to both sides so the model/configuration dimension under comparison is traceable; different model variants are expected, but different dataset revisions are incompatible. The decision reports comparable, incompatible, missing, invalid, unsupported, or partial states with reason codes. Missing, invalid, unsupported, failed, and partial observations are never replaced with zero or silently treated as successful values.

The current correspondence policy is stable frame-ID matching. Timestamp and positional matching are not enabled. Metric configuration uses explicit alignment/frame-interval fields and a sorted tuple of named scalar parameters rather than an untyped JSON container.

### Provenance, lifecycle, and boundaries

Provenance facts explicitly state whether a value is available, unavailable, or not captured. Unavailable/not-captured facts require a reason and carry no fabricated value. Runtime, software, backend, dataset schema/import, model/checkpoint, and dependency facts can be recorded when known; stable dataset, adapter, model, and run identities remain typed references.

Experiment lifecycle states are planned, running, completed, partial, failed, and cancelled. Trial transitions are validated: materialized PENDING trials may start once, RUNNING trials end in an explicit terminal state, and terminal records cannot be changed. There is no automatic retry; any future retry must use a distinct trial/attempt identity. Failures remain structured diagnostics and do not erase successful earlier-stage references.

At the end of Phase 3.8A, contracts and pairwise comparability assessment were implemented without execution or persistence. Phase 3.8B supplies durable definition/plan registry records and digest verification. Phase 3.8C adds persisted trial execution and shared reconstruction/evaluation orchestration. Phase 3.8D adds persisted descriptive aggregation and acceptance outcomes. Phase 3.10A adds local evaluation and benchmark APIs. Frontend workflows, capability plugin discovery, cross-dataset normalization, statistical significance, and policies for combining incomparable groups remain deferred.

## Phase 3.8B registry and experiment planning

`ApplicationResultStore` advances application state from schema 4 to 5 in one
transaction. The additive `benchmark_definitions` table preserves each exact
benchmark ID/version and canonical JSON payload with its SHA-256; a composite
primary key permits explicit versions but prevents replacement. `benchmark_plans`
stores immutable plan records by content digest and references the exact
registered definition version. Existing reconstruction/evaluation rows and
indexes are not rewritten. Definitions and plans are revalidated on every read:
the payload must parse, match its registry key, be byte-for-byte canonical, and
recompute to the stored digest. Conflicting registrations, duplicates, malformed
payloads, and digest mismatches fail explicitly.

`BenchmarkExperimentPlanner` resolves the exact definition reference, applies
typed experiment overrides without allowing evaluation overrides to weaken
definition-level exact-coverage or minimum-correspondence constraints, and
resolves dataset imports through the catalog's
deterministically ordered import metadata and read-only `DatasetReader`. A
single import may be resolved when the variant omitted it; multiple imports
require an explicit revision. The resolved import is persisted in the plan and
trial; exact readers and reconstruction/evaluation sources stay within that
membership. Missing, altered, or inconsistent revisions fail instead of falling
back to dataset-wide observations. Reconstruction outputs are handled through typed geometry declarations; no sparse cloud or two-pose shape is assumed. The planner resolves adapter identity and version
from an injected metadata-only adapter catalog and reads existing adapter
capabilities/input requirements without calling `execute`. It checks input
formats/counts, calibration, geometry/artifacts, scale, metric version/alignment,
coordinate/pose requirements, and provenance. Metric capabilities are queried
from `MetricEngine` without running metrics.

Plans distinguish `valid`, `valid_with_warnings`, `invalid`, and `not_supported`.
Plans include exact dataset/model identities, capability snapshots, effective
configuration, requested metrics, required inputs, acceptance criteria, and a
canonical plan digest. Acceptance criteria are validated and preserved; frame
coverage and invalid/failed-trial thresholds are not evaluated as final outcomes. A
metric threshold must identify a numeric output when multiple outputs share its
unit. Missing required inputs/provenance do not yield a successful plan.

Planning never calls adapter or metric execution methods. It does not execute
reconstruction/evaluation, load payload bytes, infer
unreported capabilities, persist source data, or calculate benchmark statistics.
The built-in catalog resolver covers current dataset imports and observations;
custom stores must implement the injected resolution protocol. Runtime plugin
discovery, output-level support beyond declared metric metadata, and statistical
aggregation remain deferred. The Phase 3.10A API accepts explicit input selections
for materialization and does not infer a selection from dataset-wide state.

## Phase 3.8C trial materialization and execution

`ApplicationResultStore` advances schema 5 to 6 in an additive transaction by
creating `benchmark_trials`; historical reconstruction, evaluation, definition,
and plan rows are not rewritten. New trial records are tied to the exact stored
plan digest, definition ID/version/digest, experiment, variant, exact dataset
import revision, adapter snapshot, model identity, explicit two-frame selection,
and source payload digests. The trial reference and first attempt ID are stable
for a plan digest and variant. A uniqueness constraint and transaction prevent
duplicate materialization; retry is not implicit or supported by reusing that
identity.

`BenchmarkTrialMaterializer` accepts only persisted valid plans, resolves the
exact definition, replans against current dataset/adapter/metric catalogs, and
rejects identity or digest drift. `BenchmarkTrialExecutionService` revalidates
the plan before starting, then delegates reconstruction to the existing
`ReconstructionExecutionService`. When required prediction and ground-truth
inputs can be explicitly resolved, it delegates evaluation to
`EvaluationOrchestrationService`; it does not duplicate algorithms or metric
math. A trial requiring evaluation cannot succeed if evaluation is unavailable,
invalid, unsupported, or failed. When evaluation is not required, a
reconstruction-only success is explicit in the plan-derived intent and trial
diagnostics. Unavailable capability is reported as invalid/unsupported rather
than silently selecting another adapter or metric.

Trial JSON is canonicalized and validated on retrieval, including plan,
definition, variant, source selection, referenced run identities, evaluation
report digest, and artifact identities. Lifecycle updates use an immediate
SQLite transaction with expected-state checks; terminal records are immutable.
PENDING trials are reported as recoverable. A RUNNING trial found during
recovery becomes `outcome_unknown` with an interruption diagnostic and is never
rerun automatically. A crash may occur after reconstruction/evaluation has
completed but before the trial records its result, so the system does not claim
exactly-once execution or crash atomicity. A persistence exception can likewise
leave an outcome requiring manual audit; successful stage records and artifacts
are retained and are not deleted by benchmark cleanup.

Provenance records preserve available dataset/import, model/checkpoint, runtime,
backend, dependency, evaluation, run, and artifact identities. Missing runtime
or backend values remain explicitly not captured; the executor does not infer
them from a host or adapter name. Evaluation results retain their original
report and digest, while trial failures keep references to any earlier
successful stage. Benchmark statistic calculation, acceptance-criteria
aggregation, benchmark APIs, and frontend work remain outside Phase 3.8C.

## Phase 3.8D aggregation and scientific comparison

`BenchmarkAggregationService` consumes only persisted plans, trials,
reconstruction results, and evaluation reports. It does not execute
reconstruction, evaluation, or metrics. Every selected trial is retained with
its lifecycle classification, run/dataset/model/adapter/artifact references,
diagnostics, and per-metric eligibility. Failed, invalid, cancelled,
unsupported, incomplete, and outcome-unknown attempts never become numeric
zeroes. Unknown outcomes are not classified as failed; missing, invalid,
unsupported, partial, non-finite, or plan-inconsistent metric values are
excluded with a reason. A valid metric from one metric-specific slice may be
eligible even when another metric for that trial is not.

Pairwise comparability reuses `assess_metric_comparability` and extends its
metadata with translation unit, evaluation configuration, and exact prediction,
ground-truth, and matched-frame IDs. Missing comparison evidence is reported as
insufficient provenance. Mismatches in identity, version, metric settings,
units, scale, alignment, coordinate/pose semantics, correspondence, dataset
revision, evaluation configuration, or coverage prevent pooling. Groups retain
the comparison basis, exact trial sources, models/adapters, run IDs, artifacts,
and provenance. Distinct model identities are preserved as the comparison
dimension rather than being silently normalized.

Statistics use deterministic trial-ID ordering and `math.fsum`. Quantiles use
the Type-7 linear convention at configured probabilities. Standard deviation
is population standard deviation ($ddof=0$); one value has zero deviation and
empty groups have no numeric statistics. Counts, mean, median, minimum,
maximum, standard deviation, and requested quantiles are reported per output
key and unit. Metric direction is `unknown` because existing metric
capabilities do not declare direction. Confidence intervals and statistical
significance are not claimed.

Acceptance criteria are evaluated separately from aggregation status. Outcomes
are passed, failed, indeterminate, not applicable, or not supported, with the
original rule and evidence retained. Missing or unresolved evidence cannot
pass; an unknown/incomplete trial makes a criterion indeterminate when it
could change the decision. Metric thresholds use the configured aggregate
mean and exact units without conversion. Geometry, scale, and calibration use
persisted reconstruction metadata and explicit input references. The aggregate
can therefore be complete or partial while acceptance independently fails or
remains indeterminate.

Application state schema 7 adds immutable `benchmark_aggregates` rows in an
additive transaction. Results pin the plan and definition digest, aggregation
version/configuration, selected trial IDs, eligibility/exclusions, groups,
comparability decisions, statistics, criterion outcomes, provenance, creation
time, and separate canonical payload/result digests. Retrieval revalidates the
stored payload and exact plan/trial/run/report/artifact identities. Repeating
the same identity and content is idempotent; conflicting content is rejected.
Aggregation never mutates trial, reconstruction, evaluation, plan, or
definition records.

Current limits: aggregation requires persisted exact frame correspondence and
fully declared metric output keys/units for eligible values. The evaluation
contract does not expose a general metric-direction declaration, so direction
remains unknown. Only descriptive statistics and the existing typed acceptance
rules are supported; inferential statistics, API/frontend, and forced
cross-group ranking are deferred.

## 2. Proposed evaluation architecture

Evaluation should be decomposed into explicit responsibilities:

```text
EvaluationConfiguration
  -> GroundTruthDiscovery
  -> PredictionReferenceResolution
  -> FrameCorrespondence
  -> CoordinateAndScaleValidation
  -> OptionalAlignment
  -> MetricExecution
  -> PerFrameAndAggregateResults
  -> EvaluationArtifactPersistence
  -> EvaluationReport/Visualization
```

### 2.1 Evaluation request and configuration

An evaluation request should reference immutable source IDs rather than copy dataset payloads or reconstruction points:

- dataset ID and dataset schema/import identity;
- reconstruction run ID;
- ground-truth reference or explicit availability state;
- selected metric IDs and versions;
- correspondence policy;
- alignment policy;
- scale policy;
- frame/coordinate policy;
- timestamp policy;
- aggregation policy;
- artifact/output format requests;
- evaluation protocol/configuration hash.

The request must distinguish a metric that was not run from a metric that ran and produced an unavailable or invalid result.

### 2.2 Ground-truth discovery and selection

Ground-truth discovery should inspect dataset contracts and provenance. It must report at least:

- available;
- missing;
- partial;
- invalid;
- duplicate frame ambiguity;
- unsupported coordinate/scale declaration;
- incompatible clock/timeline;
- metric unavailable.

Discovery must not create synthetic ground truth or infer a metric scale.

### 2.3 Prediction and ground-truth correspondence

Correspondence should be explicit and immutable:

- stable frame-ID association is preferred;
- timestamp association is allowed only through declared synchronization;
- no implicit nearest-neighbor timestamp matching;
- no inferred frame reordering;
- no silent removal of unmatched frames;
- duplicates are ambiguous and invalidate the association unless a deterministic duplicate policy is declared and validated;
- ordered arrays must be filtered together;
- partial overlap must be reported with overlap ID/count and excluded-ID lists.

A future correspondence contract should record exact matched frame pairs and explicit unmatched/missing lists.

### 2.4 Coordinate-frame and scale validation

The evaluator must validate:

- transform direction;
- source and destination frames;
- coordinate identities;
- units;
- scale status;
- whether a metric is rigid or similarity-compatible;
- whether points, poses, and ground truth are in comparable representations.

The system must not invert `T_world_camera` and `T_camera_world` implicitly. It must not reinterpret `T_local_camera` as metric world pose.

### 2.5 Optional alignment

Alignment is an explicit evaluation procedure, not an implicit preprocessing side effect:

- SE(3): rotation and translation only;
- Sim(3): positive uniform scale, rotation, and translation;
- no alignment: metric computed directly only when poses are already compatible;
- align algorithm and all associated frame transforms consistently;
- preserve raw predictions and ground truth;
- persist alignment transform and provenance separately;
- declare whether alignment was on positions, camera centers, or pose relative transforms.

No current contract should be silently changed to a canonical frame; adapters must explicitly produce or reference a declared conversion.

### 2.6 Metric execution

A metric implementation should expose declaration and execution phases:

- metric ID and version;
- declared required inputs;
- required frame/scale/units;
- alignment compatibility;
- ground-truth availability requirements;
- per-frame support;
- aggregate support;
- execution and result units;
- invalid-data behavior;
- deterministic ordering and resource bounds.

Metrics should consume canonical typed arrays or artifact references. They must not import reconstruction adapters.

### 2.7 Per-frame and aggregate results

Per-frame results should contain stable frame IDs and valid/invalid/available states. Aggregates should contain definition ID, sample count, overlap count, excluded-frame counts, units, aggregation method, and enough provenance to reproduce the result.

An unavailable metric must have an explicit result state and reason, not a fabricated numeric value.

### 2.8 Artifact persistence

Evaluation reports should use the shared artifact store where persisted.

A report artifact should record:

- evaluation run ID;
- reconstruction run ID;
- dataset/import identity;
- metric definition IDs and versions;
- configuration hash;
- frame correspondence artifact/reference;
- alignment artifact/reference;
- source/artifact digests;
- creation provenance.

No evaluation artifact should duplicate large reconstruction payloads or immutable dataset payloads.

### 2.9 Provenance and reports

Reports must be reproducible from:

- immutable source IDs and hashes;
- reconstruction run/result digest;
- metric/configuration versions;
- correspondence and alignment records;
- software and runtime versions;
- timestamps and clock-domain mappings;
- artifact digests;
- invalid/missing/excluded sample counts.

Visualization consumes reports and artifact references. It must not redefine or recalculate scientific values implicitly.

## 3. Scientific data and pose semantics

### 3.1 Existing conventions

DRONE LAB currently has:

- homogeneous `T_destination_source` SE(3) matrices;
- canonical camera poses `T_world_camera`;
- a separate local reconstruction convention `T_local_camera`;
- metric translations in existing world/canonical geometry contracts;
- unknown-relative translations in ORB/SfM reconstruction poses;
- camera optical and world ENU coordinate labels;
- source and aligned timestamps with explicit clock synchronization.

### 3.2 Saru compatibility convention

The requested Saru compatibility reference is:

- canonical `(N,4,4)` homogeneous trajectories;
- camera-to-world convention (`cam2w`);
- camera-center translation;
- float64-capable pose representation;
- explicit world-to-camera inversion;
- stable frame-ID correspondence;
- dataset-specific ground-truth availability;
- metric and unknown-scale semantics;
- scientific provenance and immutable source data.

Saru's separate repository is not available in this environment. The conventions above should be treated as compatibility requirements, not as proof of local Saru implementation completeness.

A compatible adapter would normalize externally supplied trajectories into an explicit representation containing:

- direction (`cam2w` or `world2cam`);
- homogeneous SE(3) or declared invalid/incompatible status;
- frame IDs;
- coordinate frame;
- unit and scale status;
- source provenance;
- float64 internal use where precision is required;
- no implicit inversion or camera-center reinterpretation.

### 3.3 Camera pose direction

Camera-to-world poses transform camera-frame points or camera origins into world coordinates. World-to-camera poses perform the inverse mapping. Their translations differ in meaning:

- in `T_world_camera`, translation is the world position of the camera origin;
- in `T_camera_world`, translation maps world coordinates into the camera frame and is not the camera center in world coordinates.

Evaluation must require an explicit direction declaration. Inversion is permitted only as a labeled adapter operation, not an implicit property.

### 3.4 Scale semantics

- metric: direct Euclidean values in meters are valid;
- unknown/relative: scale can be aligned only through an explicitly declared similarity or external scale procedure;
- estimated: scale estimation is a provenance-bearing operation, not a claim of measurement metricity;
- externally calibrated: metricity is declared by the supplied scale source and procedure.

For unknown-scale trajectories, absolute metric translation errors are invalid unless an explicit Sim(3) alignment is defined and the metric is declared scale-relative or aligned-error. Direct meter ATE is not valid for an unknown-scale prediction with no scale recovery source.

### 3.5 Invalid cases

Evaluation must fail or mark unavailable for:

- duplicate frame IDs without a valid disambiguation policy;
- missing ground truth;
- partial overlap below a metric's minimum support;
- unknown clock domains or missing explicit synchronization;
- mixed coordinate frames;
- mixed pose directions;
- metric/unknown-scale mismatches;
- non-finite poses or translations;
- singular or degenerate alignment;
- missing calibration for a calibration-dependent metric;
- missing valid masks or positive depths;
- missing pose pairs for RPE;
- duplicated or non-monotonic frame ordering when time/order semantics are required.

## 4. Metric architecture

### 4.1 Initial implemented metric category

The dependency-free implementation already supports:

| Metric | Required inputs | Scale/frame | Ground truth | Alignment | Output/aggregation |
|---|---|---|---|---|---|
| ATE | Paired positions or aligned positions | Same frame; metric or similarity-compatible with declared scale policy | 3+ paired positions spanning a plane | SE(3) or Sim(3), or none if explicitly disabled | RMSE/mean/median/max meters; global sequence result |
| Depth metrics | Positive predicted/reference depths and optional mask | Same metric depth units/scale | Valid positive pixel pairs | None | Mean absolute, RMSE, relative, log RMSE, delta thresholds; global array result |

ATE is position-based. It does not currently establish frame correspondence or pose direction. The future evaluation layer must supply those conditions explicitly.

### 4.2 Deferred metrics

| Metric | Required inputs | Validity conditions | Scope |

| RPE | Paired world/camera poses or relative pose deltas | Explicit pose direction, valid frame pairs, declared delta time/distance, metric scale | Per-frame delta and aggregate sequence |
| Rotation error | Paired orientations or relative transforms | Matching coordinate-frame convention and explicit transform direction | Per-frame and aggregate |
| Translation error | Paired camera centers or points | Compatible metric frames/units | Per-frame and aggregate |
| Scale error | Metric ground truth plus estimated/scaled output | Known metric ground truth and a declared scale recovery/alignment procedure | Global or segment |
| Point-cloud geometric metrics | Paired coordinate points or artifacts | Same frame/scale/unit and explicitly declared correspondence/alignment | Per-region and global |
| Reconstruction completeness/coverage | Predicted geometry plus ground-truth coverage domain | Valid observed/GT masks and metric domain | Per-frame/global |
| Reprojection error | 2D observations, intrinsics, poses, 3D points | Calibration, frame correspondence, same coordinate system | Per-correspondence/per-frame/global |
| Runtime/resource consumption | Timing and bounded resource samples | Declared hardware/backend/configuration and repeat protocol | Per-run and aggregate |

### 4.3 Invalid-data protocol

Every metric result should contain:

- `available`, `unavailable`, `invalid`, or `not_applicable`;
- metric definition ID/version;
- input reference IDs;
- valid/evaluated sample count;
- excluded/invalid/missing count;
- reason code and human-readable detail;
- units;
- alignment state;
- aggregate/per-frame scope.

A numeric 0 or 1 must never represent missing ground truth.

## 5. Benchmark architecture

Phase 3.8A implements the definition, experiment, variant, trial, result,
provenance, and pairwise comparability contracts described above. The aggregate
and runtime concepts below remain proposals, not implemented behavior.

A benchmark experiment should be an immutable protocol linking but not duplicating:

- benchmark ID and version;
- dataset references with dataset schema/import identities;
- reconstruction run references;
- algorithm/model identity and effective configuration;
- evaluation protocol and metric definitions;
- frame/correspondence/alignment policies;
- repeat/seed/protocol parameters;
- environment/backend information;
- evaluation run references;
- result artifacts;
- pass/fail/incomplete status.

A benchmark run must reference reconstruction runs and evaluation runs. It must not execute reconstruction merely because an evaluation request exists.

Aggregates should be separated into:

- per-evaluation-run results;
- per-dataset aggregates;
- per-algorithm aggregates;
- cross-dataset aggregate only when identical metric definitions and alignment policies are applicable;
- failed/incomplete datasets omitted from cross-dataset aggregates with explicit missing counts.

Runtime/resource measurements require repeated runs and environment declarations. Mean, median, percentile, variance, and maximum fields should be named explicitly.

## 6. Data and result contracts

Implemented, reusable contracts:

- `EvaluationRequest`, `EvaluationConfiguration`, `GroundTruthReference`, and `PredictionReference`;
- `FrameCorrespondence`, `FrameCorrespondenceReport`, `EvaluationInputValidationReport`, and `EvaluationReport`;
- `MetricResult`, `MetricStatus`, `MetricAggregateReport`, and `EvaluationProvenance`;
- `BenchmarkDefinition`, `BenchmarkDefinitionReference`, `BenchmarkExperiment`, `BenchmarkVariant`, `BenchmarkTrial`, `BenchmarkResult`, and metric-comparability contracts;
- `DatasetMetadata` and dataset/import identities;
- `ReconstructionImageSource` and observation/frame IDs;
- `TimestampAssociation` and clock synchronization;
- `ReconstructionRunResult`, `ReconstructionMetadata`, and artifact metadata;
- `RelativeCameraPose`, `CameraPose`, `RigidTransform`, and `SimilarityTransform`;
- `ScaleStatus`, `CoordinateFrame`, and data provenance;
- shared reconstruction/artifact storage and run lifecycle.

Remaining contracts/boundaries include a distinct `EvaluationRun` lifecycle entity,
versioned metric-definition registry, benchmark persistence, execution records
beyond the typed trial references, and aggregate result models. No benchmark
contract copies reconstruction or dataset payload bytes; references and digests
remain authoritative.

## 7. Saru compatibility matrix

| Convention | DRONE LAB current capability | Compatibility gap | Required boundary |
|---|---|---|---|
| `(N,4,4)` SE(3) trajectories | `RigidTransform` and lists of poses exist; no canonical trajectory collection | Add float64 trajectory adapter/reference contract | External adapter normalizes into explicit homogeneous poses |
| cam2w | Canonical `T_world_camera` exists | Reconstruction local pose is separate | Preserve direction and invert only explicitly |
| World-to-camera | Transform inverse is available | Evaluation must declare if input is world2cam | Adapter converts/labeled inversion |
| Camera-center translation | Canonical world-camera transform supports camera origin semantics | Reconstruction relative translations lack metric unit | Do not apply as camera-center in metric evaluation |
| Float64 representation | Python float is float64 at runtime; no NumPy contract requirement | Arrays not standardized | Typed adapter boundary may use float64 internally |
| Stable Frame IDs | Source observation/frame IDs are strict and immutable | No evaluation correspondence contract | Add explicit frame correspondence |
| Dataset GT availability | Dataset quality and interchange metadata exist | Ground truth is not represented canonically | Add immutable ground-truth reference |
| Metric/unknown scale | `ScaleStatus` and reconstruction metadata exist | No evaluation scale validation contract | Require explicit alignment/metric policy |
| Scientific provenance | Provenance, timestamps, artifact digests, run IDs exist | Evaluation report provenance not implemented | Reference existing artifacts and add evaluation-specific provenance |

Saru integration should remain an external compatibility adapter. It should consume/export declared DRONE LAB references and never import DRONE LAB reconstruction internals or vice versa.

## 8. Scientific integrity safeguards

- Never infer camera pose direction or coordinate frame.
- Never infer timestamps or frame correspondence.
- Never reorder, interpolate, or duplicate arrays without an explicit policy and audit record.
- Never compare metric ATE values for unknown-scale predictions with ground truth without a declared scale/alignment procedure.
- Never represent a failed reconstruction as an available trajectory metric.
- Never silently drop missing frame overlap.
- Never report a Rigid/Similarity fit as valid if points are degenerate or underconstrained.
- Never mix clock domains in frame association.
- Never replace a missing metric with 0 or omit it without an unavailable/invalid result.
- Never mutate original payloads or ground truth.
- Never mix predictions and ground truth in a way that loses source frame IDs or provenance.
- Preserve raw plus aligned values separately.
- Require metric definitions and configuration hashes for benchmark comparability.

## 9. Scalability and extensibility

- Iterative or chunked correspondence and metric execution should avoid copying full sequences.
- Artifact references should resolve streams or bounded arrays rather than embedding large arrays in SQLite/JSON.
- Dense metrics require spatial masks and valid-pixel maps with explicit dimensions and orientation.
- Point-cloud metrics should support bounded KD-tree or chunked adapters only when a concrete implementation is approved; no dependency is proposed here.
- Evaluation should remain CPU-first and dependency-free for the baseline. GPU execution is an adapter capability and never correctness dependence.
- Metric implementations should be isolated from reconstruction adapters and dataset storage implementations.
- Future visualization can consume report artifacts but should not execute scientific calculations.
- Local SQLite/JSON plus content-addressed artifacts remain the appropriate implementation starting point; no distributed system is proposed.

## 10. Implementation phases and dependencies

### Phase 3.7B — Evaluation contracts

Dependencies: 3.6A-C metadata/artifact lifecycle.

- Add `EvaluationConfiguration`, ground-truth/prediction references, frame correspondence, metric availability, and evaluation report concepts.
- Add strict validation for pose direction, scale, units, and coordinate compatibility.
- Keep runtime behavior unchanged until contracts are tested.

### Phase 3.7C — Association and alignment

- Add explicit stable frame-ID correspondence and clock validation.
- Add a pose/trajectory reference adapter from reconstruction output to evaluation input.
- Add explicit SE(3), Sim(3), and no-alignment procedures.
- Preserve raw and aligned inputs separately.

### Phase 3.7D — Metric execution

- Standardize ATE and depth wrappers around existing implementations.
- Add RPE after pose correspondence semantics are proven.
- Add metric availability and per-frame/aggregate result contracts.
- Add no runtime benchmark engine in this phase.

### Phase 3.7E — Evaluation persistence and API

- Persist evaluation runs and reports through the local result store/artifact boundary.
- Add explicit evaluation API routes and frontend status only after contract freeze.
- Keep reconstruction execution independent from evaluation execution.

### Phase 3.7F — Benchmark aggregation

- Add benchmark experiment/result contracts.
- Link reconstruction and evaluation run IDs.
- Add repeated-run statistics and failed/incomplete aggregation.
- Add exportable report formats only after deterministic contract tests.

### Phase 3.7G — External scientific adapter

- Add one deliberate Saru compatibility adapter only after the separate Saru repository exposes a concrete, auditable interface.
- No direct repository dependency or implementation copy.

## 11. Open questions and deferred capabilities

- Which dataset interchange fields canonically identify ground-truth poses, depth, and point clouds?
- Should frame correspondence be represented as observation IDs, timestamp associations, or both?
- How should duplicate or repeated Frame IDs be represented without ambiguous matching?
- How should RPE intervals be declared: consecutive frames, fixed time, or fixed distance?
- When can Sim(3) alignment be considered scientifically valid for a metric dataset?
- Should ATE be camera-center or pose-translation based for multi-camera rigs?
- How are pose covariances and uncertainty incorporated?
- How are large point clouds/dense arrays associated without embedding or copying them?
- Which runtime/resource fields are comparable across CPU/GPU/backends?
- Which benchmark aggregate methods are valid across datasets with different overlap sets?
- The Saru repository was unavailable for this audit, so its exact public interfaces and result formats require a later local review.

## 12. Explicitly out of scope

This phase does not implement evaluation runtime, benchmark persistence, RPE, point-cloud metrics, dense report engines, APIs, frontend workflows, visualizations, Saru adapters, distributed execution, or GPU evaluation.
