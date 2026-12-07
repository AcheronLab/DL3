# DRONE LAB 3.0 Platform Architecture Audit

Audit date: 2026-12-07  
Scope: checked-out DRONE LAB 3.0 implementation after Phase 3.8D. This is a read-only architecture/scientific-integrity audit; no runtime behavior was changed for this phase.

## 1. Executive Summary

DRONE LAB has a coherent offline dataset foundation and a promising separation between contracts, storage, reconstruction adapters, evaluation metrics, and benchmark orchestration. Its strongest scientific safeguards are explicit coordinate/scale declarations, stable frame IDs, exact content hashes, immutable definition/plan references, per-stage diagnostics, and conservative unknown-outcome recovery for benchmark trials.

The platform is not yet end-to-end model- or dataset-independent. The current successful reconstruction contract and preflight are structurally two-view, even though adapter metadata describes wider input ranges and geometry types. Exact dataset import revisions are persisted in plans/trials but observation lookup is dataset-wide, so execution does not prove that selected inputs belong to the pinned import. Planned model/checkpoint identity is not checked against the reconstruction result metadata. Evaluation and benchmark aggregation have backend services but no API or frontend workflow. These are the primary blockers to reproducible multi-adapter benchmark use.

No CRITICAL finding was confirmed within the intended loopback-local deployment. HIGH risks are listed below. The artifact writer's symlink/path containment is weaker than the source-payload store and merits hardening before exposing the API beyond a trusted local machine.

The separate Saru checkout is absent from this environment. The compatibility matrix therefore uses only the explicit Saru conventions recorded in the existing architecture document and historical test log. It does not certify the current Saru repository or claim that Saru's historical dataset/ground-truth limitations have been resolved.

## 2. Implementation Inventory

| Subsystem | Classification | Evidence and actual boundary |
|---|---|---|
| Core values and coordinates | Implemented and tested; documented limits | `contracts/primitives.py`, `geometry.py`, `calibration.py`, and `image.py` define frames, timestamps, SE(3), units, scale, camera calibration, and image metadata. Python floats are double precision, but no canonical float64 pose-array collection exists. |
| Dataset catalog and imports | Implemented and tested; documented limits | `datasets/catalog.py`, `ingestion.py`, and `payloads.py` provide SQLite datasets, immutable observation IDs, content-addressed original payloads, import fingerprints, bounded staging, and integrity checks. Catalog schema is version 1 and has no upgrade path other than refusing unknown versions. Import identity is recorded, but observations have no import-membership foreign key. |
| Dataset readers and temporal/sync | Implemented and tested; documented limits | `datasets/reader.py`, `temporal.py`, and `synchronization.py` read exact clock identities and apply only explicit offset mappings, preserving source timestamps and uncertainty. Temporal ordering builds a temporary disk-backed SQLite index. The API does not expose a synchronization/query workflow. |
| Quality and preflight | Implemented and tested; not scientific accuracy | `datasets/quality.py` and reconstruction preflight check metadata, calibration, clocks, payloads, image format, dimensions, and readiness. These checks do not establish reconstruction or evaluation accuracy. |
| Media preparation | Implemented and tested for still images | Pillow-backed PNG/JPEG decoding is optional and lazy. Video/streaming codecs are not present. |
| Reconstruction contracts | Contracts exist with a narrow successful shape | `contracts/reconstruction.py` has adapter capability/result metadata, but `ReconstructionInputSelection` requires exactly two images, `SelectedImagePair` requires a pair, and successful `ReconstructionRunResult` requires two poses, points, and artifacts. Pose-only, incremental, dense-only, and variable-length sequences cannot satisfy the current success contract. |
| Reconstruction algorithms/adapters | One implemented algorithm; general boundary partial | `datasets/reconstruction.py` defines adapter protocols and metadata. `datasets/sfm.py` implements calibrated CPU ORB two-view sparse SfM. Other adapter IDs resolve unavailable unless injected by a caller; there is no runtime plugin discovery. |
| Reconstruction lifecycle/artifacts | Implemented and tested; recovery is best-effort | `ReconstructionExecutionService` persists PENDING/RUNNING/terminal records; `state.py` recovers stale PENDING/RUNNING rows to FAILED after 15 minutes. Artifacts are content addressed and downloaded with digest/size checks. The artifact writer lacks the payload store's full symlink containment checks. |
| Evaluation geometry/metrics | Implemented and tested, but not wired into the app | ATE wraps `evaluate_trajectory`; RPE uses consecutive correspondences; depth evaluation exists as a standalone function. `MetricEngine` runs ATE/RPE and isolates metric failures. No standard direction field exists, and `MetricResult.output_unit` is a single string despite multi-output metrics using different units. |
| Evaluation orchestration/persistence | Implemented and tested as a service | `EvaluationOrchestrationService` accepts injected prediction and ground-truth resolvers, validates frame/coordinate/scale semantics, computes exact frame-ID correspondence, and stores reports in SQLite. There is no built-in dataset-wide ground-truth discovery or API route. |
| Benchmark definitions/registry/planning | Implemented and tested | Definitions and plans use canonical JSON digests; exact registry identity and capability snapshots are checked. Planning is metadata-only. |
| Benchmark trial execution/recovery | Implemented and tested, service-only | Trial materialization and execution delegate to existing reconstruction/evaluation services. RUNNING recovery yields OUTCOME_UNKNOWN; pending remains recoverable. There is no benchmark API/UI. |
| Benchmark aggregation/comparison | Implemented and tested, service-only | Schema 7 stores immutable aggregates; statistics are descriptive (population SD and Type-7 quantiles). Comparability uses metric semantics, dataset revision, evaluation configuration, coverage, and model/adapter subgroups. Metric direction is unknown. |
| FastAPI workflows | Implemented for local dataset/media/reconstruction | Routes cover health/hardware, dataset create/list/detail/import, observation paging, quality/history, reconstruction preflight/run/history/artifacts, media, and image processing. No evaluation, benchmark registry/plan/trial/aggregate endpoints exist. |
| Frontend | Implemented for dataset-to-reconstruction inspection | `frontend/src/App.tsx` provides dataset create/import, overview, observation inspection, quality, image processing, reconstruction, and artifact download. No evaluation or benchmark views/workflows exist. |
| C++ | Placeholder foundation only | `cpp/src/main.cpp` prints a version; the sole CTest validates version constants. No platform, geometry, dataset, reconstruction, or performance implementation exists in C++. |
| Optional dependencies | Import boundary tested | Runtime base is FastAPI/Pydantic/Uvicorn. Pillow, NumPy, and OpenCV are optional extras; benchmark/evaluation imports do not import NumPy/OpenCV/PyTorch. No PyTorch dependency is present. |
| Documentation/tests | Broad synthetic coverage; integration gaps remain | Tests cover API and synthetic two-view reconstruction, contracts, migrations, benchmark planning/execution/aggregation, and metrics. Synthetic success is not external dataset validation. Historical Saru results are recorded, but the Saru checkout is absent and those tests cannot be reproduced here. |

## 3. End-to-End Workflow Assessment

| Workflow | Supported transitions | Missing or unverified transitions |
|---|---|---|
| Dataset | Create → ZIP import → payload hash/storage → read observations → quality → image preview/process → retain import and payload provenance | Exact import ID is not a filter on `DatasetReader`; a benchmark can pin one revision while selection reads dataset-wide observations. Temporal/sync services are not exposed as UI/API workflow. Dataset import identity is a content fingerprint, not per-observation membership. |
| Reconstruction | Select two image IDs → preflight/decode/calibration → choose built-in ORB or return unavailable for unknown adapter → execute → persist run/artifacts/diagnostics → list/download | User-accessible adapter configuration is not backed by a registry. Multi-image capability declarations do not match the two-image contract. Artifact write + SQLite result commit are separate; compensation is best-effort. No cancellation/scheduling. |
| Evaluation | Call injected resolvers → validate prediction/GT references → frame-ID correspondence → metric execution → persist report/provenance | No built-in ground-truth discovery/association, resolver implementation in the app, API endpoint, or frontend. Evaluation can only be run by an embedding caller with explicit source resolvers. |
| Benchmark | Register definition → plan exact dataset/adapter/metric metadata → materialize trial → execute shared services → aggregate stored reports → comparability/acceptance → persist result | No public API/frontend. Exact import revision is not enforced by observation retrieval. Model/checkpoint identity is not checked against run metadata. Aggregate input digest is validated on write; after mutable trial state changes, the full original input snapshot cannot be recomputed from the aggregate record. |

Operations across SQLite and filesystem are not one atomic transaction. Payload/artifact promotion may precede the database commit, requiring cleanup/recovery; reconstruction execution cannot be made exactly-once. Benchmark recovery avoids retry but can only label a RUNNING trial unknown, not determine which external work completed.

## 4. Scientific Contract Audit

### Coordinates, poses, and units

- `CoordinateFrame` includes `WORLD_ENU`, `CAMERA_OPTICAL`, and `DRONE_BODY_FLU`; calibration declares `T_body_camera`.
- `RigidTransform` represents row-major homogeneous `T_destination_source` and validates a finite right-handed rigid rotation. `inverse()` is explicit; there is no implicit coordinate conversion.
- Canonical evaluation `CameraPose` convention is `T_world_camera`; reconstruction's `RelativeCameraPose` is explicitly local and unknown-relative. These are distinct and must not be reinterpreted as each other.
- Two-view SfM produces local relative translation; it does not establish metric world scale. Scale status and translation unit are separate declarations.
- There is no canonical `(N,4,4)` trajectory contract or array precision contract. Python float is normally binary64, but consumers do not receive a typed NumPy float64 array guarantee.
- Pose direction is explicit in evaluation references. ATE capability supports camera-to-world; RPE handles its own declared directions. No general conversion layer normalizes external W2C arrays.
- Calibration covers declared intrinsics, distortion models, camera identity/resolution, and `T_body_camera`; external calibration file format adapters are not implemented.

### Frames, time, and correspondence

- Frame/observation IDs are stable and exact string matches; correspondence does not match by array index or timestamp.
- Timestamp semantics, clock domain/ID, explicit offsets, and uncertainty are typed. No implicit clock correction or nearest timestamp association is implemented.
- Temporal queries preserve original times and record whether a source timestamp or explicit mapping placed an item on a target timeline.
- RPE pairs consecutive matched correspondences only when source ordering is adjacent; it does not bridge missing frames.
- Ground-truth interpolation, frame reordering, coordinate conversion, and scale inference are absent by design.

### Numerical/evaluation semantics

- ATE requires plane-spanning coverage and at least three paired positions; alignment is explicit SE(3)/Sim(3). ATE's existing output names are meter-valued.
- RPE uses consecutive correspondence intervals and documents transform convention in the architecture doc; cross-implementation numerical equivalence is not independently verified.
- Depth metric math exists but is not registered in the current evaluation MetricEngine/orchestration path.
- Metric result statuses prevent numeric values for several failure statuses, but `MetricResult.output_unit` is singular while metrics can emit multiple outputs. Per-output unit metadata exists in capabilities/comparability; the single field is ambiguous/redundant.
- Metric capabilities do not declare lower-is-better/higher-is-better. Aggregation therefore records direction as unknown and does not rank.
- The current `MinimumFrameCoverageCriterion` computation uses matched-frame count divided by `max(prediction_count, ground_truth_count)`. This is a declared implementation convention, not a standardized benchmark coverage definition; future protocols should pin the denominator.

## 5. Saru Compatibility Matrix

Basis: the compatibility requirements documented in the existing DRONE LAB architecture file and Saru-related historical test entries. `/workspaces/saru` is not present in the current workspace, so present-day Saru implementation details, release state, and test reproducibility are unverified.

| Saru convention/capability | DRONE LAB counterpart | Status | Mapping required | Scientific risk / action |
|---|---|---|---|---|
| Canonical `(N,4,4)` homogeneous poses | `RigidTransform`, `EvaluationPoseSample`; no trajectory collection | Compatible with explicit adapter | Convert each matrix into validated `RigidTransform` and preserve original order | Validate all matrices, finite values, homogeneous last row, frame IDs, and float64 source values; no array-position matching. |
| Camera-to-world `cam2w` | Evaluation `CAMERA_TO_WORLD`; `T_world_camera` convention | Compatible with explicit adapter | Declare `T_W_C`, `WORLD_ENU`, and translation semantics | Do not map local unknown-scale SfM poses into world metric poses. |
| Explicit W2C-to-C2W normalization | `RigidTransform.inverse()` and `WORLD_TO_CAMERA` declaration | Partially compatible | Adapter records source direction and explicit inversion | ATE currently requires C2W; RPE has declared W2C behavior. Never invert based on matrix shape or guess. |
| Camera-center translation | C2W rigid transform translation | Compatible with explicit adapter | Preserve as transform translation only after confirming C2W convention | Do not reinterpret local relative translation or translation from W2C as camera center. |
| Float64 pose representation | Python float-backed tuples | Compatible with an explicit representation adapter | Validate conversion precision and keep float64 through import | No canonical float64 array contract; avoid float32 downcasts in future adapters. |
| Stable frame-ID matching | Exact `correspond_frames()` | Compatible | Map Saru IDs to stable IDs without lossy renumbering | Duplicate IDs are rejected; never align by array index. |
| Dataset-specific GT availability | `GroundTruthReference`, injected GT resolver | Partially compatible | Explicit adapter reports available/missing/partial GT per dataset and revision | No built-in discovery. Datasets without pose GT remain unevaluable for pose metrics; do not infer GT from predictions. |
| Metric vs unknown scale | `ScaleStatus`, `EvaluationTranslationUnit` | Compatible with explicit adapter | Map only documented metric/unknown declarations | No scale inference; similarity alignment changes interpretation and must be explicit. |
| ATE / trajectory alignment | ATE metric wraps local trajectory evaluator | Partially compatible | Map exact alignment and camera-center/pose-translation convention | Same metric name is not proof of same protocol, sample set, or alignment. Compare only after protocol equivalence is established. |
| RPE | Consecutive stable-ID RPE implementation | Partially compatible | Declare pair direction, interval policy, units, and formula | DRONE LAB currently supports consecutive matched frames only; historical Saru RPE details are not reverified here. |
| Evaluation manifests/reproducibility | Persisted `EvaluationReport`, aggregate provenance and digests | Partially compatible | Export/import stable report references plus exact source artifact/report digests | Evaluation report references do not retain all resolver input arrays; source artifacts must remain addressable and immutable. |
| Prediction-to-GT correspondence | Exact frame-ID intersection with validation reports | Compatible with explicit adapter | Preserve raw ID maps and unmatched/duplicate lists | Never silently reorder, interpolate, or discard unmatched frames. |

No historical Saru scientific limitation is claimed fixed. Earlier `TEST_HISTORY.md` records Saru test runs, but those logs are historical evidence only and cannot be rerun against the absent checkout. Future compatibility work should be a separate, versioned adapter with synthetic mapping tests and independent Saru-side acceptance evidence.

## 6. Model and Dataset Independence

| Future capability | Current support | Actual boundary |
|---|---|---|
| Sparse feature SfM | Implemented for calibrated two-view ORB | `datasets/sfm.py`, optional NumPy/OpenCV; unknown-relative output. |
| Pose-only estimation | Contract has pose fields but successful run validation requires points and artifacts | Cannot represent a successful pose-only adapter without changing success semantics. |
| Learned multi-view reconstruction | Not implemented | No PyTorch/runtime/plugin or checkpoint policy; model identity is metadata only. |
| Dense reconstruction/depth | Enums/capability fields exist | No successful dense-only contract flow or registered dense metric. |
| Incremental reconstruction/pose graph | Types include artifact enums and generic metadata | No graph lifecycle or repeated pose-update contract. |
| Other camera models | Calibration includes pinhole intrinsics and declared distortion | No adapter mappings for dataset-specific calibration schemas beyond import contract. |
| Other temporal structures/sensors | IMU, telemetry, pose and batches have contracts and temporal reader support | No fusion, SLAM, or synchronized multi-sensor reconstruction execution. |
| Multiple dataset revisions | Immutable import IDs and plan snapshots | Observation storage/reader is dataset-scoped, not import-scoped; exact revision enforcement is incomplete. |

The adapter protocol is a useful extension point, but current successful output validation and input selection impose the current ORB/SfM shape. Capability metadata alone does not make pose-only, dense, or multi-view execution supported.

## 7. Benchmark and Evaluation Integrity

Strengths: exact definition/plan digests; adapter/metric capability snapshots; per-trial statuses and immutable terminal records; unknown interruption state; evaluation report digests; per-metric eligibility; typed exclusion reasons; model/adapter subgrouping; explicit output units; deterministic selected-trial ordering; population SD and Type-7 quantiles; separate acceptance summary; no significance/ranking claims.

Risks and boundaries:

- Metric direction is absent. Leaderboard ranking must not be added until a versioned direction/utility contract is defined for each output key.
- Output unit singularity in `MetricResult` is inconsistent with multi-output metrics; threshold code relies on per-output capability declarations.
- Aggregation input digest is recomputed at insert. On retrieval after a trial changes state, the aggregate remains immutable, but the complete original input object is not retained and the digest cannot be recomputed from the aggregate JSON alone. The result carries selected IDs, diagnostics, references, provenance, and per-metric groups, but not every raw input selection/source field for every excluded trial.
- Evaluation/aggregation remain library services. No user-facing endpoint provides exact trial selection, report inspection, or aggregate retrieval.
- Evaluation relies on injected prediction/GT resolvers. The app does not discover whether an imported dataset has complete/partial/no ground truth.
- `RequiredProvenanceCriterion` aggregation merges provenance facts by field; callers should ensure contradictory values cannot be silently overwritten when future provenance producers overlap.
- Dataset revision identity is not enforced at `DatasetReader` selection time, despite being a comparability dimension.

## 8. Persistence, Reliability, and Security

- Dataset catalog schema: version 1; newer/unknown schemas are refused, with no catalog migration implemented.
- Application result store: schema 7; additive transactional migration coverage exists for versions 1–6. Tests cover legacy rows and current aggregate table addition. Migrations use `BEGIN IMMEDIATE` and rollback on failure.
- Dataset and application SQLite stores use foreign keys/busy timeouts; the app result store uses transactions but does not claim a cross-filesystem transaction.
- Reconstruction stale PENDING/RUNNING rows are converted to FAILED after 15 minutes when history is listed. That is age-based best effort and can mislabel an unknown process outcome as an ordinary failure. Benchmark trials improve this by marking RUNNING as OUTCOME_UNKNOWN.
- Dataset payload paths validate containment and symlinks, stage/hash payloads, and verify content-addressed files.
- Reconstruction artifact `persist()` creates `root/dataset/hash-prefix/hash` without matching payload-store symlink checks or validating the dataset path at the write boundary. A pre-existing symlink under the artifact root can redirect writes. `retrieve()` has a resolved-root check, but write-time containment is weaker. Harden before any non-loopback or multi-user deployment.
- Artifact writes and SQLite result updates are separate. Compensation and unreferenced cleanup are best-effort; do not claim atomic artifact/run persistence.
- ZIP imports limit compressed/expanded size, member count, names, symlinks, and root manifest. This is a strong ingestion boundary.
- FastAPI has no authentication/authorization. README correctly recommends loopback-only binding. Binding publicly is unsafe without an access-control design.
- Artifact download checks dataset, run status, artifact hash membership, file size, and content hash. It does not provide user-level authorization, by design of the local single-user app.
- No distributed locks, concurrent benchmark scheduler, cancellation, or resource admission control exists.

## 9. API, Frontend, and User Workflow Completeness

Backend routes expose dataset create/list/detail, ZIP import, observation paging, quality run/history, reconstruction preflight/run/history/artifact download, image media/process, health, and hardware reporting. Evaluation and benchmark services, definitions, plans, trials, and aggregate records have no API routes.

The frontend offers dataset navigation, create/import, observation/image inspection, quality profiles, image processing, reconstruction invocation, run diagnostics, and artifact downloads. It has no ground-truth selection, evaluation configuration, benchmark definition/plan/trial UI, aggregate comparison, or acceptance evidence view. Thus backend support for Phase 3.8D is not a user-accessible workflow.

The API reconstruction route accepts an `adapter_id`, but `ReconstructionService` only selects the built-in ORB adapter for its default/built-in ID; other IDs are reported unavailable unless the service is explicitly constructed with an injected algorithm. The current app factory does not expose such an adapter catalog.

## 10. Performance and Scalability

Measured evidence is limited to the repeatable synthetic two-view SFM harness in `benchmarks/benchmark_sfm.py` and ordinary test timings. It measures decode, feature matching, calibrated geometry, artifacts, and total time on synthetic 640x480 scenes; it is not evidence for long sequences, large point clouds, concurrency, or model inference.

Current bounded properties: ZIP import has a 512 MiB archive cap and expanded-size/entry limits; still-image decoding has dimension/pixel limits; payload hashing streams in 1 MiB chunks; temporal sorting uses temporary disk-backed SQLite; UI observations page in bounded batches; SQLite uses a busy timeout.

Unmeasured/unbounded concerns: import preparation and manifest observation structures can consume memory proportional to package metadata; `DatasetReader` materializes tuples in some APIs; evaluation resolvers supply sequences in memory; run history is returned as full lists; reconstruction is synchronous per request and limited to two images; large artifacts are read fully into memory for download; no scheduler or SQLite contention benchmark exists. GPU/model inference is not implemented. Do not extrapolate two-view timings to future models or datasets.

## 11. Confirmed Strengths

- Scientific frame, pose direction, unit, scale, and clock identity are explicit at important boundaries.
- Original dataset payloads are immutable, content-addressed, hash-verified, and separate from application history.
- Dataset imports are fingerprinted and idempotent; benchmark definitions/plans are immutable by digest.
- Frame correspondence is stable-ID-only and reports duplicates/unmatched coverage.
- Evaluation metrics execute independently and preserve structured failures.
- Benchmark orchestration delegates to existing reconstruction/evaluation services rather than duplicating their math.
- Unknown benchmark execution outcomes are not retried or treated as ordinary numeric failures.
- Optional numeric/CV frameworks are lazy and guarded by tests.
- Synthetic API/browser evidence is explicitly not presented as real-world accuracy validation.

## 12. Critical Architectural Risks

No CRITICAL issue was confirmed for the intended single-user loopback deployment. The HIGH findings below are nevertheless release blockers for reproducible, extensible multi-model benchmark use and for any non-loopback deployment.

## 13. Prioritized Recommendations

### R1 — HIGH: Bind input selection to the exact dataset import

- **Problem:** Plans/trials pin `import_id`, but `DatasetReader` queries all observations for a dataset and selected observations have no stored import-membership relation.
- **Evidence:** `BenchmarkDatasetSnapshot` and trial dataset contain `import_id`; `CatalogDatasetResolver.reader_for(dataset_id)` and `DatasetReader.get_observation(kind, id)` take only dataset ID and observation ID. `observations` schema has no `import_id` column.
- **Consequence:** A trial may use frames/calibration from a later import while claiming the earlier exact revision. Provenance and comparability can therefore be false.
- **Recommended change:** Add an immutable import-to-observation membership relation or an import-scoped reader; require every selected frame/calibration to resolve inside the pinned import and include membership in the trial digest.
- **Dependencies:** Additive catalog migration; preserve current observation IDs and payload hashes.
- **Suggested phase:** 3.9B, before new benchmark experiments are relied on scientifically.
- **Acceptance criteria:** Two imports with overlapping/different observation IDs resolve only within the requested import; a stale/mixed selection is rejected; old catalogs migrate without changing historical IDs.

### R2 — HIGH: Reconcile adapter capability ranges with reconstruction contracts

- **Problem:** Shared adapters advertise minimum/maximum images and multiple geometry types, while input/run contracts and success validation remain exactly two-view, two poses, nonempty points, and artifacts.
- **Evidence:** `ReconstructionInputSelection` rejects any image count other than two; `SelectedImagePair` is mandatory in successful `ReconstructionRunResult`; `ReconstructionService` always builds a selected pair.
- **Consequence:** Multi-view, pose-only, dense-only, incremental, and point-cloud-only adapters cannot succeed despite metadata claims. Capability-based planning can approve an execution shape the runtime contract cannot represent.
- **Recommended change:** Define versioned input/output result envelopes that support variable observations and typed optional geometry families; keep the two-view contract as a compatibility adapter, not the shared success invariant.
- **Dependencies:** Contract migration strategy and adapter conformance tests; do not add a generic plugin framework.
- **Suggested phase:** 3.9C.
- **Acceptance criteria:** Existing two-view API/tests remain backward compatible; synthetic fake adapters for pose-only and N-image results can preflight, persist, retrieve, and report capabilities without weakening coordinate/scale validation.

### R3 — HIGH: Verify actual reconstruction identity against the planned identity

- **Problem:** The plan pins model/checkpoint identity, but trial execution does not compare the returned reconstruction metadata’s algorithm/model/configuration to that planned identity.
- **Evidence:** `BenchmarkTrialMaterializer` stores `effective_model_identity`; `BenchmarkTrialExecutionService` captures a run ID and artifacts but does not enforce equality with `ReconstructionRunResult.metadata.algorithm` or `effective_config`.
- **Consequence:** A result can be labeled with the requested model/checkpoint while an adapter executed a different implementation/configuration.
- **Recommended change:** Define an explicit adapter identity/result identity contract and fail the trial as invalid/not-comparable if reported identity/configuration differs or is unavailable when required. Preserve “not captured” when genuinely unavailable.
- **Dependencies:** R2's generalized output envelope; adapter metadata policy.
- **Suggested phase:** 3.9C.
- **Acceptance criteria:** Matching identity succeeds; mismatched algorithm/version/checkpoint/config fails with diagnostics and preserves the reconstruction run reference; missing identity never gets inferred.

### R4 — HIGH: Harden artifact write containment and shared cleanup

- **Problem:** Reconstruction artifact writes do not perform the payload store's full path/symlink containment checks; `persist()` may follow a symlinked dataset/prefix directory.
- **Evidence:** `datasets/artifacts.py` resolves only the configured root and creates nested paths; payload storage explicitly checks each root/ancestor for symlinks and containment. Artifact temporary file naming is fixed per digest.
- **Consequence:** Local filesystem manipulation can redirect writes or cause concurrent temp-file conflicts; this is especially risky if the API is ever bound beyond loopback.
- **Recommended change:** Reuse a hardened content-addressed storage utility or add containment checks for root, dataset, prefix, final file, and temp path; use unique temp files and atomic no-replace promotion. Keep cleanup reference-aware.
- **Dependencies:** Artifact path contract and concurrent-writer behavior.
- **Suggested phase:** 3.9D, before any multi-user deployment.
- **Acceptance criteria:** Symlink/traversal tests prove no writes outside root; concurrent identical writes verify content; failed run persistence never deletes blobs referenced by another run.

### R5 — HIGH: Persist a complete immutable aggregate input snapshot

- **Problem:** Aggregation input hash is checked on write, but the aggregate does not retain all original trial/run/report input fields needed to recompute that hash after trial transitions.
- **Evidence:** `benchmark_aggregation_inputs_sha256()` hashes full trials, reconstruction results, and evaluation reports. Aggregate eligibility stores selected status/references/diagnostics/provenance but not the complete trial `input_selection`, `source_references`, and exact source result/report payload snapshot. Retrieval deliberately allows current trial status to differ from the historical aggregate.
- **Consequence:** Historical aggregate retrieval validates payload digest and selected records, but cannot independently re-derive the exact full input snapshot used at creation; source state can evolve after the aggregate was produced.
- **Recommended change:** Persist canonical snapshot JSON or normalized immutable input-reference rows, including per-trial attempt/status/input selection/source refs and exact evaluation/reconstruction payload digests. Verify that snapshot digest on every retrieval without consulting mutable current status as the snapshot itself.
- **Dependencies:** Schema-8 additive migration; maintain schema-7 aggregates as legacy with explicit verification level.
- **Suggested phase:** 3.9E.
- **Acceptance criteria:** Aggregate from PENDING, later transition trial to UNKNOWN, reopen DB, and prove the historical aggregate digest recomputes from retained snapshot; tampering any snapshot field is detected.

### R6 — HIGH: Scope dataset revisions in reader and evaluation resolution

- **Problem:** Evaluation requests carry dataset ID and frame IDs, but not an enforced dataset import ID; resolvers can resolve current dataset-wide frames rather than the plan-pinned revision.
- **Evidence:** `PredictionReference`/`GroundTruthReference` include dataset IDs and frame IDs but no schema/import identity fields; `EvaluationProvenance` captures optional import only after resolver execution.
- **Consequence:** Evaluation may use changed ground truth/prediction sources while preserving an older benchmark plan identity.
- **Recommended change:** Extend evaluation source references with exact import/revision/artifact digest and have resolvers reject revision drift; keep unavailable provenance explicit.
- **Dependencies:** R1 import-scoped observation membership.
- **Suggested phase:** 3.9B/3.9F.
- **Acceptance criteria:** Evaluation against an unavailable or changed revision is rejected, and reports prove exact source revisions and frame IDs.

### R7 — HIGH: Add API/user workflows only after persistence boundaries stabilize

- **Problem:** Evaluation and benchmark planning/execution/aggregation are not accessible through the API or UI.
- **Evidence:** `api/application.py` routes expose datasets, quality, media, and reconstruction only; `frontend/src/App.tsx` has no evaluation/benchmark sections.
- **Consequence:** Backend users must write custom Python integrations; results are difficult to inspect and acceptance/comparability cannot be audited by ordinary users.
- **Recommended change:** Add versioned API workflows for registered definitions, plans, explicit trial selection, aggregate creation/retrieval, and diagnostics; then build UI after R1/R5/R6 are accepted.
- **Dependencies:** Stable aggregate snapshot schema and authorization model.
- **Suggested phase:** 3.10A API, 3.10B UI.
- **Acceptance criteria:** OpenAPI and integration tests cover invalid identities, no automatic retries, exclusions, comparator groups, acceptance evidence, and aggregate retrieval; UI links all data to immutable run/trial IDs.

### R8 — MEDIUM: Define metric direction and per-output units before ranking

- **Problem:** Metric capabilities lack direction metadata and `MetricResult.output_unit` is singular while capabilities define multiple differently unitized output keys.
- **Evidence:** `MetricCapability` has output units but no direction; ATE/RPE emit multiple output names; aggregate `MetricDirection` is always UNKNOWN.
- **Consequence:** A future ranking/threshold UI could invert interpretation or compare outputs with wrong units.
- **Recommended change:** Add versioned per-output direction and unit contracts; deprecate/clarify singular `MetricResult.output_unit`; preserve direction unknown for legacy metrics.
- **Dependencies:** Metric registry/version policy; no rankings in this phase.
- **Suggested phase:** 3.9F, before ranking/leaderboards.
- **Acceptance criteria:** Each registered output declares unit and direction or explicit unknown; old reports load as unknown; criteria use exact output key/unit without conversion.

### R9 — MEDIUM: Resolve provenance conflicts rather than overwrite

- **Problem:** Aggregate required-provenance evaluation combines trial provenance sources into a dict with later sources overwriting earlier facts for the same field.
- **Evidence:** `BenchmarkAggregationService._evaluate_criteria()` updates one `facts` map from materialization, execution, and evaluation provenance in sequence.
- **Consequence:** Contradictory provenance could be reported as a pass based on source ordering.
- **Recommended change:** Detect conflicting facts; retain source-qualified facts and classify the criterion as FAILED/INDETERMINATE rather than choosing a winner.
- **Dependencies:** Provenance source labels.
- **Suggested phase:** 3.9E.
- **Acceptance criteria:** Synthetic conflicting values for one required field produce a structured non-pass with both source facts preserved.

### R10 — MEDIUM: Make coverage semantics a versioned protocol

- **Problem:** Minimum coverage uses `matched / max(prediction_count, ground_truth_count)` without a named protocol field or threshold-scope contract.
- **Evidence:** `BenchmarkAggregationService._coverage()` computes this denominator directly; the criterion stores only a fraction.
- **Consequence:** Another benchmark could use matched/prediction or intersection/union and believe it is comparable.
- **Recommended change:** Name/version the coverage measure and include the formula in criterion evidence and comparability metadata.
- **Dependencies:** Evaluation/benchmark protocol versioning.
- **Suggested phase:** 3.9F.
- **Acceptance criteria:** Exact expected fractions and protocol IDs are tested for asymmetric prediction/GT frame sets; different policies are not comparable.

### R11 — MEDIUM: Preserve evaluation source correspondence integrity

- **Problem:** `FrameCorrespondenceReport` is typed, but contract-level validation does not fully prove correspondence IDs and indices are a bijection into the exact prediction/ground-truth frame lists.
- **Evidence:** Evaluation orchestration constructs reports through `correspond_frames`; `EvaluationInputValidationReport` can also be constructed from persisted JSON, and aggregation consumes its lists.
- **Consequence:** A malformed/tampered report can claim impossible coverage unless validated at persistence/retrieval boundaries.
- **Recommended change:** Add model validators linking frame IDs/indices to request arrays and reject duplicate/out-of-range/mismatched correspondences on report retrieval.
- **Dependencies:** Evaluation report version migration.
- **Suggested phase:** 3.9F.
- **Acceptance criteria:** Tampered IDs, duplicate pairs, and out-of-range indices fail loading; valid irregular IDs remain supported.

### R12 — MEDIUM: Add representative performance and concurrency evidence

- **Problem:** Performance evidence covers only synthetic two-view 640x480 runs; no large catalog, concurrent execution, artifact download, long-sequence evaluation, or SQLite contention profile is recorded.
- **Evidence:** `benchmarks/benchmark_sfm.py` reports local per-stage/median/p95 synthetic timings; it is not in the regular test suite.
- **Consequence:** No supported throughput, memory, or contention envelope exists for platform-level claims.
- **Recommended change:** Add non-destructive synthetic scale tests with declared sizes, repeat counts, memory ceilings, and concurrency limits after workflows stabilize.
- **Dependencies:** R2 variable-size contract; no real data/model download needed.
- **Suggested phase:** 3.11.
- **Acceptance criteria:** Publish reproducible local benchmark metadata and bounded-memory/latency thresholds; do not extrapolate to GPU or real-world accuracy.

### R13 — LOW: Clarify C++ status and duplicate history routes

- **Problem:** C++ is a version-printing smoke-test stub; `/reconstruction/history` duplicates `/reconstruction/runs`.
- **Evidence:** `cpp/src/main.cpp`, `cpp/tests/smoke_test.cpp`, and two equivalent FastAPI list handlers.
- **Consequence:** Readers may assume native or distinct history functionality exists.
- **Recommended change:** Keep C++ explicitly labeled as placeholder; consolidate routes only if a versioned API deprecation is acceptable.
- **Dependencies:** None for documentation; API versioning for route cleanup.
- **Suggested phase:** Documentation now; API cleanup 3.10.
- **Acceptance criteria:** README/roadmap accurately calls C++ a stub; API docs identify one canonical route and compatibility behavior.

## 14. Prioritized Roadmap

1. **3.9B — Revision-scoped datasets:** add observation/import membership and revision-scoped readers; bind evaluation sources to exact import IDs.
2. **3.9C — General reconstruction result envelope:** reconcile adapter capabilities with variable image selections and pose-only/dense/incremental result shapes; verify output identity against plan.
3. **3.9D — Artifact and persistence hardening:** symlink-safe artifact writes, unique atomic promotion, reference-aware cleanup, fault-injection tests.
4. **3.9E — Snapshot and provenance integrity:** retain full aggregate input snapshot; conflict-check provenance values; preserve write-time result identity through later trial transitions.
5. **3.9F — Scientific protocol contracts:** per-output unit/direction, coverage protocol version, correspondence-report integrity, exact evaluation revision references.
6. **3.10A/3.10B — User workflows:** API, authorization/deployment design, then frontend evaluation/benchmark workflows.
7. **3.11 — Scale evidence:** synthetic large-catalog/sequence/artifact and concurrency profiles; document supported envelopes.

These phases are recommendations, not implemented capabilities. No immediate Saru code integration is proposed; revisit only after a concrete current Saru interface can be inspected and adapter acceptance tests are approved.

## 15. Verification and Audit Limits

The Saru checkout is absent; Saru-specific compatibility is based on the existing DRONE LAB reference notes only. Historical Saru tests listed in `docs/TEST_HISTORY.md` are not independently reproducible in this workspace. The current audit relies on source inspection and current automated tests; it does not claim real-dataset reconstruction accuracy, external ATE/RPE equivalence, GPU behavior, multi-user security, or large-scale throughput.
