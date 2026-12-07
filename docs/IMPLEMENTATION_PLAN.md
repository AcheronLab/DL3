# DRONE LAB 3.0 — Roadmap Status

Status refreshed from the checked-out Phase 0 roadmap and current workspace.
Existing user changes are preserved; no commit is created.

## Completed foundations

- **Phases 2.2–2.5:** strict timestamp/frame/measurement contracts, offline
  SQLite dataset catalog and immutable content-addressed payload storage,
  reader/temporal/synchronization/sequence APIs, deterministic quality
  assessment and readiness profiles.
- **Phase 2.6B:** approved Pillow 13.0.0 optional media extra; bounded,
  read-only PNG/JPEG decoder with explicit RGB8/MONO8 behavior, EXIF policy,
  metadata preservation, source verification, and deterministic error results.
- **Offline application path:** local API for dataset creation/list/detail,
  bounded ZIP import, paged observation metadata, quality profiles, verified
  image previews, image processing, and persistent processing-result metadata
  and quality-report history in an application-owned database separate from
  dataset catalogs.
- **Functional frontend:** dataset navigation/selection, create/import,
  overview, paged observations, metadata/image inspection, quality/profile
  results, processing progress/status, and persisted decode-run inspection.
- **Phase 2.8 browser acceptance:** the dataset-to-image-processing workflow
  is exercised by six Playwright Chromium tests against the real API, including
  reload/persistence, error recovery, pagination, stale-response protection,
  keyboard focus, and the documented responsive viewports.
- **Phase 2.9 release-readiness verification:** the Python, CMake/CTest,
  frontend, security-audit, and browser layers were reproduced from their lock
  files or documented build workflows. This verifies the current offline
  foundation only; it does not certify reconstruction or drone functionality.
- **Phase 2 geometry/evaluation subset:** explicit SE(3) point application,
  validated positive-scale Sim(3), dependency-free alignment, ATE reporting,
  and depth metrics. See `docs/GEOMETRY_EVALUATION.md`.

## Remaining roadmap work and blockers

| Phase | State | Evidence / reason |
| --- | --- | --- |
| Phase 2 external validation and adapters | Blocked | Zurich-MAV was not present locally; no external dataset was downloaded. Ecosystem-specific OpenCV/COLMAP/ROS axis adapters require concrete input conventions and fixtures. Current trajectory matching deliberately requires caller-supplied same-order correspondence and does not infer clock mappings. |
| Phase 3 offline reconstruction baselines | Phase 3.0 strategy selected; Phase 3.1 boundary complete; Phase 3.3 implementation blocked on approval | CPU-only calibrated two-view ORB/SfM is the proposed baseline. Preflight and schema-v3 history exist, but no OpenCV/NumPy dependency, algorithm, binary artifact store, or successful reconstruction claim is implemented. |
| Phase 4 streaming foundation | Blocked pending dependency/hardware decisions | No video observation contract, FFmpeg/PyAV installation, or representative codec fixtures. Phase 0 requires exact Tello firmware/SDK/H.264 behavior and approved calibration before hardware integration. |
| Phase 5 digital twin | Blocked | Depends on live camera, telemetry, pose and map sources; no connected or approved drone hardware is available. |
| Phase 6 IMU fusion | Blocked on calibrated real data | The current metadata and synchronization APIs exist, but no calibrated real flight dataset or sensor noise/bias model is available. Implementing fusion without it would fabricate correctness. |
| Phase 7 edge optimization | Blocked on a verified target | CPU remains the guaranteed baseline. GPU/ROCm/CUDA/TensorRT and edge optimization are not approved or verified on a deployment target. |
| Phase 8 spatial mapping | Deferred | The roadmap requires mature map and uncertainty contracts; no map persistence or verified depth stream exists. |
| Phase 9 research platform completion | Partial / dependent | Dataset and benchmark trial aggregation are implemented; model/experiment managers, statistical significance, APIs, and integrations depend on blocked phases above. |

## Phase 3.9A platform audit and proposed roadmap

The audit in [PLATFORM_ARCHITECTURE_AUDIT.md](PLATFORM_ARCHITECTURE_AUDIT.md)
identifies revision-scoped observation resolution, reconstruction result
generality, planned-versus-actual adapter/model identity verification, artifact
path hardening, and complete immutable aggregate input snapshots as the next
high-priority architecture work. This audit phase changes documentation only.

| Proposed phase | Focus | Exit evidence |
| --- | --- | --- |
| 3.9B | Bind observations and evaluation sources to exact dataset imports | Implemented: catalog schema 2 persists canonical observation/import membership; exact readers, reconstruction preflight/execution, and benchmark trials pin the resolved import. Legacy observations remain explicitly unscoped. |
| 3.9C | Generalize reconstruction input/result envelopes and verify actual adapter/model identity | Implemented shared variable-input and typed output contracts, generalized success validation, adapter capability declarations, and benchmark actual-identity checks. ORB/SfM remains exactly-two-view and numerically unchanged. |
| 3.9D | Harden artifact path containment, atomic promotion, and cleanup | Implemented root/dataset/digest containment, symlink rejection, atomic temp placement, retrieval digest/size verification, and shared-payload-safe cleanup. |
| 3.9E | Persist full aggregate input snapshots and detect provenance conflicts | Historical aggregate digests remain independently verifiable after trial transitions; conflicting provenance cannot pass. |
| 3.9F | Version metric direction/units, coverage protocol, and evaluation correspondence integrity | Legacy metrics load with explicit unknown direction; incompatible protocols never group. |
| 3.10A | Integrate evaluation and benchmark lifecycle APIs | Implemented local typed routes for evaluation validation/execution/history, immutable definition registry, planning, trial materialization/execution/history, and aggregate create/retrieve/verify/history. Ground-truth discovery and metric-required benchmark evaluation remain injected. |
| 3.10B | Add evaluation and benchmark frontend workflows | Deferred; current React application remains dataset/reconstruction focused. |
| 3.11 | Establish synthetic scalability and concurrency envelopes | Reproducible bounded-memory, latency, and SQLite contention reports; no real-world accuracy claims. |

Saru remains a separate project. Any future integration requires a versioned
external adapter and current Saru-side acceptance evidence; repository merging
and convention changes are not part of this roadmap.

## Operating constraints

The app is offline-first and does not require connected drone hardware or
external services. Original dataset files remain immutable. The API defaults
to loopback deployment and stores data under `~/.local/share/drone3d`, or the
local path selected by `DRONE3D_DATA_DIR`. See `README.md` for developer setup
and usage.

Pillow is the only media decoder dependency approved here. The frontend build
toolchain was upgraded to Vite 8.4.1 and `@vitejs/plugin-react` 5.2.0 after
explicit approval to address npm audit findings; the checked audit reports no
known advisories. No OpenCV, PyAV, FFmpeg, NumPy, PyTorch, or model checkpoints
were added.

## Phase 3.4 validation and artifact access

The first successful real API workflow now returns manifest and PLY artifacts,
unknown-relative geometry, quality diagnostics, and persisted history. Artifact
routes verify run success, artifact metadata, size, and SHA-256. PENDING runs
are persisted before execution and terminal statuses replace them after success,
failure, or quality rejection. The browser suite exercises an actual synthetic
640x480 SfM run without mocking the algorithm.

## Phase 3.8B benchmark registry and experiment planning

Phase 3.8B advances application state from schema 4 to 5 with immutable
benchmark-definition and experiment-plan tables. Registry writes canonicalize
and hash definitions; retrieval verifies canonical payload bytes, identity, and
digest. Exact definition references are required for persisted plans.
`BenchmarkExperimentPlanner` resolves dataset import revisions, adapter
identity/capability/input metadata, and existing metric capabilities without
executing adapters or metrics. It validates typed overrides, requirements,
provenance, and acceptance criteria, then produces deterministic plans with
VALID, VALID_WITH_WARNINGS, INVALID, or NOT_SUPPORTED status. Execution,
statistical aggregation, and benchmark APIs were deferred to follow-on work;
Phase 3.8C now supplies shared-service trial execution and evaluation capture.

## Phase 3.8C benchmark trial execution and result capture

Application state schema 6 adds an additive SQLite benchmark-trial table with
canonical JSON, exact plan/definition references, source selection, lifecycle
timestamps, stage run references, diagnostics, artifacts, and provenance.
Materialization is deterministic by plan digest and variant and duplicate
creation is rejected. Execution delegates to the existing reconstruction and
evaluation services; it does not add algorithms or metric mathematics. A
required evaluation failure prevents trial success, while definitions that do
not require evaluation may produce an explicit reconstruction-only trial.

Terminal trials are immutable and failed attempts are not silently retried.
Recovery leaves PENDING trials recoverable and marks RUNNING trials
`outcome_unknown`; it never reruns an interrupted attempt or claims exactly-once
execution/crash atomicity. Aggregate reporting, APIs, and frontend work were
deferred to Phase 3.8D and beyond.

## Phase 3.8D benchmark aggregation and scientific comparison

Application state schema 7 adds immutable aggregate records without modifying
trial or source-run history. The aggregation service consumes stored evaluation
reports and reconstruction metadata only. It records every trial's eligibility
and every metric's separate eligibility; partial, missing, invalid, unsupported,
non-finite, and outcome-unknown results are never converted to numeric defaults.

Comparable groups require matching metric/version/configuration, output units,
scale/alignment, coordinate and pose semantics, correspondence policy,
dataset revision, evaluation configuration, and frame coverage. Missing
comparison provenance creates an explicit insufficient-provenance group.
Statistics are count, mean, median, min/max, population standard deviation
(`ddof=0`), and configured Type-7 linear quantiles. Empty groups have no values;
one observation has zero standard deviation. Metric direction is retained as
unknown because existing metric capabilities do not declare it. Confidence
intervals and statistical significance are not inferred.

Acceptance outcomes are separate from aggregation success and retain each typed
criterion and evidence. Missing or unresolved evidence is indeterminate rather
than a pass; metric threshold rules use the aggregate mean with no unit
conversion. SQLite verifies immutable canonical payloads and exact plan/trial/
run/report references. Phase 3.10A now exposes the API lifecycle; frontend,
ranking, and inferential statistics remain deferred.

## Phase 3.8A model-independent benchmark architecture and contracts

Phase 3.8A adds strict benchmark definition, experiment, variant, trial, and
result contracts in `drone3d.contracts.benchmark`. Definitions are frozen and
referenced by semantic version and canonical SHA-256. Experiments enumerate
dataset/model configurations explicitly, and trials/results reference existing
reconstruction and evaluation runs instead of copying their payloads. Pairwise
metric comparability checks metric/version/configuration, units, scale,
alignment, coordinate/pose semantics, correspondence policy, and dataset
revision. Missing, invalid, unsupported, and partial observations remain
explicit. Execution and trial persistence were implemented in Phase 3.8C;
statistical aggregation, APIs, and frontend work remain deferred.

## Phase 3.7D evaluation orchestration and persistence

Phase 3.7D adds an application-independent evaluation orchestration service and
SQLite evaluation history. Reports preserve validation, correspondence,
metric results, provenance, warnings, and status. State schema 4 adds only an
`evaluation_runs` table; reconstruction history remains compatible. RPE pairs
consecutive canonical correspondence entries only when both original frame-ID
lists are adjacent, preventing unmatched gaps from being bridged. No API, UI,
or benchmark engine was added.

## Phase 3.7C model-independent metric engine

The trajectory metric engine now wraps existing ATE and adds RPE with typed
capabilities, configurations, results, and independent failure handling.
Unknown-relative ATE/RPE configurations are rejected when metric scale is
required. RPE currently supports only consecutive stable-ID correspondences;
timestamp and fixed-distance intervals remain deferred.

## Phase 3.7B evaluation core contracts

Phase 3.7B adds typed evaluation requests/references, frame correspondence
reports, pose samples, and structured scientific input validation. Correspondence
is deterministic and frame-ID-only with original source indices preserved.
Existing ATE/depth calculations and reconstruction contracts remain unchanged.
Evaluation persistence, APIs, timestamp matching, RPE, and benchmarks remain
deferred.

## Phase 3.7A evaluation and benchmark architecture

The evaluation and benchmark architecture is documented in
[EVALUATION_BENCHMARK_ARCHITECTURE.md](EVALUATION_BENCHMARK_ARCHITECTURE.md).
It inventories existing ATE/depth implementation, defines model-independent
evaluation and benchmark boundaries, and distinguishes them from reconstruction
execution and quality reports. This phase changed no runtime contracts or
behavior. Saru integration remains external and deferred; the separate Saru
workspace was unavailable for repository-specific interface inspection.

## Phase 3.6D model-independent execution lifecycle

Shared `ReconstructionExecutionService` orchestration now owns PENDING/RUNNING,
terminal timestamps, adapter execution, terminal persistence, and compensation
cleanup. SQLite rejects terminal-state overwrites and recovers stale PENDING or
RUNNING rows after 15 minutes. Cancellation is deferred because synchronous
local execution has no safe cancellation mechanism. Existing API routes and
ORB/SfM numerical behavior remain unchanged.

## Phase 3.6C model-independent artifact storage

A dependency-free `ReconstructionArtifactStore` now owns serialized-payload
content addressing, integrity verification, retrieval, run/dataset/source
metadata, and safe unreferenced cleanup. ORB/SfM remains responsible only for
serializing PLY and manifest bytes and delegates persistence to the shared
store. Legacy artifact records deserialize with optional provenance fields as
unknown/empty. No future dense/depth/mesh serializer is implemented.

## Phase 3.6B model-independent adapter interface

The reconstruction service now resolves adapters through an explicit adapter ID,
validates adapter input requirements, and executes a typed `execute(request)`
interface. The existing ORB/SfM implementation implements the interface while
retaining `run(pair)` compatibility and unchanged geometry/artifact behavior.
Unknown adapters fail explicitly. Shared orchestration does not import
NumPy/OpenCV and performs no ORB/SfM-specific quality thresholds.

## Phase 3.6A canonical reconstruction metadata

Phase 3.6A implements the first additive canonical contract layer. It adds
geometry representations, scale status, algorithm/model identity, effective
configuration, execution environment, coordinate semantics, and optional
provenance to reconstruction run results. Existing 1.0 success validation and
ORB/SfM payload behavior remain unchanged; legacy runs remain readable with
`metadata=None`. No plugin framework or additional algorithm was added.

## Phase 3.6 model-independent architecture

The model-independent reconstruction architecture decision is documented in
[RECONSTRUCTION_ARCHITECTURE.md](RECONSTRUCTION_ARCHITECTURE.md). It identifies
concrete two-view/SfM/OpenCV coupling, proposes a canonical adapter boundary,
separates quality and artifact responsibilities, and defines future evaluation
availability semantics. This phase changed no runtime contracts or algorithms.

## Phase 3.5 integration verification

The complete geometric diagnostic path is implemented and verified: SfM
geometry computation, reconstruction contracts, SQLite history, API responses,
manifest/PLY artifacts, and frontend diagnostics. The quality gates reject false
pose and spatially concentrated synthetic scenes while exposing diagnostics for
both success and rejection. Artifact creation and persistence failures now have
explicit terminal reasons, and PENDING recovery remains the existing 15-minute
age-based limitation rather than a crash-recovery guarantee.

The repository is compatible with future scientific evaluation through stable
frame IDs, source payload hashes, explicit local optical-camera frames,
unknown-relative translation scale, algorithm versions, quality diagnostics, and
artifact provenance. No direct Saru integration or model-specific evaluation
surface was introduced.

## Phase 3.3 implementation

The approved `numpy==2.2.6` and `opencv-python-headless==4.12.0.88` packages
are available through Poetry extra `sfm`. Normal application imports remain
lazy and do not load NumPy/OpenCV. The CPU pipeline uses verified decoded pixels,
ORB, Hamming matching, RANSAC essential-matrix estimation, cheirality/positive
depth triangulation, reprojection quality gates, and content-addressed JSON/PLY
artifacts. Success claims require persisted verified artifacts.

## Phase 3.0 decision

The proposed first reconstruction milestone is calibrated two-view sparse SfM
on CPU. It produces relative-scale camera poses and triangulated sparse points,
not dense reconstruction, metric mapping, or neural rendering. The proposal
and approval gates for dependencies, data, artifact contracts, failure states,
and acceptance tests are documented in `docs/RECONSTRUCTION_STRATEGY.md`.
No proposed package was installed and no dataset/model was downloaded during
this planning phase.

## Phase 3.1 implementation boundary

Phase 3.1 implements reconstruction input preflight and run-status persistence
without a reconstruction algorithm or binary artifact store. Preflight verifies
the two image references, source payload integrity, supported metadata formats,
clock/timestamp compatibility, image dimensions, and calibration when available.
An optional decoder adapter may decode selected payloads; Pillow remains the
existing approved media decoder and is not an SfM implementation.

Unconfigured reconstruction runs persist an explicit `not_implemented` status
and `algorithm_not_configured` issue. They contain no geometry, points, camera
poses, or artifacts. The application state database migrates additively to
schema v3 with a `reconstruction_runs` table while preserving existing media
and quality records. No reconstruction-specific binary store or artifact
subsystem was added.

### Phase 3.2 assessment and Phase 3.3 execution plan

Phase 3.2 concludes that the first implementation should use CPU-only OpenCV
ORB with NumPy arrays and the existing Pillow decoder. No dependency or package
lock file may change until explicit implementation approval. The recommended
implementation order is:

1. **Contract tightening.** Add reconstruction configuration and diagnostics
   contracts if needed, with bounded feature and residual limits. Extend
   `ReconstructionFailureReason` rather than encoding algorithm details in free
   text. Keep the successful-result validation independent of any artifact store.
2. **Pixel adapter.** Add a reconstruction module that reads only the selected
   pair through `DatasetReader.read_payload`, invokes `ImageDecoder.decode`,
   verifies dimensions and decoder identity, and converts supported RGB8/MONO8
   bytes to the OpenCV/NumPy view without resizing or implicit orientation.
3. **Synthetic scene generator.** Generate seeded 640x480 textured, non-coplanar
   landmarks and exact pinhole views at runtime. It is test-only and must not
   introduce dataset or model downloads.
4. **Feature stage.** Implement bounded ORB detection and description with
   documented seed-independent parameters, maximum feature count, and descriptor
   limits. Preserve source pixel coordinates and observation IDs.
5. **Matching stage.** Use Hamming BF matching with ratio and mutual-consistency
   checks. Bound candidate matches and reject empty or degenerate match sets.
6. **Essential-matrix stage.** Undistort or normalize matched coordinates using
   camera intrinsics, estimate E with RANSAC, and retain the mask and inlier
   statistics. Start with a 1-pixel RANSAC threshold and report measured tuning.
7. **Pose stage.** Recover $R,t$ for all hypotheses and select a chirally valid
   solution with positive depth and bounded reprojection. Normalize baseline
   length to 1 and emit only `unknown_relative` translation scale.
8. **Triangulation stage.** Triangulate in the first-camera local frame. Filter
   non-finite coordinates, negative depth, duplicate correspondences, excessive
   reprojection residual, and points beyond a bounded physical range relative to
   unit baseline.
9. **Quality gate.** Require the documented initial counts, inlier ratio,
   median parallax, and median reprojection error. Return
   `insufficient_data` for low-content or degenerate geometry and `failed` for
   corrupt/numerical failures. Never return success unless geometry and all
   required artifact metadata exist.
10. **Artifact and history adapter.** Persist a JSON manifest and sparse PLY as
    application-owned content-addressed derived data only after the algorithm
    succeeds. Extend the state store additively; do not add a second persistence
    subsystem or place descriptors/artifacts in source datasets.
11. **API/UI integration.** Add pair/calibration selection and reconstruction
    run controls to the existing API/UI. Display status, algorithm/version,
    source hashes, quality counts, relative-scale label, issues, and artifact
    metadata. Do not add Three.js or browser reconstruction computation unless
    separately approved.
12. **Benchmark and regression closeout.** Record seeded correctness, CPU time,
    peak RSS, and failure matrices. Only declare reconstruction working after
    real synthetic pixels exercise the complete pipeline.

Starting numerical acceptance gates are:

- at least 100 features per image;
- at least 30 geometrically consistent inliers;
- at least 30 final triangulated points;
- minimum inlier ratio 0.30;
- median parallax at least 1 degree;
- median reprojection error at most 2 pixels;
- unit baseline normalized to length 1;
- finite, right-handed, and non-singular quality values;
- no successful run for identical views, pure rotation, planar scenes,
  mismatched calibration, fisheye, corrupt payloads, or missing/incompatible
  timelines.

These thresholds are starting hypotheses. Synthetic results must justify or
change them before they become release gates.

### Phase 3.3 test strategy

Add tests for synthetic two-view motion, one-image and duplicate-image rejection,
missing/corrupt payloads, mismatched calibration/dimensions/cameras, Brown-
Conrady coefficients, fisheye rejection, pure rotation, low-texture and low-
match cases, low-inlier and low-parallax cases, non-finite numerical results,
pose/point order, relative scale, source hashes, manifest/Ply hashes, state
migration preserving media/quality history, API reload, and frontend status.

Benchmark one 640x480 synthetic pair and report median/worst wall time and peak
RSS over repeated seeded runs on the observed 2-vCPU container. No GPU claim or
metric-scale claim is valid from this benchmark.
