# Phase 3.0 — Reconstruction Strategy and Baseline Selection

**Status:** Phase 3.3 implements the approved CPU-only calibrated two-view
ORB/SfM baseline. NumPy and OpenCV headless are installed only through the
optional `sfm` extra. No dataset or model weight is downloaded.

## Decision

Start with a CPU-only, calibrated, two-view sparse Structure-from-Motion (SfM)
pipeline using OpenCV ORB features, robust essential-matrix estimation, pose
recovery, and two-view triangulation. It must derive the result from decoded
source images at runtime; synthetic fixtures are for tests only. This is a
real sparse reconstruction, not dense stereo, a mesh, or neural rendering.

This is deliberately narrower than a complete COLMAP-equivalent pipeline. It
establishes feature-to-pose-to-3D behavior on two images, permits deterministic
small tests, and leaves incremental image registration, bundle adjustment,
dense reconstruction, and learned methods as later milestones.

## Existing Interfaces and Boundaries

| Concern | Existing interface | Phase 3 use / boundary |
| --- | --- | --- |
| Ordered inputs | `DatasetReader.iter_observations`, temporal queries, `FrameSequence`, and `iter_frame_sequences` | Select two distinct `image_frame` observations in one camera timeline; preserve IDs and source timestamps. |
| Calibration | `CameraCalibration` and `LensDistortion` | Require matching `camera_id` and exact image resolution. Use `intrinsic_matrix`; initially support `none` and `brown_conrady`, and reject fisheye explicitly. `camera_to_body` is not needed to estimate camera-only poses. |
| Source integrity | `DatasetObservation.payload`, `DatasetReader.read_payload` | Load only cataloged payloads; the reader verifies content-addressed path, byte size, and SHA-256. Never mutate source payloads. |
| Pixels | `ImageDecoder.decode(payload, ImageFrameMetadata) -> DecodedImage` | Use the approved Pillow decoder for RGB8/mono8, then explicitly produce grayscale pixels for ORB. `MediaPipeline.process_image` persists metadata only and does not return the pixel buffer; the reconstruction adapter must call the same decoder interface after verified `read_payload`, not pretend its media result contains pixels. |
| Quality and time | Dataset quality reports, `TimestampAssociation`, `ClockTimeline` | Use preflight findings as diagnostics, not proof of reconstructability. Require distinct frames and comparable timestamps from the same camera timeline; do not infer cross-clock alignment. |
| Geometry/evaluation | `RigidTransform`, `CameraPose`, `ScaleStatus`, `evaluate_trajectory` | Reuse matrix conventions and metrics where their semantics fit. `CameraPose` is specifically `T_world_camera` in the canonical `world_enu` frame and translations in meters; it cannot truthfully encode an arbitrary local, unit-scale-unknown SfM solution. |
| Persistence/API | `ApplicationResultStore`, dataset `/runs` routes | Keep derived results outside immutable dataset catalogs. Extend application-owned history additively and preserve existing media and quality records. |
| Frontend | `App.tsx` processing-results section | Add typed reconstruction status/history to the existing processing workflow. A 3D point/camera viewer is deferred; no reconstruction logic belongs in the browser. |

### Phase 3.0 architecture boundary

The reconstruction adapter consumes only existing interfaces:

1. `DatasetReader.iter_observations(ObservationKind.IMAGE_FRAME)` and
   `DatasetReader.iter_observations(ObservationKind.CAMERA_CALIBRATION)` for
   ordered source discovery.
2. `DatasetReader.get_observation` and `DatasetReader.read_payload` for one
   selected pair and one selected calibration; payload reads retain reader
   size/hash verification.
3. `ImageDecoder.decode(payload, ImageFrameMetadata) -> DecodedImage` for
   bounded pixels. `MediaPipeline` is not a pixel source: it persists metadata
   and does not return the decoded image buffer.
4. `ReconstructionInputSelection` and `SelectedImagePair` contracts for the
   validated request and source pair.
5. `ReconstructionAlgorithm.run(pair) -> ReconstructionRunResult` for the
   algorithm boundary. The implementation must be separable from HTTP and SQLite.
6. `ApplicationResultStore.record_reconstruction/list_reconstruction_for_dataset`
   for application-owned status and JSON metadata. Source datasets and payloads
   remain unchanged.

The adapter produces no `CameraPose` in `world_enu`: that contract requires
metric/world semantics and is not truthful for two-view monocular SfM. It
produces `RelativeCameraPose` entries with `unknown_relative` translation scale
inside a first-camera-local `camera_optical` frame. Existing `RigidTransform`
and trajectory/evaluation utilities remain available for later conversions and
external validation, but reconstruction must explicitly request any conversion.

### Minimal reconstruction artifact contract

The first implementation needs an additive, versioned reconstruction result
contract rather than overloading `CameraPose` or `Position3D`:

- Run identity, dataset ID, ordered source frame IDs and payload SHA-256 hashes,
  calibration ID, algorithm/version/configuration, and status/error details.
- A stable local-frame ID whose origin and axes are the first camera's
  `camera_optical` frame. Camera 0 is identity; subsequent entries are
  `T_local_camera` rotations and translations in **relative units**.
- Sparse 3D points in that same local frame, with explicit relative-scale
  status. Their coordinates are not meters. Keep the 2D correspondence and
  reprojection summary needed to audit the solution; do not persist ORB
  descriptors unless a later use case justifies their size.
- Input counts, inlier counts, triangulated/filtered point counts, median
  parallax, reprojection-error summary, and artifact digests.

Use the existing transform direction convention (`T_destination_source`) and
camera optical axes (X right, Y down, Z forward). The first camera defines a
local frame, not ENU. OpenCV pose recovery gives a mapping from camera 1
coordinates to camera 2 coordinates; invert it to report `T_local_camera2`.
Normalize the recovered baseline to length 1 and mark all translations and
points `relative`; there is no metric scale without an external baseline,
depth, or other approved measurement.

Persist a JSON manifest and sparse point-cloud artifact (PLY is the initial
candidate) under application-owned, content-addressed result storage, separate
from original dataset payloads. Add a reconstruction-run table through a
versioned migration of the application state database; do not rewrite or
replace `media_runs` or `quality_reports`. Add reconstruction-specific API
listing/artifact access while retaining the existing `/runs` behavior for
media history. The frontend can reuse its processing-results workflow and
render the sparse points and two camera frusta in a Three.js viewer; label the
view as local and relative-scale. Missing, failed, and insufficient-data runs
must be visible without an artifact.

## Candidate Comparison

| Candidate | Contracts and CPU/GPU/memory | Dependencies, licensing, repeatability, and tests | Decision |
| --- | --- | --- | --- |
| Classical internal SfM: ORB, essential matrix, pose, triangulation | Fits verified image payloads, calibration, timestamps, and camera optical convention. Two 640x480 views are practical on CPU and need bounded image buffers and feature arrays; benchmark peak RSS on this 2-vCPU container before setting limits. No GPU is required or claimed. | OpenCV and NumPy are the only proposed new Python packages. OpenCV ORB has no model checkpoint. Seed OpenCV's RNG and pin algorithm parameters. A generated textured non-coplanar scene can exercise the complete pipeline without a large dataset. | **Select** for the first, strictly two-view sparse milestone. |
| COLMAP / pycolmap | Mature incremental SfM, mapping, and optional dense MVS; CPU sparse runs are feasible for small scenes, but whole-dataset mapping and MVS have higher, dataset-dependent memory and runtime. CUDA is optional in some builds and must not be assumed available. | External executable or Python binding adds substantial build/package and output-adapter surface. COLMAP is BSD-3-Clause; verify exact binary/build and pycolmap versions when separately proposed. External outputs need conversion to current image IDs, frame semantics, and relative-scale artifact. It is an excellent later oracle/benchmark. | **Defer as an optional reference backend**, not a required first runtime. |
| Learned matching (for example LightGlue/SuperPoint) | Could improve difficult correspondences but still needs calibrated geometry and triangulation. CPU may be slow; memory depends on resolution and feature count. CUDA is unavailable in this container, and the host RX 5700 XT is not exposed here; no CUDA/ROCm support is inferred. | Adds a framework, model code, checkpoints, model-cache policy, and model/checkpoint license review. Upstream code and weights may have different terms. Small synthetic fixtures are possible, but repeatability depends on exact weights, preprocessing, runtime, and device. | **Defer** until a concrete checkpoint, license, CPU benchmark, and supported backend are approved. |
| Learned reconstruction / neural scene (DUSt3R, MASt3R, VGGT family) | Produces richer geometry but may consume substantial RAM/VRAM and CPU time; no realistic performance promise is possible on the current two-vCPU, memory-constrained container. The visible environment has no enumerated GPU. | Large framework/model dependency surface and checkpoint terms; determinism and device parity need validation. Weights must not be downloaded in this phase. | **Reject for the first baseline**; reconsider as a separately gated research experiment. |
| Incremental internal reconstruction | Register additional views against a growing sparse map using PnP, outlier checks, and later bundle adjustment. Reuses the same calibrated image contracts and CPU execution. | Can be tested by adding one or two synthetic views, without a complete drone recording. More state, failure modes, and optimization requirements than a two-view initializer. | **Next extension after two-view acceptance**, not part of milestone 1. |

The local container currently exposes 2 vCPUs and 7.8 GiB total RAM (about
1.2 GiB available at inspection); no GPU device was enumerated. These are
container observations, not a statement about host hardware capability. The
Phase 0 document's RX 5700 XT report is historical and does not prove that the
device is available to this process. The selected implementation must remain
CPU-only and memory-bounded; benchmark actual peak memory before increasing
image limits. The selected OpenCV wheel is intended for CPU use; no GPU
acceleration claim is in scope.

## First Implementation Milestone: Calibrated Two-View Sparse SfM

### Inputs and quality gate

- Exactly two distinct RGB8 or MONO8 image-frame observations from one camera,
  with verified payloads, distinct capture times, and one comparable camera
  clock timeline. Start with a two-image sequence; do not require a complete
  flight or drone telemetry.
- One valid `CameraCalibration` for that camera and exact image resolution.
  Use the calibrated intrinsics and supported distortion model; reject missing,
  mismatched, or unsupported calibration rather than guessing focal length or
  distortion.
- Images should be sharp enough to yield at least 100 ORB keypoints each,
  with overlapping static scene content. Accept a pair only when robust pose
  recovery retains at least 30 geometrically consistent inliers and sufficient
  parallax (initial target: median at least 1 degree). These are explicit,
  configurable starting thresholds, not universal image-quality guarantees.
- Require a non-degenerate triangulated set, positive depth in both cameras,
  and bounded reprojection error (initial target: median at most 2 pixels).
  Report measured values and tune thresholds against fixtures before declaring
  them stable.

### Computation and outputs

1. Decode verified bytes with the existing decoder interface; convert to
   grayscale without silently resizing or changing camera intrinsics.
2. Detect bounded ORB features, match binary descriptors with Hamming distance
   and a documented ratio/mutual-consistency filter, and retain source pixel
   coordinates and observation IDs for every correspondence.
3. Undistort matched points according to calibration; estimate the essential
   matrix robustly, recover relative rotation/translation, and reject
   degenerate or low-parallax pairs.
4. Triangulate in the first-camera local frame. Filter non-finite points,
   negative depth, duplicate correspondences, and points over the reprojection
   threshold. No dense depth, mesh, global bundle adjustment, or neural
   rendering is produced.
5. Save a successful sparse artifact and auditable manifest as described
   above. State explicitly `relative` scale. Never call it metric or ENU.

### Failure states

Return explicit `not_available` for missing approved dependencies or unsupported
pixel/calibration modes; `insufficient_data` for too few images, features,
matches, inliers, overlap, or parallax; and `failed` for corrupt/integrity-
failing inputs or numerical/algorithm errors. Include stable error codes and
diagnostic counts. Do not persist a success artifact for any failure state.
Existing media decode failures remain media failures and retain their existing
history behavior.

### Acceptance criteria

- Deterministic generated tests exercise actual decode, feature extraction,
  matching, robust pose recovery, and triangulation from image pixels; no
  expected point cloud or pose is injected into the algorithm.
- A seeded, non-coplanar synthetic scene with known camera motion yields a
  nonempty sparse point set, correct relative pose direction, positive depth,
  and reprojection error within the documented test tolerance. Compare geometry
  up to the expected monocular scale ambiguity.
- Tests reject blank/low-texture, identical-view, planar/degenerate, mismatched
  calibration, unsupported distortion, and insufficient-parallax inputs with
  explicit statuses and no output artifact.
- Tests verify bounded processing of only the selected pair, stable source
  hashes, manifest/artifact hashes, application-state migration preserving
  existing media and quality records, API reload/listing, and frontend display
  of sparse points, camera poses, scale, and failures.
- Record CPU time and peak RSS for the two-view fixture. No real-time, GPU, or
  metric-accuracy claim is part of acceptance.

## Dataset and Benchmark Strategy

| Candidate | Source and size | Calibration / ground truth | License and restrictions | Deterministic tests / approval |
| --- | --- | --- | --- | --- |
| Generated synthetic fixture | Built at test time from seeded 3D landmarks and two or more pinhole camera views; target 640x480. No external images or download. | Exact intrinsics and generated camera poses are known. | No third-party dataset terms; repository terms apply if fixtures are persisted or distributed. | Best first regression fixture. No download approval; approve the fixture implementation as part of the code milestone. It must still run the real image pipeline. |
| TUM RGB-D `freiburg1_xyz` | [TUM RGB-D dataset](https://vision.in.tum.de/data/datasets/rgbd-dataset/download); about 800 RGB frames at 640x480, plus depth. | Camera calibration and reference trajectory are provided; confirm the selected files' timestamp/pose association before evaluation. | Dataset is commonly published under CC BY-NC-SA 3.0; verify the current source terms and exact subset before use. Non-commercial, attribution/share-alike conditions apply; do not redistribute/bundle without approval. | Useful small external validation after synthetic tests. Downloading and processing require explicit approval; no access/download occurred for this decision. |

Do not use external ground truth to tune the synthetic unit tests. First obtain
approval for TUM download and use; record the exact archive, source URL,
license notice, and selected frame subset in a dataset manifest. No datasets,
checkpoints, or large binaries were downloaded for Phase 3.0 planning.

## Phase 3.4 validation and artifact access

Phase 3.4 independently verifies geometry over multiple deterministic seeds and
adds secure reconstruction artifact retrieval. Successful runs expose only
manifest and PLY links backed by content-addressed SHA-256 payloads. Downloads
require a matching dataset/run/artifact SHA-256, reject failed/rejected runs,
and verify payload size and digest before serving. The browser remains read-only
and does not contain reconstruction or 3D-viewer logic.

Measured synthetic values are recorded in `TEST_HISTORY.md`. Point alignment
must use an explicit similarity transform; it must not be used to hide pose or
rotation errors. Brown-Conrady coefficients are handled through the calibration
contract and OpenCV undistortion; fisheye remains unsupported.

## Phase 3.2 implementation assessment

### Phase 3.1 audit conclusion

The additive implementation boundary is suitable as a foundation for Phase 3.3.
The strict selection contract requires exactly two distinct image IDs. Preflight
uses `DatasetReader`, verifies cataloged payload integrity, optionally decodes
through `ImageDecoder`, checks RGB8/MONO8 support, compares declared and decoded
resolution, checks shared camera identity and resolution, checks comparable source
clock timelines, and resolves/calibrates the camera. Terminal results are
persisted separately in application-state schema v3 and exposed beside the existing
media/quality history. An unconfigured algorithm always returns
`not_implemented` and can never contain geometry or artifacts.

The audit identified and corrected status precedence: corrupt, missing, or
integrity-failing sources now map to `failed` rather than being masked by
insufficient calibration. Independent missing-calibration findings remain
visible, and unavailable capabilities map to `not_available`.

Remaining Phase 3.1 gaps are test-oriented: add fixture coverage for one missing
payload, SHA-256 mismatch, mismatched camera/calibration, same-camera resolution
mismatch, unsupported Brown-Conrady coefficient count, noncomparable clocks,
out-of-order timestamps, and explicit algorithm success rejection for a
misconfigured adapter. The API and frontend should also gain explicit browser
coverage for reconstruction status/history in Phase 3.3.

### Recommended architecture

The recommended baseline is OpenCV's CPU implementation of ORB, Brute Force
Hamming matching, ratio/mutual matching, normalized DLT essential-matrix
estimation with RANSAC/LMEDS, pose recovery, and two-view triangulation.
NumPy is a mandatory implementation dependency of the array and linear-algebra
surface. `opencv-python-headless` is the algorithm dependency; GUI/OpenGL
modules are not required. The existing Pillow decoder should remain the source
for bounded pixel bytes, then convert or pass the supported RGB8/MONO8 buffer to
OpenCV. Do not resize or alter decoded pixels while claiming the calibration is
valid for the original resolution.

The reference implementation option is viable only as a correctness oracle or
small synthetic unit module. Implementing reliable 8/32-bit feature detection,
descriptor matching, essential-matrix 5-point or 8-point solving, RANSAC,
SVD-like null-space recovery, and triangulation without NumPy/OpenCV would duplicate
large, numerically sensitive subsystems and is not maintainable as the baseline.
A pure-Python reference may cover a tiny generated point set where features are
caller-provided, but it must not be sold as ORB/SfM and must not replace OpenCV
for real image data.

### Hardware and runtime assessment

Observed runtime: Linux 6.8 Azure VM, Ubuntu-family userland, Intel Xeon Platinum
8370C, 2 logical CPUs, 7.8 GiB RAM with about 3.4 GiB available during
inspection, and no compute GPU exposed to the process. `/dev/dri/card0` and a
virtual display are not evidence of supported GPU compute. No CUDA or ROCm
runtime support should be assumed. Poetry selected Python 3.12.3; Pillow
13.0.0 is installed; NumPy, OpenCV, SciPy, Torch, Three.js, and reconstruction
native dependencies are absent.

The baseline is therefore CPU-only, bounded to two selected images and one
`640x480`-class fixture. Production limits must be calibrated by measured peak
RSS and wall time, not copied from the container's total memory.

### Dependency proposal, not implementation approval

| Package | Proposed exact constraint | Install state | Classification | License/distribution decision |
| --- | --- | --- | --- | --- |
| `numpy` | `numpy==2.2.6` | Not installed | Mandatory only for reconstruction extra | BSD-3-Clause; native CPython/Linux wheel; core arrays and linear algebra. Optional extra, not core. |
| `opencv-python-headless` | `opencv-python-headless==4.12.0.88` | Not installed | Mandatory for proposed ORB baseline | Apache-2.0 project with bundled-native-wrapper distribution notices; headless wheel, CPU backend. Optional `reconstruction` extra, not core. |
| Pillow | `pillow==13.0.0` | Installed | Mandatory for existing still decoding | Existing approved media extra. Keep in `media`; also reuse by reconstruction. |
| Three.js | `three==0.180.0` only | Not installed | Optional frontend viewer | MIT; separate later UI approval. No 3D viewer dependency should be added in 3.3 unless explicitly approved. |

SciPy, Torch, PyTorch GPU wheels, COLMAP, pycolmap, FFmpeg/PyAV, and model
weights are not required for the first baseline and should not be introduced.
No package or lock-file change is approved in this phase.

### Geometric acceptance requirements

The implementation must use $T_{destination source}$ transforms, camera optical
axes (X right, Y down, Z forward), and the first camera as the local frame origin.
The first camera pose is identity; camera two uses $T_{local,camera2}$. The
translation vector is normalized to unit length and marked `unknown_relative`;
points remain `relative_unknown_scale`. Never report meters or `world_enu`.

Required calculations and starting gates:

- Normalize pixel coordinates to calibrated camera coordinates and undistort
  Brown-Conrady or use none distortion consistently. Reject fisheye.
- Estimate $E$ in calibrated normalized coordinates; enforce $E^T E$ numerical
  decomposition expectations and $
\det(E)=0$, with RANSAC geometric threshold starting near $1.0$ pixel.
- Recover $(R,t)$ from the four possible solutions and select the cheirally
  valid solution with positive depths and bounded reprojection error.
- Normalize $\lVert t \rVert=1$ and apply the same scale to triangulated points.
- Median parallax should be at least `1.0` degree initially.
- Median inlier reprojection error should be at most `2.0` pixels initially.
- Keep at least `30` geometric inliers and at least `30` filtered triangulated
  points; these are initial acceptance gates, not permanence promises.
- Reject essentially identical views, low or repeated texture, pure rotation,
  planar degeneracy, rank-deficient matching, and relative-pose ambiguity.
- Minimum inlier ratio starts at `0.30` of candidate correspondences, subject to
  synthetic calibration and should be treated as a configurable gate.
- Reject non-finite points, negative depth, excessive depth, duplicate points,
  and points beyond the reprojection threshold.

## Dependency Approval Proposal

All entries below are proposals only. The Python additions should live in an
optional `reconstruction` extra, not in the default application dependency
set. They are required only when the SfM feature is installed. Versions are
exact proposal pins, not a completed compatibility certification.

| Package / version | Classification | Python / platform / GPU | License | Why current dependencies are insufficient | Gate |
| --- | --- | --- | --- | --- | --- |
| `numpy==2.2.6` | Python runtime; optional `reconstruction` extra; mandatory for this backend | Python 3.12; Linux x86_64 wheel expected; CPU-only use; no GPU needed | BSD-3-Clause | Current geometry and contracts intentionally use the standard library; they provide no image arrays, descriptor storage, or numerical array operations. | Requires explicit approval; do not add/install before it. |
| `opencv-python-headless==4.12.0.88` | Python runtime; optional `reconstruction` extra; mandatory for this backend | Python 3.12 Linux wheel expected; CPU ORB/calib/geometry path; CUDA not assumed or claimed | OpenCV project Apache-2.0; Python wheel wrapper MIT (verify bundled notices for the chosen wheel) | Pillow only decodes still images; the repository has no feature detector, descriptor matcher, robust essential-matrix estimator, or triangulator. | Requires explicit approval; verify wheel ABI, license notices, CPU behavior, and measured memory before locking. |
| `three==0.180.0` | Frontend runtime; mandatory only for the proposed 3D reconstruction viewer | Browser WebGL; no Python/GPU compute dependency; may use browser software rendering | MIT | Current React frontend has no 3D renderer; a point cloud and camera frusta need a real 3D scene, not a misleading 2D reconstruction mock-up. | Requires explicit approval before adding to `frontend/package.json` or lockfile. |
| `@types/three==0.180.0` | Frontend development-only types | TypeScript; no runtime or GPU requirement | MIT | Needed to type the proposed Three.js viewer in the existing TypeScript application. | Requires explicit approval alongside Three.js. |

The already-approved Pillow 13.0.0 `media` extra is reused for image decoding;
it is not a new dependency proposal. SciPy, PyTorch, COLMAP, pycolmap, Ceres,
Open3D, FFmpeg/PyAV, and model weights are not required for this milestone.
Do not install or add any proposed dependency until the user explicitly
approves the relevant packages and optional UI viewer.

## Phase 3.0 approval gate

Phase 3.0 approves the strategy, not the baseline implementation. Before
Phase 3.3 code begins, explicit approval must cover:

- adding `numpy==2.2.6` and `opencv-python-headless==4.12.0.88` to an optional
  `reconstruction` extra;
- use of CPU-only ORB and RANSAC essential-matrix behavior for this baseline;
- initial feature/count/parallax/reprojection thresholds as starting gates;
- synthetic fixture generation and the exact license notice for repository fixtures;
- creation of PLY and JSON manifest application-owned artifacts; and
- whether to expose `three` and a reconstruction 3D viewer, which remains deferred.

No package lock, source dataset, model checkpoint, binary executable, or
frontend 3D dependency is approved merely by this document.

## Risks and Open Decisions

- Two-view monocular translation and point depth have arbitrary scale; no
  metric result is possible without an approved scale source.
- The core contracts do not currently model arbitrary local frames or
  unitless relative translations. Implement the additive reconstruction
  artifact contract before persisting SfM output; do not relabel it as
  `world_enu` or meters.
- The current media pipeline returns decode metadata, not decoded pixels.
  Reuse verified reader payloads and the decoder interface, with explicit
  memory bounds; consider a shared bounded pixel-access abstraction only if
  implementation shows duplication.
- ORB two-view geometry is sensitive to blur, repeated texture, planar scenes,
  rolling shutter, motion blur, and low baseline. Report degeneracy instead of
  manufacturing points. The first baseline does not promise robustness on
  arbitrary drone footage.
- Current development container resources are constrained and GPU visibility
  is unverified. Keep CPU as the only supported backend and collect measured
  time/RSS before raising limits. RX 5700 XT support remains an independent,
  unverified host question.
- The TUM license and exact sequence contents must be rechecked at the source
  before download/use. External benchmark approval is separate from code and
  dependency approval.
- Decide after the two-view tests whether the next increment is incremental
  PnP registration and bundle adjustment or COLMAP interoperability. Learned
  methods remain a separate model/license/backend decision.

## Phase 3.5 integration verification

The positive-depth support ratio, first/second inlier spatial-bin counts, and
first/second inlier convex-hull area ratios are calculated by the calibrated
SfM geometry pass, copied into `ReconstructionQuality`, persisted in
`reconstruction_runs.result_json`, returned by the API, and rendered in frontend
run history. Rejected runs retain these diagnostics while storing no points,
camera poses, or downloadable artifacts.

Synthetic success and false-pose/spatial-concentration rejection are verified
through API and Chromium Playwright tests. This evidence does not certify
reconstruction accuracy on real drone imagery. A stale PENDING run is recovered
only after the existing grace period into an explicit interrupted-run failure;
there is no stronger process/crash transaction guarantee. Artifact creation
cleans newly-created payloads on failure, and persistence failure cleanup removes
only unreferenced content-addressed payload digests so shared artifacts remain
intact.

Stable source observation IDs and payload hashes, ordered feature correspondences,
local-camera pose semantics, unknown-relative translation scale, and run-local
algorithm/configuration metadata remain compatible with later scientific
evaluation. No Saru-specific adapter or metric has been added.