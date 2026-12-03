# DRONE LAB 3.0 — Phase 0 Technical Architecture and Feasibility Decision

**Status:** Decision document for architecture approval  
**Scope:** Phase 0 only — no implementation or dependency installation performed  
**Date:** 2026-12-01

> Historical proposal, not a current repository inventory. The statements
> below that the workspace was empty and that paths/frameworks were selected
> describe the Phase 0 snapshot. Subsequent implementation uses the repository
> layout and narrower offline feature set documented in `README.md` and
> `IMPLEMENTATION_PLAN.md`; proposed React Three Fiber, model, drone, and
> reconstruction components are not thereby implemented.

## 1. Executive decision

Build DRONE LAB 3.0 as a modular monorepo with:

- a versioned Python research package at `research/drone3d`, independently runnable and installable;
- FastAPI and WebSockets as the single application backend;
- React/TypeScript/Vite with React Three Fiber as the single frontend;
- a shared Pydantic contract package rather than duplicated Python or frontend model types;
- C++20 native modules only for measurable, profile-supported hot paths;
- SQLite for initial local metadata, Parquet for experiment tables, Zarr for chunked numerical arrays, and standard 3D export formats;
- CPU correctness as the baseline and hardware acceleration as an optional backend;
- AMD Radeon RX 5700 XT (`gfx1010`) capability reporting without claiming an official ROCm/PyTorch acceleration path;
- CPU-only and classic OpenCV/COLMAP processing as the guaranteed baseline;
- experimentally supported or vendor-supported GPU acceleration only after an implementation and compatibility test has proven actual benefit;
- COLMAP and a single carefully selected, realistically sized learned reconstruction baseline for the first scientific phase;
- no mandatory Docker, Rust, NVIDIA dependency, live neural flight control, or large-checkpoint download in Phase 1.

The workspace is currently empty and has no Git repository, existing implementation, or reusable source code. The architecture below therefore starts from a greenfield Phase 1 structure, while keeping all future modules independent and integrated through documented interfaces.

## 2. Phase 0 environment report

| Area | Observed environment / assessment |
|---|---|
| OS | Ubuntu 24.04.3 LTS (Noble), Linux kernel 6.8.0-142-generic, x86_64 |
| CPU | Intel Xeon E3-1231 v3, 4 cores / 8 threads, AVX2 |
| Memory | 15 GiB RAM, 4 GiB swap |
| Storage | 98 GiB root volume, approximately 57 GiB available |
| GPU | AMD Radeon RX 5700 XT, Navi 10 / gfx1010, approximately 8 GiB VRAM, PCI 1002:731f, `amdgpu` loaded |
| NVIDIA/CUDA | Not present: no NVIDIA GPU, `nvidia-smi` absent, no `nvcc` detected |
| Existing toolchain | Python 3.12.3 present; GCC/G++, CMake, Ninja, Node/npm, uv, Docker/Podman, and FFmpeg are not currently available in the command environment |
| Existing Python packages | No PyTorch, OpenCV, NumPy, FastAPI, pytest, Open3D, or COLMAP packages detected |
| Repository | Directory empty; no Git history or implementation to preserve |

### GPU compatibility conclusions

- The RX 5700 XT is a Navi 10 / `gfx1010` consumer AMD GPU. It must not be described as an officially supported ROCm/PyTorch GPU for this platform without a version-specific ROCm compatibility decision from the selected vendor stack.
- Official support is treated conservatively: PyTorch CPU, OpenCV CPU, COLMAP CPU/sparse and the application stack are the only supported baseline GPU-independent paths.
- CUDA, cuDNN and TensorRT are not applicable to this workstation and must remain optional future paths for NVIDIA hardware.
- A ROCm build, a community-provided AMD/HIP build, or an externally patched PyTorch build may be investigated experimentally later. Such a path does not affect the supported architecture and must fail safely to CPU if unavailable.
- No inference acceleration claim may be made without an installed backend test, model warm-up, correctness comparison and measured VRAM/RAM usage. A GPU-visible device is not evidence of working model kernels or good performance.
- Vulkan/ONNX/DirectML-style alternatives are also future experimental options, not Phase 1 dependencies.
- 15 GiB RAM and 57 GiB free disk require bounded in-memory workloads and external storage for datasets and checkpoints. 8 GiB VRAM must not be assumed to be sufficient for a neural window, even if it is numerically possible to load.
- The guaranteed workstation benchmark is CPU-only. Desktop GPU observations must never be presented as Jetson, NVIDIA or edge-hardware performance.

### Hardware compatibility policy

| Class | Policy | Status on RX 5700 XT |
|---|---|---|
| CPU | NumPy/OpenCV/PyTorch CPU, classical VO, COLMAP CPU where usable | Guaranteed baseline |
| Official vendor GPU | A GPU backend published and documented for this exact OS, kernel, driver and GPU | None established by Phase 0 |
| ROCm/PyTorch | Official PyTorch/ROCm package and official GPU-support list | Not assumed; `gfx1010` is not to be marked supported |
| Experimental AMD/HIP | Community or patched build requiring kernel/driver compatibility validation | Allowed only as isolated, opt-in research backend |
| Vulkan/OpenVINO/ONNX Runtime GPU | Separate backend requiring runtime-specific validation | Not approved as a baseline in Phase 0 |
| CUDA/TensorRT | NVIDIA-only stack | Unsupported and not applicable |

The platform must detect backend capabilities at runtime and expose `cpu`, `available_gpu`, `experimental_gpu` or `unsupported_gpu` status separately from the reconstruction model's configured backend.

## 3. Recommended final software stack

### 3.1 Python runtime and packages

| Component | Decision | Justification |
|---|---|---|
| Package/runtime manager | `uv`, virtual environments, `pyproject.toml`, `uv.lock` | Fast, reproducible environment and workspace package support |
| Python | 3.12 initially, provided all scientific/native dependencies support it | Ubuntu-native Python 3.12 baseline; final lock still requires compatibility validation |
| ML framework | PyTorch CPU baseline; no AMD GPU acceleration promised in Phase 1 | The 8-core-thread CPU and CPU-only package guarantee reproducible correctness; any ROCm/AMD backend remains separately opt-in |
| Video | FFmpeg/PyAV | Broad H.264/container support and separable decoding |
| Scientific stack | NumPy, SciPy | Public contract support, geometry, alignment and trajectory utilities |
| CV baseline | OpenCV | Essential, broadly available image processing, optical flow and calibration |
| Deep-learning vision helpers | Kornia, torchvision only where compatible | Selective use; avoid duplicate implementations |
| Offline reference | COLMAP/pycolmap | Strong classical SfM/MVS reference and broad evaluation ecosystem |
| Geometry/optimization | SciPy baseline, Eigen/Sophus through native bindings later, Ceres for native BA, GTSAM only for VI fusion | Start with small dependencies and add mature optimizers only at the point of use |
| 3D processing | Open3D initially, PCL excluded from the baseline | Open3D covers point clouds, voxel operations and mesh operations with less dependency complexity |
| Backend | FastAPI, Pydantic, AsyncIO, WebSockets | Typed services and real-time event delivery |
| Configuration | Hydra for research, Pydantic for application contracts | Separates scientific experiments from API configuration |
| Evaluation | pytest, benchmark scripts, Parquet, Zarr | Reproducible unit and scientific benchmarking |
| Experiment tracking | MLflow optional shared service, after the local data core exists | It must not become a second source of project truth |

### 3.1.1 PyTorch and ROCm execution policy

**Official supported baseline:**

- Install and validate a CPU-only PyTorch build only after Phase 1 approval.
- Use CPU execution for model correctness, reconstruction correctness and scientific reproducibility.
- Declare GPU support only from an exact, tested runtime combination.
- CUDA and TensorRT are unavailable and are not installable alternatives for the present AMD machine.

**Official ROCm path:**

- A ROCm/PyTorch integration will not be claimed unless a specific PyTorch wheel or source build explicitly supports the Ubuntu 24.04 kernel, driver combination and AMD RX 5700 XT / gfx1010 in the official vendor support matrix.
- Phase 0 finds no basis to designate the RX 5700 XT as officially supported. Therefore official support status is **not established**, not the same as experimentally known to fail.

**Experimental AMD/HIP workaround:**

- May be tested later in an isolated environment if a documented build exists for the exact kernel, Mesa/amdgpu or ROCm stack and gfx1010.
- Must use the same model adapter and contract as CPU execution.
- Must include a CPU-versus-GPU accuracy check and latency/memory measurement.
- Must be clearly labeled experimental and never enabled by default.
- Unsupported kernels or missing operators must fall back to CPU or another tested backend; silent partial GPU execution is prohibited.

**CPU fallback architecture:**

- Every model must declare backend support (`cpu`, `cuda`, `rocm`, `onnxruntime`, `openvino`, and future backends) and a default CPU backend.
- Backend selection occurs outside the model's geometry interface.
- OOM, unsupported operator, unavailable device and kernel initialization failures must result in explicit status and a configured fallback, not an application crash or silently mixed backend execution.
- The application, API, CLI and all contract tests must pass when no GPU is visible.

### 3.2 C++20 native layer

Use C++20 only for a profile-identified need:

- SE3/Sim3 and coordinate-frame invariants;
- Eigen/Sophus geometry primitives;
- Ceres for bundle adjustment after the Python baseline is validated;
- native high-throughput point-cloud operations;
- pybind11 bindings for public, versioned APIs;
- CMake + Ninja, dependency strategy defined in `CMakePresets.json`.

A native implementation is not justified merely because C++ is faster in principle. It must show a repeatable benefit or provide an algorithm unavailable through the Python baseline.

### 3.3 Frontend

| Component | Decision | Justification |
|---|---|---|
| Language/framework | TypeScript, React, Vite | Modern, typed, maintainable frontend with strong ecosystem |
| 3D visualization | Three.js, React Three Fiber, Drei | One digital-twin implementation and reusable scene primitives |
| State | Zustand | Small and explicit application state model |
| UI | Tailwind CSS, shadcn/ui | Fast, consistent engineering workstation interface |
| Charts | Establish after selecting data shapes; preferred lightweight typed chart library | No charting dependency is justified until benchmark and telemetry contracts exist |

The frontend will consume REST and WebSockets only and will never import internal reconstruction implementations.

### 3.4 Runtime boundaries

- **Drone I/O service:** Tello UDP commands, telemetry, video/H.264, recording and diagnostics.
- **Recording pipeline:** complete data capture independent of reconstruction.
- **Inference pipeline:** bounded, lossy, timestamp-preserving reconstruction processing.
- **Application API:** project, model, dataset, experiment and reconstruction orchestration.
- **Research package:** direct Python/CLI operation without FastAPI or React.
- **Event bus:** application-internal async queues; no unbounded queue is permitted.

## 4. Programming language allocation

| Language | Primary responsibility |
|---|---|
| Python | Orchestration, PyTorch, models, adapters, dataset/evaluation pipelines, FastAPI services, CLI |
| C++20 | Profiled hot paths, geometry, native optimization, native mapping/VO, pybind11 bindings |
| TypeScript | Frontend, workspaces, digital twin, charts and application APIs |
| SQL/DDL and config formats | SQLite schema, Pydantic schemas, YAML/Hydra configuration |

Rust is rejected as a baseline language. Tauri/Rust will be reconsidered only if native desktop packaging produces a measurable requirement not served by the web desktop shell.

## 5. Library compatibility assessment

| Dependency | Initial status | Required compatibility test |
|---|---|---|
| PyTorch | Not installed | CPU wheel for Python 3.12; optional future experimental HIP/ROCm build with exact kernel, amdgpu, Python and gfx1010 validation; CUDA/TensorRT excluded |
| OpenCV | Not installed | FFmpeg/H.264 decoder, camera calibration, optical flow and NumPy ABI |
| COLMAP | Not installed | Linux package/build, CUDA optional, CPU MVS feasibility, CLI and pycolmap API |
| PyAV | Not installed | FFmpeg library ABI and standard Tello H.264 stream handling |
| Open3D | Not installed | Python 3.12 wheel, NumPy ABI, CPU rendering and point-cloud operations |
| Eigen/Sophus/Ceres | Not installed | CMake presets, compiler and ABI compatibility |
| FastAPI/Pydantic | Not installed | Python 3.12 and Pydantic v2; lock exact versions |
| React ecosystem | Not installed | Node LTS, Vite, R3F and Three.js versions |

No dependency version may be selected as the newest available by default. The compatibility matrix must be completed after approval and before installation.

## 6. Model compatibility matrix

| Candidate | Initial role | Status and constraint |
|---|---|---|
| COLMAP | Offline classical reference | Preferred first baseline; CPU mode is required and must be supported before any GPU-accelerated variant |
| OpenCV VO/ORB-SLAM-class baseline | Streaming classical baseline | Preferred first streaming implementation; small memory footprint and CPU-capable |
| Depth Anything family | Optional depth postprocessor | Consider only a small/medium checkpoint with CPU smoke-test feasibility and license approval; depth alone does not establish pose or metric scale |
| DUSt3R | Offline learned candidate | Deferred until license/checkpoint size and CPU/window memory are independently measured; not a streaming baseline |
| MASt3R | Offline/learned candidate | Deferred due to likely multi-frame/memory requirements and licensing/integration cost |
| VGGT | Offline/learned candidate | High-priority later test only if a reproducible implementation and checkpoint fit bounded RAM/VRAM policies; not assumed suitable for low-latency streaming |
| VGGT-Ω | Future streaming candidate | Deferred; require a suitable implementation, license, window semantics and streaming benchmark |
| MASt3R-SLAM/VGGT-SLAM | Later streaming candidates | Deferred until base models and a classical streaming baseline are stable |

### Large checkpoint policy

- The 57 GiB free disk and 15 GiB RAM are not sufficient as a general download target for multiple large model families. Checkpoints must be placed in an explicitly configured cache outside Git and outside the application default data folder unless external storage is configured.
- Checkpoints are not downloaded by Phase 1 and no weights are bundled in source control.
- Before a checkpoint is approved, document exact archive size, decompressed disk size, parameter count, RAM, VRAM, CPU peak memory, license, input size, window size and batch size.
- The platform must support partial cache availability and model validation at startup. A missing checkpoint is a normal state and must not prevent CPU/classical operation.
- Small or medium checkpoints are required for initial learned smoke tests. Multi-gigabyte models are not approved merely because the 8 GiB RX 5700 XT is installed: loading plus activations plus reconstruction maps may exceed available memory.
- CPU execution of learned models may be prohibitively slow. Such models remain benchmark candidates, not real-time claims, until latency percentiles prove otherwise.

No model checkpoint will be downloaded during Phase 0.

## 7. Tello integration assessment

The standard Ryze Tello exposes the documented SDK command interface, not a guaranteed synchronized high-frequency IMU feed.

### Supported integration assumptions to validate

- Control commands and responses use UDP command port 8889.
- State reporting uses UDP 8890 when SDK reporting is active.
- H.264 video is consumed through UDP 11111; exact receiving behavior depends on SDK/version and network configuration.
- Recording must decode from the video stream while preserving an independent complete recording path.

### Fields to distinguish

- measured/observed frame timestamps;
- Tello-reported estimates such as altitude, speed and battery;
- externally calculated velocity or position;
- visual odometry estimates;
- reconstructed poses;
- AI predictions.

### Safety restrictions

- explicit takeoff and landing confirmation;
- independent emergency stop;
- command allowlist and validation;
- last-message timeout and reconnect handling;
- default simulation mode for development;
- no ML output may directly generate flight commands.

The exact SDK and firmware compatibility, UDP field set, update rate and H.264 behavior remain open hardware verification items.

## 8. Performance and hardware risk assessment

| Risk | Likelihood | Impact | Mitigation |
|---|---|---:|---|
| 15 GiB RAM limits model/window sizes | High | High | CPU memory budgets, bounded windows, small initial checkpoints, external cache |
| 57 GiB free storage limits datasets/models | High | Medium | Explicit cache, external storage support and no implicit downloads |
| RX 5700 XT not supported by official PyTorch/ROCm | High | Medium | CPU guarantee; experimental AMD backend isolated and opt-in |
| Experimental HIP/ROCm produces numerical or kernel failures | High | High | Device smoke tests, CPU fallback, accuracy comparison and backend provenance |
| H.264 decoding/transport bottleneck | Medium | High | Separate recording and inference pipelines, timestamped bounded frame pool |
| Neural model scale/drift instability | High | High | scale diagnostics, per-sequence evaluation, classical baseline |
| COLMAP/learned result alignment mismatch | Medium | High | canonical transform tests and explicit alignment protocols |
| Dataset licenses/storage exceed workspace | Medium | High | manifests, license records, external storage and no implicit downloads |
| Low-frequency Tello telemetry mistaken for IMU | High | High | calibrated-sensor contracts and provenance fields |
| GPU acceleration claimed without model/operator coverage | High | High | backend capability matrix and end-to-end benchmark; accuracy and memory included |

### Streaming reconstruction hardware requirements

The guaranteed streaming target on this workstation is classical, CPU-executable visual odometry:

- bounded frame pool with explicit drop policy;
- independent full-rate recording path;
- small frame size and a keyframe policy approved by benchmark;
- no model or map allocation that can grow without a map-budget limit;
- independent CPU/RAM, queue-depth and frame-drop reporting;
- neural streaming remains an experimental comparison and is not required to reach a real-time display claim.

The RX 5700 XT may be used later only for an isolated, tested reconstruction backend. It must not be assumed to improve H.264 decode, optical flow, feature extraction or neural inference without direct measurements.

### Offline reconstruction hardware requirements

COLMAP is the first reproducible offline CPU reference. CPU sparse reconstruction and a selected CPU MVS or dense stage must be validated separately; GPU acceleration is optional and must not be required for CI or correctness tests.

Learned offline reconstruction is constrained by:

- 15 GiB RAM for system plus model, activations and geometry;
- approximately 8 GiB VRAM if an experimental GPU backend exists;
- 57 GiB free storage for selected datasets and checkpoints;
- bounded input window or resolution to prevent out-of-memory failures;
- checkpoint and model licensing before download.

A model is not approved because it has an impressive paper or a permissive code license. It is approved only after license, input contract, memory estimate, CPU feasibility and benchmark output are documented.

## 9. Complete integrated repository architecture

```text
drone-lab/
├── apps/
│   ├── api/
│   │   ├── routes/
│   │   ├── websockets/
│   │   ├── services/
│   │   └── application.py
│   └── desktop/
│       ├── src/
│       ├── components/
│       ├── workspaces/
│       ├── visualization/
│       └── state/
├── packages/
│   ├── contracts/
│   ├── drone-core/
│   ├── geometry-core/
│   ├── media-core/
│   ├── vision-core/
│   ├── reconstruction-core/
│   ├── mapping-core/
│   ├── evaluation-core/
│   └── experiment-core/
├── services/
│   ├── drone-io/
│   ├── video-ingestion/
│   ├── telemetry/
│   ├── reconstruction/
│   ├── model-inference/
│   ├── data-management/
│   └── experiment-management/
├── native/
│   ├── geometry-cpp/
│   ├── vision-cpp/
│   ├── mapping-cpp/
│   └── cuda/
├── research/drone3d/
│   ├── configs/
│   ├── data/
│   ├── geometry/
│   ├── models/
│   ├── eval/
│   ├── profiling/
│   ├── fusion/
│   ├── mapping/
│   ├── robustness/
│   ├── tests/
│   └── results/
├── plugins/
├── data/
├── configs/
├── tests/
├── scripts/
├── docs/
├── pyproject.toml
├── uv.lock
├── package.json
└── README.md
```

This structure is an implementation target. The first Phase 1 change should create only the directories and packages required for the foundation, not empty placeholders for every future service.

## 10. Shared API and data contract design

All reconstruction implementations use one versioned contract package.

### Core contracts

- `FramePacket`: frame ID, nanosecond timestamp, image reference or chunk, image metadata.
- `CameraCalibration`: intrinsics, distortion model, image dimensions, calibration provenance and frame of reference.
- `CameraPose`: `T_W_C`, covariance, validity, scale type, timestamp and source.
- `IMUSample`: timestamp, angular velocity, linear acceleration, covariance, calibration and source.
- `IMUBatch`: ordered sensor samples with explicit units and axes.
- `StepOutput`: frame ID, timestamp, camera pose, pose covariance, depth map, point map, confidence map, valid mask, scale status, tracking status, model ID and latency metadata.
- `PointCloud`, `Mesh`, `DepthMap`, `ConfidenceMap`: typed geometry payload plus storage/export reference.
- `ReconstructionResult`: pose graph/map, map version, artifacts, statistics and provenance.
- `ProcessingMetrics`: latency percentiles, throughput, memory, queue depth and frame drops.
- `ExperimentResult`: dataset, sequence, config, model, hardware profile, Git commit and metrics.

### Reconstructor interface

```python
class Reconstructor(Protocol):
    def capabilities(self) -> ReconstructorCapabilities: ...
    def reset(self, config: ReconstructionConfig,
              calibration: CameraCalibration) -> None: ...
    def step(self, frame: FramePacket,
             imu: IMUBatch | None = None) -> StepOutput: ...
    def finalize(self) -> ReconstructionResult: ...
```

Adapters must implement windows/batches internally. They must not add an incompatible public interface.

## 11. Canonical coordinate and geometry convention

### Frames

- **World:** right-handed ENU: X East, Y North, Z Up.
- **Camera:** right-handed optical frame: X right, Y down, Z forward.
- **Drone body:** FLU: X forward, Y left, Z up.

### Transform notation

Every transform is written `T_A_B`, meaning the transformation from frame B into frame A.

- `T_W_C`: camera pose, transforming a camera-frame point into world coordinates.
- `T_C_B`: body-to-camera transform.
- `T_W_B`: body pose in world coordinates.
- Composition follows left-to-right coordinate application: `T_W_C = T_W_B @ T_B_C`.

### Data rules

- SI units: meters and radians.
- Timestamps: nanoseconds, encoded as signed 64-bit or explicit decimal integer.
- Quaternions: `(w, x, y, z)`, with normalized rotation and explicit sign policy.
- Matrices: 4×4 homogeneous in row-major storage unless a native API documents otherwise.
- OpenCV, COLMAP, ROS and Three.js conversions are explicit adapters.
- Frontend Three.js coordinates require a documented conversion and must not silently alter geometry contracts.

### Scale status

The contract distinguishes `metric`, `relative`, `unknown`, `estimated`, and `externally_calibrated` scale. Neural confidence is never represented as geometric error.

Invariant tests must cover Euler conventions, camera axes, pose direction, quaternion order, inverse transforms and matrix composition.

## 12. Streaming and offline architectures

### A. Offline reconstruction

1. Video/image ingestion.
2. Frame extraction and quality assessment.
3. Calibration and timestamp synchronization.
4. Feature extraction/matching.
5. Sparse reconstruction and/or feed-forward reconstruction.
6. Dense reconstruction.
7. Point-cloud/mesh fusion.
8. Export and shared artifact registration.

COLMAP is the first classical implementation target. One learned model is selected later as the first learned reference. Gaussian splatting and Poisson/Ball Pivoting/Marching Cubes remain later optional stages.

### B. Streaming reconstruction

1. Tello video UDP receive.
2. Timestamped bounded frame pool.
3. Independent complete recording path.
4. frame drop policy for inference;
5. preprocessing;
6. selected VO/reconstructor adapter;
7. pose and depth/point-map validation;
8. incremental map fusion;
9. binary or artifact transport;
10. digital-twin update.

Recording never depends on successful reconstruction. The live path has bounded memory and drops frames according to explicit policy.

### C. Incremental mapping

Start with downsampled point-map registration and fusion. TSDF, occupancy and ESDF arrive only after the shared map contract and pose uncertainty are stable.

## 13. Research engine integration strategy

The independent package is `drone3d` and is directly usable by Python and CLI:

```text
drone3d validate
drone3d benchmark
drone3d evaluate
drone3d profile
drone3d reconstruct
```

CLI and FastAPI workers call the same public registries and adapters. The application does not reimplement evaluation or geometry logic.

The model registry, experiment manager and data manager are application/shared packages. `drone3d` may create data through services but does not contain a separate database, UI or model repository.

## 14. Reproducibility and provenance

Every project, dataset, model and reconstruction artifact must include:

- project ID;
- experiment ID where applicable;
- source recording/dataset and timestamps;
- model ID/checkpoint/version;
- configuration hash;
- hardware profile;
- processing package version;
- Git commit;
- output metadata;
- license and source provenance.

The system will use SQLite for metadata, Parquet for tables, Zarr for chunked numeric data, and PLY/GLB/OBJ/PCD for interchange.

## 15. Licensing and dependency risks

### Corporate/research use risks

- A permissive code license does not license model weights or datasets.
- COLMAP’s executable/library license must be checked against the precise version and redistribution plan.
- PyTorch/ROCm support and distribution rights must be assessed by official package documentation for the selected versions. The RX 5700 XT / gfx1010 must not be treated as supported solely because a build can start.
- Video/H.264 decoder distribution may include codec licensing and patent considerations.
- OpenCV, Open3D and Ceres licenses must be recorded and checked for redistribution.
- Dataset and benchmark licenses must be accepted explicitly before download or publication.
- Tello SDK usage must follow the applicable manufacturer terms and local aviation rules.

### Licensing status cannot be marked compliant based on repository popularity or a permissive README.

## 16. Rejected alternatives and reasons

| Rejected/Deferred | Reason |
|---|---|
| Rust baseline | No demonstrated requirement sufficient to justify a third implementation ecosystem |
| Mandatory Docker | Direct Linux execution is required; Docker may remain optional |
| Monolithic Python backend | Violates independent packages, testing and clean boundaries |
| CUDA/TensorRT baseline | No NVIDIA hardware or `nvcc`; no benefit to making these dependencies mandatory |
| PyTorch assumed GPU acceleration | AMD support cannot be claimed without an installed and benchmarked backend |
| Frontend reconstruction logic | Violates performance and architectural boundaries |
| Neural flight control | Unsafe; no independent sensor and safety-controller architecture currently exists |
| Photorealistic visualization as central objective | Scientific reconstruction and planning relevance take priority |
| Training a new model in the first phases | No explicit scientific justification or sufficient hardware/data yet |
| Integrating all listed reconstruction models now | Defers evidence and creates dependency/licensing risk without useful comparison |

## 17. Phased implementation roadmap

### Phase 1 — Software foundation

Phase 1 may install only the explicitly whitelisted foundation toolchain required to build and test the software skeleton. Approval is not approval for GPU acceleration, model execution or reconstruction functionality.

**Permitted Phase 1 tools and packages:**

- Git;
- GCC and G++;
- CMake and Ninja;
- `uv` for the Python workspace;
- pytest;
- FastAPI;
- Pydantic;
- the required ASGI server selected for the FastAPI application;
- Node.js and npm;
- the minimal React, TypeScript and Vite toolchain required for the frontend foundation.

No other packages or scientific dependencies are permitted by the Phase 1 whitelist. In particular, the following remain outside Phase 1 and require separate approval:

- PyTorch;
- OpenCV;
- Open3D;
- COLMAP;
- FFmpeg/PyAV;
- NumPy and SciPy;
- ROCm/HIP;
- CUDA/TensorRT;
- ONNX Runtime GPU backends;
- model checkpoints or model-weight downloads;
- Tello UDP and drone hardware implementation;
- H.264 decoding or reconstruction tooling;
- Docker, database runtime stacks or later scientific infrastructure.

The core application and contract tests must remain installable and executable without any scientific or GPU package. The permitted whitelist does not authorize dependency additions by default, and any package not listed explicitly requires separate Phase or architecture approval.

**Exit:** package import, C++ build, frontend/API startup and foundation contract tests pass on the hardware-independent baseline.

### Phase 2 — Research geometry foundation
- Implement SE3, Sim3, Umeyama and coordinate conversions.
- Add timestamp synchronization and camera calibration contracts.
- Implement trajectory/depth evaluators and reporting.
- Validate conventions with Zurich-MAV if available.

### Phase 3 — Offline baselines
- Integrate COLMAP as the classical reference.
- Add a selected first learned baseline and common adapter.
- Generate reproducible sequence benchmarks.

**Separate approval required later:** select the first learned model and dataset, accept the model/checkpoint/dataset licenses, and verify that the chosen checkpoint and benchmark inputs fit the documented CPU/RAM/disk constraints.

### Phase 4 — Streaming foundation
- Implement H.264 ingestion and bounded timestamped buffers.
- Add classical OpenCV/ORB-class baseline.
- Add sliding-window adapter and incremental point fusion.
- Add latency/frame-drop metrics.

**Separate approval required later:** verify the exact Tello firmware/SDK UDP and H.264 behavior, and approve calibrated camera and body-to-camera parameters before hardware integration.

### Phase 5 — Digital twin
- Integrate live camera, telemetry, pose, trajectory and point maps.
- Reuse shared scenes and artifact loading for live/offline comparisons.

### Phase 6 — IMU and advanced fusion
- Implement loose fusion only after a calibrated real dataset is available.
- Add preintegration, gravity alignment and keyframe optimization research.

### Phase 7 — Efficiency and edge optimization
- Test mixed precision and resolution/window/keyframe scaling only after CPU/classical baselines exist.
- Revisit AMD ROCm, ONNX Runtime and NVIDIA/TensorRT only according to actual hardware.

### Phase 8 — Spatial mapping
- Add TSDF, occupancy and ESDF after map contracts and uncertainty are mature.

### Phase 9 — Research platform completion
- Complete dataset/model/experiment managers and benchmark reporting.
- Expose all research capabilities through the unified application.

## 18. Concrete first implementation tasks — Phase 1 only

Approval is required before implementation begins.

After approval, the smallest coherent starting block is:

1. Initialize the Git repository and root metadata.
2. Add a minimal Python workspace and `drone3d` package with `pyproject.toml` and public package structure.
3. Add a single shared contracts package and Pydantic v2 schema smoke tests.
4. Add a minimal CMake project and C++ test executable.
5. Add FastAPI `/health` and `/hardware` capability reporting. Hardware reporting must identify CPU as supported and AMD RX 5700 XT / gfx1010 as no established official PyTorch/ROCm backend.
6. Add a React/Vite shell with no reconstruction UI.
7. Add development/test scripts and no external model downloads.

Phase 1 foundation dependencies may include the compiler/toolchain, Python environment tooling, FastAPI/Pydantic, pytest and the minimal frontend toolchain. This scope may install no reconstruction model, no COLMAP executable, no PyTorch GPU stack and no AMD/HIP/ROCm stack.

Explicitly deferred until a later approved phase:

- PyTorch CPU or model packages, after the scientific dependency group is specified;
- COLMAP installation and COLMAP/CPU benchmarks;
- model downloads and model-weight caching;
- Tello UDP implementation;
- FFmpeg/PyAV video ingestion implementation;
- native CUDA, HIP or ROCm code;
- experimental RX 5700 XT ROCm/PyTorch validation;
- Three.js reconstruction rendering;
- SQLite experiment and artifact database implementation;
- database-backed model, dataset or experiment features.

## 19. Open technical questions

1. Is a CPU-only implementation the approved guaranteed baseline for this workstation?
2. Should an AMD gfx1010/ROCm workaround be investigated later, or should the project remain CPU-only on this specific machine until Nvidia or officially supported AMD hardware is available?
3. Which official ROCm/PyTorch support matrix, kernel and Ubuntu 24.04 package combination applies to RX 5700 XT if an experimental test is later approved?
4. Is external storage available for datasets and reconstruction outputs?
5. Will React run as a browser application served by FastAPI, or should Electron/Tauri remain a future option?
6. Which Tello firmware and SDK/firmware version will be used for live integration?
7. Is there a calibrated Tello camera matrix, distortion model and body-to-camera transform?
8. Which first public dataset can be used under a compatible license and is available locally?
9. Is COLMAP licensing acceptable for the planned distribution/use model?
10. Which first learned reconstruction baseline is approved after license, memory and CPU feasibility review?
11. Is commercial or academic-only use the primary project mode?

## 20. Dependencies that must be tested before the relevant phase

### Phase 1 foundation compatibility

- GCC/G++, CMake, Ninja and the Python 3.12/`uv` workspace compatibility;
- pytest, FastAPI, Pydantic and the selected ASGI server;
- Node.js/npm, React, TypeScript and Vite compatibility.

### Later scientific and hardware compatibility

- AMD RX 5700 XT / gfx1010 official and experimental support matrix: no official ROCm/PyTorch support is assumed; future testing must cover exact kernel, amdgpu/ROCm package, Python ABI and operators;
- H.264 decoding support through FFmpeg/PyAV;
- COLMAP/pycolmap CPU build and CLI compatibility;
- CMake and pybind11/Eigen availability for future native components;
- React/Three.js/R3F package compatibility;
- Tello standard SDK UDP ports, state fields and video stream behavior;
- Dataset licenses and exact unit/coordinate conventions;
- Candidate model code and checkpoint licenses;
- Disk/RAM requirements for the selected baseline and benchmark sequences.

These later compatibility items do not block or form part of the Phase 1 foundation approval.

## 21. Decisions requiring approval

### Phase 1 foundation approval

Before Phase 1 starts, approval is requested only for:

1. the Python 3.12/`uv` workspace baseline;
2. the hardware-independent CPU-first foundation policy;
3. FastAPI + Pydantic + the selected ASGI server;
4. React/TypeScript/Vite as the minimal frontend foundation;
5. C++20/CMake/Ninja and GCC/G++ as profile-justified native infrastructure;
6. Git, pytest and the shared contract foundation;
7. the exact Phase 1 dependency whitelist in Section 17.

Phase 1 approval does not require selecting a learned model, selecting a dataset or completing Tello SDK verification.

### Later-phase approvals

Separate approval is required for:

1. the COLMAP-first offline baseline and any later learned reconstruction baseline;
2. the first learned model and checkpoint, including license, memory and CPU-feasibility review;
3. the first public dataset and benchmark sequence, including license and coordinate/unit validation;
4. Tello firmware/SDK and H.264 verification, calibration and UDP implementation;
5. the OpenCV/ORB-classical streaming baseline before neural streaming;
6. SQLite/Parquet/Zarr storage implementation and scientific dependencies;
7. any future AMD/HIP/ROCm, CUDA/TensorRT, ONNX Runtime or other GPU backend;
8. model downloads and other packages outside the Phase 1 whitelist.

### Freigabeempfehlung für Phase 1

**Empfohlen: Freigabe von Phase 1**, jedoch ausschließlich für die in Abschnitt 17 ausdrücklich zugelassene Software-Grundlage:

- Git;
- GCC/G++, CMake und Ninja;
- Python 3.12 workspace tooling mit `uv`;
- pytest;
- FastAPI, Pydantic and the selected ASGI server;
- Node.js, npm, React, TypeScript and Vite;
- the hardware-independent skeleton and shared contract foundation.

**Nicht freigegeben:** Jede weitere Abhängigkeit, insbesondere PyTorch, OpenCV, Open3D, COLMAP, FFmpeg/PyAV, NumPy/SciPy, ROCm/HIP, CUDA/TensorRT, ONNX Runtime GPU, große Modelle, Checkpoints, Tello-UDP-Code und H.264-Verarbeitung.

Phase 1 ist nicht von der Auswahl eines ersten Lernmodells, eines Datensatzes oder der abgeschlossenen Tello-SDK-Verifikation abhängig. Diese Entscheidungen gehören zu separaten späteren Freigaben. GPU acceleration, learned reconstruction and hardware integration require separate approval after compatibility and capacity evidence is available.
