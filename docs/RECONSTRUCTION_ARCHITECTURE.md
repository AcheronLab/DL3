# Phase 3.6 — Model-Independent Reconstruction Architecture

Status: Phase 3.9C generalizes shared reconstruction contracts. No additional reconstruction algorithm is implemented.

## 1. Current architecture assessment

DRONE LAB has several genuine model-independent foundations:

- Dataset, observation, calibration, timestamp, frame, provenance, and image contracts are independent of ORB/OpenCV.
- `ReconstructionPreflight` verifies dataset-local source integrity and produces immutable source records and payload hashes.
- `ReconstructionAlgorithm` is a small protocol-style adapter boundary.
- `ReconstructionService` owns preflight, terminal status mapping, and algorithm dispatch.
- `ReconstructionRunResult` is persistable JSON and is stored in SQLite independently of payload storage.
- `ApplicationResultStore` preserves PENDING and terminal run records.
- Artifacts are content-addressed, integrity checked, and downloaded only through successful-run metadata.
- The frontend consumes API reconstruction history and never executes reconstruction logic.

Phase 3.9C adds additive variable-input and generalized-output contracts:

- `ReconstructionInputSelection` accepts variable-length image collections; adapter capabilities remain authoritative.
- `ReconstructionInputCollection` and `ReconstructionObservationReference` provide typed shared inputs.
- `ReconstructionOutputCollection` declares pose-only, sparse/dense geometry, depth, confidence, mesh, camera trajectory, and mixed outputs.
- `ReconstructionRunResult` accepts generalized successful outputs or preserves legacy successful two-view validation.
- `SelectedImagePair` remains a compatibility type used only by the existing exactly-two ORB/SfM adapter.
- `SfmAlgorithm` owns pixel decoding, source re-reading, feature matching, geometry, quality decisions, pose construction, correspondence construction, and artifact writing.
- The quality contract is predominantly SfM diagnostics: feature counts, essential-matrix inliers, parallax, homography, and two-image spatial coverage.
- The PLY and manifest writer is algorithm-adjacent rather than a shared artifact persistence service.
- The API currently names the default algorithm `two_view_orb_sfm` and the frontend exposes only a two-view button.
- Dataset identity is present, but the run result does not persist a dataset schema/version snapshot or import identity as canonical provenance.
- The result has no checkpoint/model identity, effective configuration object, execution environment summary, or explicit geometry/scale classification.

## 2. Model-specific coupling found

### Concrete coupling

1. **Two-view input coupling**: `ReconstructionInputSelection` requires exactly two image IDs, and `ReconstructionAlgorithm` receives `SelectedImagePair`.
2. **SfM success coupling**: successful output validation requires exactly two relative poses and sparse points.
3. **Geometry coupling**: `SparseReconstructionPoint` uses `coordinates_relative`, and successful points are required to be local unknown-scale coordinates.
4. **ORB/OpenCV diagnostics**: feature counts, Hamming matching, essential matrix, recoverPose, homography ratio, parallax, and spatial bins are ORB/SfM-specific fields.
5. **Pose coupling**: `RelativeCameraPose` is two-camera relative pose data. It is separate from the canonical metric `T_world_camera` `CameraPose` contract and must not be converted silently.
6. **Pixel coupling**: preflight and `SfmAlgorithm` assume still-image RGB8/mono8 decoding and may reject formats before adapter execution.
7. **Artifact coupling**: success always produces manifest plus PLY. Dense point clouds, depth maps, confidence maps, pose graphs, or meshes have no canonical artifact kind.
8. **Quality coupling**: model-specific quality and shared success/failure decisions are represented by the same `ReconstructionQuality` and issue fields.
9. **Execution coupling**: `algorithm_version` is currently a dependency string, while effective model configuration and checkpoint identity are absent.
10. **Frontend/API coupling**: the browser workflow hardcodes pair selection and artifact presentation, and the API constructs algorithm identity internally.

### Compatibility boundaries

These items are shared and should remain shared:

- source dataset and observation identity;
- payload SHA-256 values;
- input ordering and selected IDs;
- status and terminal issue reasons;
- run and artifact identity;
- manifest and artifact integrity;
- SQLite run persistence;
- API artifact download authorization;
- no-loss provenance and immutable source data.

## 3.6D implemented execution lifecycle

The shared reconstruction execution lifecycle is now owned by
`ReconstructionExecutionService`:

- PENDING is recorded for a stable run ID.
- PENDING can transition only to RUNNING, FAILED, or CANCELLED.
- RUNNING can transition only to a terminal state.
- Terminal states cannot be overwritten.
- RUNNING and PENDING rows older than 15 minutes are recovered to FAILED with `interrupted_run` and a completion timestamp.
- Timestamps and effective configuration are optional/additive; legacy rows remain readable without fabricated values.

The execution service creates PENDING, persists RUNNING with `started_at`, calls the selected adapter, stamps `completed_at`, persists the terminal result, and preserves structured issues. Terminal persistence failure is explicit and successful artifacts are cleaned only when unreferenced. Unknown adapters and unsupported input requirements remain explicit non-success outcomes.

Cancellation is documented but not implemented. There is no safe in-process cancellation mechanism for the synchronous local adapter call, so no CANCELLED API behavior is claimed. The status enum reserves the terminal `cancelled` value for future cancellation support.

## 3.6C implemented shared artifact storage

Artifact persistence is now separated from model/format serialization:

- `ReconstructionArtifactStore.persist()` accepts already serialized bytes and a typed write request.
- It computes SHA-256, preserves content-addressed dataset storage, verifies existing hashes, and returns canonical artifact metadata.
- `retrieve()` validates the stable digest, optional byte size, symlinks, file type, and payload hash.
- `cleanup_unreferenced()` removes only payloads not referenced by a supplied digest set.
- `ReconstructionArtifactMetadata` is additive and optional for storage reference, run ID, dataset ID, source observation IDs, coordinate frame ID, scale status, and creation provenance.

The ORB/SfM adapter continues to serialize the existing ASCII PLY and JSON manifest. Sfm delegates both payloads to the shared store, preserving PLY bytes and existing download routes while enriching artifact metadata. A failed payload write removes only its temporary file and never deletes shared content-addressed payloads. Artifact metadata carries additive dataset-import, algorithm/model/checkpoint, coordinate/scale, and serializer provenance where available.

The artifact store validates the configured root and dataset identifiers, rejects traversal and symlinks, writes through exclusive temporary files and atomic replacement, and verifies SHA-256 and byte size on retrieval. Malformed metadata and incorrect or missing payloads fail deterministically. Cleanup removes unreferenced artifacts only and does not delete shared payload references still stored by another run.

This phase implements generic storage and metadata for all declared artifact kinds. It does not implement serializer adapters for dense points, depth maps, trajectories, pose graphs, meshes, confidence maps, or diagnostic reports.

## 3.6B implemented adapter interface

The first model-independent execution boundary is implemented in
`drone3d.datasets.reconstruction`:

- `ReconstructionAdapterIdentity` provides adapter ID, name, and version.
- `ReconstructionAdapterCapabilities` declares calibration, sparse/dense/depth/pose support, multi-image support, and canonical geometry representations.
- `ReconstructionAdapterInputRequirements` declares image count, calibration, and supported image formats.
- `ReconstructionAdapterRequest` contains the shared selection, source references, and optional prepared selected pair.
- `ReconstructionAlgorithm` requires `execute(request)` and retains `run(pair)` only as a compatibility method for existing callers.
- `ReconstructionService` selects the adapter, validates input requirements and capability declarations, executes the adapter, and preserves PENDING/terminal persistence behavior.

The ORB/SfM implementation is now an explicit adapter. It declares exactly two
images, required calibration, RGB8/mono8 inputs, sparse point-cloud and camera
trajectory output, and no dense/depth/multi-image support. `execute(request)`
delegates to the existing numerical `run(pair)` implementation, preserving
ORB/OpenCV behavior and PLY/manifest generation. Adapter execution and
algorithm-specific quality thresholds remain inside the adapter.

The API accepts optional `adapter_id`. Requests without it continue to select
`two_view_orb_sfm`. Unknown adapter IDs produce an explicit `not_available`
run with `algorithm_not_available`; they do not silently fall back to ORB/SfM.
Shared orchestration never imports NumPy or OpenCV directly. The Sfm module
remains the lazy dependency boundary.

This phase does not implement multi-image or dense adapters, dynamic plugins,
artifact persistence for new formats, or Saru integration. Capability fields
make those future adapters representable without adding ORB/SfM assumptions to
shared result contracts.

## 3.6A implemented canonical metadata

The following additive contracts are implemented:

- `ReconstructionGeometryRepresentation`: sparse point cloud, dense point cloud, depth map, camera trajectory, mixed, or other.
- `ScaleStatus`: the existing metric, relative, unknown, estimated, and externally calibrated scale vocabulary.
- `ReconstructionAlgorithmIdentity`: algorithm name/version, optional model name/version, optional checkpoint SHA-256, and effective JSON-safe configuration.
- `ReconstructionExecutionEnvironment`: optional runtime, backend, dependency versions, and execution configuration.
- `ReconstructionProvenance`: optional dataset schema version and dataset import identity.
- `ReconstructionCoordinateSemantics`: frame ID, local/world/camera kind, pose direction, and relative/meter/unitless unit declaration.
- `ReconstructionMetadata`: optional 1.0 metadata attached to `ReconstructionRunResult.metadata`.

The existing 1.0 success contract remains unchanged. Legacy rows without `metadata` deserialize with `metadata=None`; no metric, world, checkpoint, or configuration default is inferred. Successful ORB/SfM runs now populate sparse-point-cloud and camera-trajectory representations, unknown scale, local-camera transform semantics, relative-unknown units, NumPy/OpenCV dependency versions, CPython runtime, CPU backend, and effective quality/configuration parameters.

The manifest also includes `reconstruction_metadata`. Rejected, failed, pending, and legacy runs do not gain fabricated metadata. Metric scale with relative-unknown poses or points is rejected as contradictory.

## 3. Proposed adapter boundary

Keep the existing protocol as the first model integration point, but move toward a more complete two-stage boundary:

```text
Dataset and observation store
  -> Input preparation
  -> ReconstructionRequest / prepared inputs
  -> Model adapter
  -> Canonical reconstruction output
  -> Quality validator
  -> Artifact persistence
  -> Run persistence
  -> Evaluation adapter
```

### Shared orchestration

`ReconstructionService` should continue to own:

- run creation and PENDING persistence;
- selection validation and source preflight;
- adapter dispatch;
- terminal status enforcement;
- run persistence;
- artifact registration and cleanup;
- issue normalization;
- restart/recovery behavior.

Shared orchestration must not understand ORB descriptors, OpenCV poses, PyTorch tensors, or model checkpoints.

### Input preparation

Adapters receive a model-neutral prepared-input object containing:

- dataset ID and dataset schema/import identity;
- stable observation IDs and ordered source references;
- payload hashes and source paths;
- observation metadata and timestamps;
- calibration references and calibration data;
- requested frame/coordinate expectations;
- explicit adapter capability requirements;
- no implicit pixel conversion, reordering, interpolation, or frame substitution.

Pillow decoding and RGB conversion remain input-preparation decisions only where required, and must be recorded if performed.

### Model adapter

The minimum adapter method should be model-neutral:

```python
prepare(request) -> prepared_inputs
execute(prepared_inputs, effective_config) -> adapter_result
```

The existing `run(pair)` protocol is a concrete compatibility adapter for the first implementation. It is sufficient only for a two-view adapter contract, not as the final canonical interface.

A future request should support at least:

- two or more ordered images;
- optional calibration;
- optional timestamps;
- optional telemetry;
- optional dense depth or confidence demands;
- optional checkpoint/configuration identity;
- non-image-only future inputs without pretending they are image observations.

No plugin framework is needed for this phase. A small protocol and explicit constructor selection remain sufficient.

### Canonical output

An adapter must return canonical, versioned output fields rather than an internal NumPy/OpenCV/PyTorch object:

- run-level status and normalized issues;
- selected input identity and ordering;
- algorithm/model identity;
- effective configuration;
- geometry mode: sparse, dense, depth, pose-only, or pose-plus-geometry;
- scale status: metric, relative, unknown, estimated, or externally calibrated;
- coordinate frame and pose transform direction;
- optional camera pose list;
- optional sparse points;
- optional dense artifact references;
- normalized quality/diagnostic records;
- artifact references;
- execution/environment provenance.

Model-specific configuration and raw diagnostics remain in a typed, namespaced adapter diagnostic structure, not as assumptions in shared quality fields.

### Quality validation

Quality validation should be separated into shared lifecycle validation and adapter-derived quality decisions:

- shared: output schema validity, frame consistency, artifact integrity, scale/frame declarations, source references;
- adapter: thresholds, degeneracy, feature coverage, reprojection, depth validity, dense completeness, or learned confidence policy.

A quality rejection remains an explicit terminal status and must never gain successful poses, points, or success artifacts.

## 4. Canonical reconstruction result structure

The existing `ReconstructionRunResult` should remain version 1.0 and gain additive fields only.

### Proposed additive fields

- `dataset_schema_version` or `dataset_import_id`;
- `geometry_mode`;
- `scale_status` using the existing `ScaleStatus` convention;
- `model_identity` with model family/name/version/checkpoint SHA-256 where applicable;
- `effective_config` as a versioned, JSON-safe configuration snapshot;
- `environment` with dependency/runtime/backend information;
- `execution` with start/end or duration and resource measurements where supported;
- `adapter_diagnostics` for namespaced model-specific values;
- optional `pose_graph` or pose artifact reference;
- additive artifact kinds for depth, dense point cloud, confidence, pose graph, and mesh;
- optional `ground_truth_association` identity or reference for evaluation, not assumed presence.

These fields must remain optional in old persisted records unless they are always derivable from a run.

### Preserve current geometry semantics

Do not reinterpret `RelativeCameraPose`:

- current poses are `T_local_camera`-style transformations;
- first camera establishes the local frame;
- translation is normalized and unknown relative scale;
- `SparseReconstructionPoint.coordinates_relative` remains relative unknown-scale data;
- canonical `CameraPose` remains `T_world_camera` in `world_enu` with metric semantics;
- conversion between these contracts requires an explicit procedure and scale source.

The future canonical result may reference both pose representations, but must never silently convert or relabel one as the other.

## 5. Artifact and provenance strategy

The shared artifact table remains content-addressed:

- artifact metadata records kind, format, filename, media type, digest, and size;
- manifests include run ID and source/algorithm/provenance references;
- payload storage remains dataset-owned and immutable;
- downloads verify run, status, metadata, size, digest, and path containment;
- cleanup removes only unreferenced payloads.

Current PLY and JSON are valid artifact formats, not proof of a specific model.

Recommended additional artifact kinds:

- `sparse_point_cloud`;
- `dense_point_cloud`;
- `depth_map`;
- `confidence_map`;
- `pose_graph`;
- `mesh`;
- `trajectory`;
- `manifest`.

Dense or depth artifacts must declare their frame, scale, units, axis semantics, resolution, and source observation association.

A future evaluator must consume run metadata and artifact references, not parse model-specific directories or assume PLY means sparse data.

## 6. Evaluation interface

Reconstruction and evaluation are separate responsibilities.

```text
ReconstructionRunResult + artifacts
  + immutable ground-truth references
  -> ground-truth association
  -> alignment procedure
  -> metric inputs
  -> metric availability report
  -> benchmark record
```

Future evaluation components should receive:

- selected source frame IDs;
- reconstructed frame IDs;
- predicted poses, trajectories, or geometry artifacts;
- ground-truth associations;
- transform direction and coordinate/frame declarations;
- scale status;
- metric units and alignment policy;
- source hashes and run/artifact IDs.

Recommended metric availability states:

- `available`;
- `not_applicable`;
- `missing_ground_truth`;
- `missing_calibration`;
- `missing_metric_scale`;
- `incomplete_association`;
- `invalid_input`.

The system must not fabricate a zero, identity transform, timestamp, pose, scale, or metric when inputs are incomplete.

### Ground-truth association

Association is explicit and synchronized:

- stable frame-ID matching is preferred;
- association tables preserve source and ground-truth IDs;
- timestamps are not inferred unless the dataset contract supplies an explicit mapping;
- arrays are filtered together after validity checks;
- unmatched frames remain reported rather than silently dropped.

### Metrics

Separate interfaces should be used for:

- trajectory and pose metrics;
- point-cloud metrics;
- dense depth metrics;
- runtime and resource measurements;
- coverage/completeness measures;
- reconstruction quality.

Pose metrics require explicit `T_world_camera` versus `T_camera_world` semantics and an alignment method. Point-cloud metrics require explicit correspondence or alignment strategy. Dense metrics require synchronized frames, masks, valid pixels, units, scale, and optional depth range.

## 7. Backward compatibility

The following remain unchanged:

- `ReconstructionRunResult` schema 1.0;
- `ReconstructionStatus` values;
- existing issue reasons;
- existing local relative poses and sparse PLY;
- `selected_pair` and `sources` on old and current runs;
- SQLite table shape;
- content-addressed artifact storage;
- existing API routes;
- frontend reconstruction history behavior.

Migration should be additive:

- add optional geometry, scale, model, configuration, environment, and adapter diagnostic fields;
- preserve omitted fields as unknown or unavailable, not as defaults that imply scientific values;
- accept old JSON records without newly required fields;
- write new manifest fields only in schema/manifest versions that support them;
- keep old PLY payload interpretation unchanged unless format metadata declares otherwise.

## 8. Migration steps

1. Introduce a shared artifact-kind/geometry-mode/scale/pose-direction vocabulary without changing existing required fields.
2. Add optional provenance fields to reconstruction manifests and run results: dataset import identity, effective adapter configuration, environment, and model/checkpoint identity.
3. Split `SfmAlgorithm.run()` into input preparation, algorithm execution, normalized canonical output, quality decision, and artifact persistence helpers.
4. Keep `run(pair)` as a compatibility adapter for the existing ORB/SfM implementation.
5. Move PLY/JSON writing behind a shared artifact writer without changing payload bytes or route behavior.
6. Extend success validation only when future geometry modes are explicitly selected; do not weaken current two-view success validation.
7. Add a model-neutral reconstruction request test double and contract tests before introducing another algorithm.
8. Add evaluation contracts for metric availability, frame association, alignment, and provenance without adding a benchmark engine.
9. Add a dense or pose-only model adapter only after one concrete use case and artifact format are approved.

## 9. Risks and unresolved decisions

- Dataset schema/import identity should be made canonical, but a stable representation and migration policy are not yet decided.
- `ReconstructionQuality` mixes general and SfM-specific fields. It should become a shared availability/decision summary, while raw adapter diagnostics move out.
- There is no established transform class for arbitrary reconstruction local frames. `ReconstructionCoordinateFrame` is intentionally limited today and must not be replaced by `world_enu` implicitly.
- Dense output formats, confidence semantics, and depth units need concrete fixtures before artifact enums expand.
- Model checkpoints need licensing and hashing policy before `model_identity` becomes a requirement.
- Runtime/resource fields may be absent in constrained or interrupted runs; availability reporting is required.
- Incremental/multi-view models introduce graph-level observation maps and repeated pose updates. The shared contract must represent this separately rather than extending two-view success validation.
- No implementation here establishes real-world accuracy, metric scale, or algorithm portability.

## 10. Staged implementation roadmap

### Phase 3.6A: Contract hardening

- Add additive geometry mode, scale status, model identity, effective configuration, environment, and artifact-kind metadata.
- Add contract tests proving old 1.0 runs remain valid.
- Keep the current ORB/SfM behavior unchanged.

### Phase 3.6B: Internal adapter separation

- Extract the two-view prepared-input and result-normalization boundaries inside `SfmAlgorithm`.
- Introduce a shared artifact writer service.
- Add no plugin registry or dynamic discovery mechanism.

### Phase 3.6C: Canonical output coverage

- Represent sparse, pose-only, and dense outputs without weakening sparse success validation.
- Add format/frame/scale declarations to artifacts.
- Add manifest run provenance and dataset/import references.

### Phase 3.6D: Evaluation contracts

- Add explicit ground-truth association, alignment, metric availability, and benchmark experiment records.
- Keep Saru integration external and separate until a concrete integration design is approved.

### Phase 3.6E: First additional adapter

- Add only one concrete adapter: incremental/multi-view classical SfM or one approved learned sparse/dense model.
- Require synthetic acceptance evidence and no GPU/CUDA requirement in CI.
- Verify backward compatibility, provenance, artifact cleanup, and metric availability before enabling another adapter.
