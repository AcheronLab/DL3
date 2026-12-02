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
- **Phase 2 geometry/evaluation subset:** explicit SE(3) point application,
  validated positive-scale Sim(3), dependency-free alignment, ATE reporting,
  and depth metrics. See `docs/GEOMETRY_EVALUATION.md`.

## Remaining roadmap work and blockers

| Phase | State | Evidence / reason |
| --- | --- | --- |
| Phase 2 external validation and adapters | Blocked | Zurich-MAV was not present locally; no external dataset was downloaded. Ecosystem-specific OpenCV/COLMAP/ROS axis adapters require concrete input conventions and fixtures. Current trajectory matching deliberately requires caller-supplied same-order correspondence and does not infer clock mappings. |
| Phase 3 offline reconstruction baselines | Blocked pending decisions/approval | Phase 0 requires choosing a classical COLMAP baseline, a learned model, dataset, and accepting model/checkpoint/data licenses. No model or benchmark dataset is selected or available; COLMAP/model dependencies and downloads are not approved. |
| Phase 4 streaming foundation | Blocked pending dependency/hardware decisions | No video observation contract, FFmpeg/PyAV installation, or representative codec fixtures. Phase 0 requires exact Tello firmware/SDK/H.264 behavior and approved calibration before hardware integration. |
| Phase 5 digital twin | Blocked | Depends on live camera, telemetry, pose and map sources; no connected or approved drone hardware is available. |
| Phase 6 IMU fusion | Blocked on calibrated real data | The current metadata and synchronization APIs exist, but no calibrated real flight dataset or sensor noise/bias model is available. Implementing fusion without it would fabricate correctness. |
| Phase 7 edge optimization | Blocked on a verified target | CPU remains the guaranteed baseline. GPU/ROCm/CUDA/TensorRT and edge optimization are not approved or verified on a deployment target. |
| Phase 8 spatial mapping | Deferred | The roadmap requires mature map and uncertainty contracts; no map persistence or verified depth stream exists. |
| Phase 9 research platform completion | Partial / dependent | Dataset and benchmark workflow is functional; model/experiment managers, reconstruction artifacts, and benchmark integration depend on blocked phases above. |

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
