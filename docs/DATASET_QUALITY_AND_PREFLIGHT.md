# Dataset Quality Assessment and Processing Preflight

The read-only quality subsystem is available from `drone3d.datasets`. It checks
catalog and payload consistency, validates stored observation contracts,
summarizes metadata coverage, evaluates timestamp evidence within declared
clock identities, and reports readiness for selected future processing tasks.
It does not decode images or run reconstruction, visual odometry, SLAM, or
sensor-fusion algorithms.

## Public API

```python
from pathlib import Path

from drone3d.datasets import (
    DatasetStore,
    QualityConfig,
    QualityProfile,
    assess_dataset,
    render_report,
)

store = DatasetStore(Path("./offline-data"))
report = assess_dataset(
    store,
    "flight-01",
    profile=QualityProfile.IMAGE_SEQUENCE,
    config=QualityConfig(maximum_temporal_gap_ns=750_000_000),
)

print(report.overall_status.value)
print(report.readiness.status.value)
print(render_report(report))
```

`assess_dataset()` accepts an existing `DatasetStore` and dataset ID. It raises
`QualityDatasetNotFoundError` when the ID is absent. Reports are returned in
memory and are not written into the catalog. Assessment does not update dataset
metadata, records, payloads, or validation state.

## Report model and status rules

`DatasetQualityReport` contains the dataset ID, UTC report creation time,
dataset and catalog schema versions, selected profile, overall status,
observation counts by catalog kind, ordered `QualityCheck` values, and
`ProfileReadiness`. A check contains a stable code/category, status, severity,
description, bounded samples of relevant observation IDs and payload
references, measured scalar values, and expected limits. The full catalog
consistency issue count is retained; issue details are included in its
description/metrics.

Statuses are:

| Status | Meaning |
| --- | --- |
| `PASS` | The check ran and its stated condition was satisfied. |
| `WARNING` | The check ran and found a limitation or threshold concern. |
| `FAIL` | A required condition is absent, invalid, inconsistent, or violated. |
| `NOT_EVALUATED` | Evidence or a required mapping was unavailable, so no conclusion was reached. |

Aggregation is deterministic: `FAIL` takes precedence over `WARNING`, then
`NOT_EVALUATED`, then `PASS`. The report overall status aggregates all checks.
Profile readiness aggregates only required profile checks; optional
requirements are listed but do not change readiness. Missing required
observations fail their profile requirement. Unevaluated checks never count as
passing. Report creation time is expected to vary; for unchanged data and
configuration, observation counts, check ordering/content, and readiness are
stable.

Check ordering is by `(category, code)`. Where a check can identify many
observations, at most the first 100 sorted IDs/references/details are included
as evidence; total counts remain in metrics. Timestamp interval evidence is
stored in a temporary SQLite database rather than accumulated as an in-memory
list.

## Checks and issue codes

The current report includes these check codes:

- Catalog: `catalog.dataset_state`, `catalog.metadata_valid`,
  `catalog.filesystem_consistency`, `catalog.observation_identity_unique`.
- Observation completeness and contracts: `observations.image_frames`,
  `observations.imu_samples` (individual samples plus batches),
  `observations.calibrations`, `observations.poses`,
  `observations.telemetry`, `observations.contract_validation`,
  `observations.nonempty`.
- Payloads: `payload.integrity`.
- Temporal evidence: `temporal.clock_identities`,
  `temporal.timestamp_coverage`, optional
  `temporal.untimed_calibrations`, `temporal.monotonicity`,
  `temporal.duplicate_timestamps`, `temporal.maximum_gap`,
  `temporal.image_maximum_gap`, `temporal.interval_irregularity`, and
  `temporal.stream_evaluation`.
- Profile-specific checks: `readiness.image_payloads`,
  `synchronization.clock_compatibility`, `synchronization.matching`, and
  `poses.scale_semantics`.

Catalog/filesystem consistency reuses Phase 2.3 `DatasetStore.check_consistency`
and its SHA-256/size verification. Its issues include invalid record JSON,
missing catalog references, missing/corrupt payload files, unsafe storage
paths, and unregistered files. Observation contract validation separately
decodes each supported catalog record with the Phase 2.4 reader; unsupported
kinds and malformed contracts are failures. Duplicate identities are also
checked, although the catalog primary key normally prevents them.

Observation counts describe what is stored; no sensor type is assumed
mandatory for a general inspection. Calibration timestamps are optional in
Phase 2.2, so an untimed calibration is reported and excluded from temporal
analysis rather than treated as a malformed observation.

## Readiness profiles

| Profile | Required checks |
| --- | --- |
| `GENERAL` | Active/archived dataset state, strict catalog metadata, catalog/filesystem consistency, and valid supported observation contracts. |
| `IMAGE_SEQUENCE` | Valid contracts, at least one image frame, a payload reference and verified payload integrity for each image, monotonic image timestamps in camera sequence order, and evaluated image intervals within the configured maximum gap. Calibration is optional. |
| `IMAGE_IMU` | Valid contracts, image frames, individual IMU samples or batches, a common selected timeline reachable through same-clock identity or explicit mappings, at least one exact/nearest match, no unmatched image, and verified image payloads. |
| `POSE_ANALYSIS` | Valid contracts, at least one camera or drone pose, and known non-`UNKNOWN` pose scale status. Pose coordinate frames and transform semantics are validated by the existing contracts. |

An image/IMU assessment may be `NOT_EVALUATED` when clocks cannot be placed on
one timeline. A missing explicit mapping is never inferred. Matching uses the
existing Phase 2.4 one-to-one matcher, and reports exact and nearest match
counts, unmatched images/IMU, maximum central timestamp distance, and maximum
combined synchronization uncertainty. A partial set of unmatched images is a
warning; no acceptable matches or missing required inputs fail readiness.
No interpolation, timestamp fabrication, device-to-host conversion, or
clock-drift compensation is performed.

The general overall status may be `WARNING` or `NOT_EVALUATED` due to optional
missing sensors or unavailable temporal evidence even when its general
readiness requirements pass. Use the profile readiness status for the selected
processing preflight, and inspect its requirements and evidence.

## Temporal thresholds and clock rules

`QualityConfig` defaults are:

- `maximum_temporal_gap_ns = 1_000_000_000` (1 second).
- `maximum_interval_deviation_ns = 0` (any interval variation within a stream
  is reported; this is descriptive, not an authoritative frame-rate estimate).
- `synchronization_tolerance_ns = 50_000_000` (50 ms).
- `timeline = None` and `clock_mappings = ()`.

All thresholds are nonnegative nanoseconds. A gap above its configured
threshold is a warning in the temporal checks. Image-sequence readiness
requires the image-gap check to be evaluated and not exceed the limit.
Intervals are measured only within `(observation type, stream identity,
clock domain, clock ID)`. Image timestamp monotonicity follows camera
`sequence_number`; it does not compare unrelated cameras or clocks. Duplicate
timestamps are warned about within a stream/clock only. Multiple clock
identities are reported, never ordered against one another.

For `IMAGE_IMU`, set `QualityConfig.timeline` and
`QualityConfig.clock_mappings` using Phase 2.2 `ClockSynchronization` contracts
when the stored image and IMU clocks differ. A mapping applies its declared
static offset and uncertainty; it does not change the stored source timestamp.
The existing Phase 2.4 temporal and synchronization APIs remain responsible
for mapping and matching behavior.

## Interpretation and limitations

The report establishes only the checks actually run against catalog metadata
and registered payload bytes. A passing SHA-256 check establishes payload
integrity relative to the catalog, not that image content is visually useful
or correctly labeled. Passing temporal checks does not prove sensor
calibration, clock accuracy, motion observability, pose correctness, or
reconstruction suitability. The subsystem does not assess image sharpness,
exposure, scene coverage, IMU bias, calibration quality, trajectory accuracy,
or algorithm-specific input constraints.

The currently supported observations are the existing Phase 2.3/2.4 image,
IMU sample/batch, calibration, camera pose, drone pose, rigid transform, and
telemetry records. Unknown observation kinds are explicitly reported as
invalid; adapters for Parquet and Zarr remain deferred.
