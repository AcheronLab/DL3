# Dataset Reader and Processing

The offline processing layer lives in `drone3d.datasets`. It reads Phase 2.3
catalogs and payloads and returns the Phase 2.2 Pydantic contracts without
adding API, hardware, image-decoding, or reconstruction dependencies.

## Reader interfaces

```python
from pathlib import Path

from drone3d.datasets import DatasetReader, DatasetStore, ObservationKind

store = DatasetStore(Path("./offline-data"))
reader = DatasetReader(store, "flight-01")

print(reader.dataset.name)
print(reader.inventory.observation_counts)

for observation in reader.iter_observations(ObservationKind.IMAGE_FRAME):
    print(observation.observation_id, observation.payload.sha256)
    encoded_image = reader.read_payload(observation)
```

`DatasetReader` accepts an existing `DatasetStore` and a stable dataset ID.
It allows active and archived datasets and rejects missing or soft-deleted
datasets. `dataset` and `inventory` are metadata snapshots from reader
construction. `iter_observations()` uses a SQLite cursor and yields one
validated record at a time in stable `(kind, observation_id)` order. It never
loads payload bytes. `get_observation()` retrieves one known record.

`DatasetObservation.record` is decoded into the existing Phase 2.2 contract:

| Catalog kind | Decoded contract |
| --- | --- |
| `image_frame` | `ImageFrameMetadata` |
| `imu_sample` | `IMUSample` |
| `imu_batch` | `IMUSampleBatch` |
| `camera_calibration` | `CameraCalibration` |
| `camera_pose` | `CameraPose` |
| `drone_pose` | `DronePose` |
| `transform` | `TransformImport` |
| `telemetry` | `TelemetrySample` |

The observation retains its dataset ID, kind, stable observation ID, and
optional `PayloadReference` (dataset ID, SHA-256, and original package-relative
source path). Pydantic JSON-mode validation is used to restore tuple and enum
fields under the strict contract configuration.

`read_payload()` is explicit: it finds the catalog payload, checks the managed
content-addressed path, reads its bytes, and verifies both catalog size and
SHA-256 before returning the bytes. Missing catalog rows or files raise
`MissingPayloadError`; unsafe paths and digest/size mismatches raise
`IntegrityFailureError`. The input package and stored payload are not changed.
Because this method returns `bytes`, memory use for an explicit payload read is
the size of that one payload; metadata scans and temporal indexes do not load
payload bytes.

Unknown catalog kinds raise `UnsupportedObservationTypeError`; malformed JSON
or contracts raise `InvalidObservationError`. Invalid filters and IDs raise
`InvalidReaderQueryError`. Catalog lookup failures and deleted dataset states
have dedicated reader exceptions. Reader connections open the catalog with
SQLite `mode=ro`; query ordering uses an automatically cleaned temporary SQLite
file outside the dataset root.

## Temporal query semantics

Every temporal request names one exact `ClockTimeline` (`clock_domain` and
`clock_id`). Bounds are `Timestamp` contracts and must use that timeline.
`TemporalQuery` supports optional start/end bounds, inclusive or exclusive
boundaries, kind filters, ascending/descending order, and explicit static
`ClockSynchronization` mappings.

```python
from drone3d.contracts import ClockDomain, Timestamp, TimestampSemantics
from drone3d.datasets import ClockTimeline, TemporalQuery

timeline = ClockTimeline(
    clock_domain=ClockDomain.DEVICE,
    clock_id="camera-clock",
)
query = TemporalQuery(
    timeline=timeline,
    start=Timestamp(
        value_ns="1000000000",
        clock_domain=timeline.clock_domain,
        clock_id=timeline.clock_id,
        semantics=TimestampSemantics.EXPOSURE_MIDPOINT,
    ),
)
for timed in reader.query(query):
    # Original timestamp and any aligned/derived timeline timestamp are both kept.
    print(timed.original_timestamp, timed.timeline_timestamp, timed.uncertainty_ns)
```

For associated timestamps, a record is placed on the query timeline using, in
order: its source timestamp when the source clock matches; its Phase 2.2
contract-provided aligned timestamp when the target clock matches; or a
query-supplied source-to-query static mapping. No other clock conversion is
inferred. Missing mappings raise `IncompatibleClockDomainError`; records are
not silently dropped as incomparable. A calibration with no `calibrated_at`
timestamp is enumerable but has no temporal-query result.

`TimedObservation` retains the validated original observation and source
timestamp, plus the timestamp on the selected timeline, alignment category,
and synchronization uncertainty. Mapped timestamps use the declared offset
and preserve timestamp semantics; the source contract is never rewritten.
Range comparisons use the mapped central timestamp; uncertainty is reported
but does not widen or shift range boundaries. Static mappings do not compensate
clock drift.

Temporal queries read observation metadata into a temporary SQLite index and
sort there, so Python memory remains bounded rather than retaining all
observations. The temporary file is deleted when iteration ends or is closed.
Ordering is by selected timestamp and then ascending `(kind, observation_id)`;
that tie-break is the same in ascending and descending timestamp modes.
Calibration timestamps are considered when present. For an `IMUSampleBatch`,
the first sample's source timestamp is the batch's temporal ordering/filtering
key; batch samples are validated as ordered and share a source clock identity.

## Synchronization

`iter_synchronized_groups(images, imu_observations, maximum_temporal_distance_ns=...)`
consumes ascending `TimedObservation` iterators. Both streams must use exactly
the same timeline; callers must run them through `reader.query()` with the same
timeline and explicit mappings first.

The matcher uses deterministic, one-to-one greedy nearest-neighbor association:
for each image in time order, it selects the closest still-available IMU sample
within the configured inclusive distance. Ties prefer earlier timestamps, then
observation kind, ID, and sample ID. A sample is not reused. Batched IMU
observations are considered sample-by-sample, retaining the source batch
identity and each sample ID. Results distinguish `EXACT`, `NEAREST`,
`UNMATCHED_IMAGE`, and `UNMATCHED_IMU`; no interpolation or fabricated data is
performed. Expanded samples must remain globally ordered across batches; if
batch time ranges overlap or appear out of order, the matcher rejects the
stream rather than silently reordering or buffering the entire dataset.

For matched observations, `temporal_distance_ns` is the absolute distance
between their selected timeline values. `uncertainty_ns` is the conservative
sum of the image and IMU mapping uncertainties. An unmatched image group
explicitly reports missing nearby IMU; standalone unmatched IMU groups report
unused samples. Original source timestamps remain attached to both sides.

## Frame sequences

```python
from drone3d.datasets import ObservationKind, iter_frame_sequences

images = reader.query(
    TemporalQuery(
        timeline=timeline,
        kinds=(ObservationKind.IMAGE_FRAME,),
    )
)
sequences = iter_frame_sequences(
    images,
    sequence_length=8,
    stride=4,
    window_ns=2_000_000_000,
    maximum_gap_ns=500_000_000,
)
for sequence in sequences:
    print(sequence.start_timestamp, sequence.end_timestamp)
    print(sequence.temporal_gaps_ns)
```

Sequences contain observed image frames only. `sequence_length` is a frame
count; `stride` is the number of frames between sequence starts. Alternatively,
`temporal_stride_ns` spaces sequence starts by observed timestamp duration and
cannot be combined with a frame stride other than its default. `window_ns`,
when supplied, limits the observed first-to-last timestamp span. Optional
`maximum_gap_ns` reports intervals exceeding the caller's threshold in
`temporal_gaps_ns`; it does not infer a frame rate, create frames, or fill gaps.
The deque used by sequence construction is bounded by the requested sequence
length. Optional `imu_groups` associates one synchronization result with each
image frame in order; an unmatched-image result remains visible in
`imu_associations`. Unmatched IMU items consumed between image groups are
retained in `unmatched_imu_observations` for sequence windows containing the
next image; trailing unmatched items are attached to the final emitted
sequence. The synchronization iterator remains the complete unmatched-IMU
report, including when no full frame sequence is emitted.

## Errors and downstream integration

Enumeration and query do not silently skip malformed catalog rows. Reader,
query, and synchronization errors are raised with the affected operation or
clock identity. Payload errors are surfaced only when payload bytes are
requested; metadata enumeration remains independent of media integrity.

The reader, temporal query, synchronization iterator, and sequence iterator
form algorithm-independent interfaces for later visual reconstruction,
odometry, SLAM, or sensor-fusion adapters. This phase implements no such
algorithms, image decoding, unit conversion, coordinate transform application,
clock-drift correction, database writes, or hardware access.
