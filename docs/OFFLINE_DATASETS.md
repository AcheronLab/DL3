# Offline Dataset Management and Ingestion

DRONE LAB 3.0 provides a dependency-free offline dataset package under `drone3d.datasets`. It uses Phase 2.2 Pydantic contracts for observation validation and never requires FastAPI, network access, drone hardware, or scientific packages.

## Storage layout

A `DatasetStore` owns one storage root:

```text
<storage-root>/
├── catalog.sqlite3
├── datasets/
│   └── <dataset-id>/
│       └── payloads/
│           └── sha256/
│               └── <2-char-prefix>/
│                   └── <64-char-sha256>
└── .staging/
    └── <import-session>/
        └── <sha256>
```

- `catalog.sqlite3` is the authoritative dataset and observation catalog.
- `datasets/<dataset-id>/payloads/` contains immutable original media as SHA-256-addressed hard-linked files.
- `.staging/` contains temporary copies removed after import or startup recovery.
- Dataset IDs are 1–128 characters and may contain ASCII letters, digits, `_`, `-`, or `.`. `.` and `..` are forbidden.
- Original import files remain unchanged. Payload files are copies, never moved or rewritten.
- Managed storage directories and payload paths are checked against the configured root. Symlinked storage roots, payload directories, and payload files are rejected rather than followed.

Payload media type and format are metadata from the original source filename. The payload storage interface is intentionally separate from catalog operations and can later be adapted to an object store.

## SQLite catalog

The catalog schema is `PRAGMA user_version = 1` and uses four main tables:

- `datasets`: stable ID, name, description, dataset schema version, timestamps, source JSON, status, validation status, and metadata JSON.
- `payloads`: dataset ID, SHA-256, content-addressed storage path, size, media type, and format.
- `observations`: dataset ID, kind, stable observation ID, strict contract JSON, optional payload digest/path, and creation timestamp.
- `imports`: dataset ID, deterministic import ID, interchange format version, observation/payload counts, source JSON, and timestamp.

Foreign keys connect observations to datasets and payload rows. The catalog uses WAL journaling, foreign-key enforcement, and `BEGIN IMMEDIATE` for write transactions. A failed transaction rolls back catalog changes. New dataset directories are removed if registration fails.

Initialization accepts only schema version `1` and checks that its required tables and columns exist. Future versions, older nonzero versions, and unversioned databases containing tables are rejected; an empty unversioned database is initialized as version `1`. No migrations are implemented, and incompatible version-1 schemas are rejected rather than repaired.

## Dataset lifecycle

`DatasetStore` provides:

- `create_dataset()` and `get_dataset()`.
- discovery through `list_datasets()` and catalog/dataset statistics.
- partial, strict `DatasetUpdate` operations.
- active/archived status transitions.
- soft deletion through `delete_dataset(confirm=True)`.
- `restore_dataset()`.

Deletion changes catalog visibility and status only. It preserves the dataset directory, observations, and payload bytes; it does not recursively remove files. Repeating deletion is safe, and `restore_dataset()` reactivates the dataset. Physical purge is deliberately not implemented.

## Interchange format

The offline manifest format is:

- Format name: `drone3d.dataset`
- Format version: `1.0`
- File: `manifest.json`

`DatasetInterchangeManifest` supports the following validated observation records:

- `images`: image metadata plus a package-relative payload path.
- `imu_samples`: individual validated `IMUSample` contracts.
- `imu_batches`: validated `IMUSampleBatch` records with explicit observation IDs.
- `calibrations`: `CameraCalibration` records.
- `poses`: `CameraPose` or `DronePose` records with observation IDs.
- `transforms`: rigid transform, source timestamp, and provenance.
- `telemetry`: validated `TelemetrySample` records with observation IDs.

The manifest and all records use strict Pydantic validation. Payload paths must be normalized POSIX relative paths; absolute paths, backslashes, null bytes, empty or `.` components, `..` traversal, and symlinks resolved outside the package are rejected. Image payload bytes are stored opaquely by the catalog. The optional Pillow
adapter can later validate and decode supported PNG/JPEG observations without
rewriting the source payload. Other encodings and pixel layouts remain
unsupported by that adapter.

Observation IDs are unique within their `(kind, ID)` key. The catalog preserves original source timestamps and provenance. The importer does not create missing values or convert timestamps between clock domains.

## Import workflow

`DatasetStore.import_package(dataset_id, package_root)` performs these stages:

1. Resolve `manifest.json` beneath the package directory.
2. Strictly validate the manifest and all observation contracts.
3. Resolve and stage every image payload, computing size and SHA-256 while copying bytes.
4. Begin an immediate SQLite transaction and verify the dataset is active.
5. Calculate a deterministic import fingerprint from format, source, canonical observations, source paths, and payload digests.
6. Repeated imports of the same canonical fingerprint first verify the corresponding catalog observations and payload hashes, then return duplicate-count/idempotent results.
7. Reject an existing `(dataset, kind, observation ID)` when its contract JSON or payload reference differs.
8. Promote new payloads with exclusive creation and verify existing payload integrity.
9. Insert observation, payload, and import rows and mark the dataset valid.
10. Commit atomically, then remove staging data.

Any validation failure occurs before catalog writes. Observation, payload, and import rows are committed in one SQLite transaction. If a transaction fails, rows roll back and payload files created by that attempt are removed. A hard process interruption can leave staging data or an unregistered payload blob; startup `recover()` removes staging entries and unregistered files only when they use the managed `sha256/<prefix>/<digest>` layout. It preserves other files and directories, rejects symlinked storage paths, and is safe to repeat. Recovery does not repair missing or corrupted registered payloads.

## Integrity and consistency

SHA-256 and size are checked for all cataloged payloads. `verify_integrity()` reports missing, corrupt, mismatched, or unaddressable files. `check_consistency()` additionally checks observation JSON, missing payload references, payload integrity, and unregistered files under a dataset's payload directory.

Duplicate detection is content-addressed. Idempotency is both observation-ID and canonical-import-fingerprint based. The payload filename is immutable, and existing files are never overwritten.

## Storage interface boundary

`LocalPayloadStore` is the implemented filesystem backend. `ObservationStore` defines a small read interface for future storage backends. SQLite remains the catalog and metadata transaction authority. No Parquet or Zarr writer is implemented.

Parquet and Zarr integration is deliberately deferred. The observation rows and payload references are structured to permit future external data/index implementations, but this phase does not emit fake columnar files or scientific payload formats. Video decoding/extraction, physical dataset purge, and schema migration are
not implemented. Image payloads can be validated through the separate
media-processing layer; catalog storage semantics remain unchanged.

## Local application workflow

The local FastAPI application exposes dataset creation, inventory, package
import, quality assessment, and image processing. Its default data root is
`~/.local/share/drone3d`; set `DRONE3D_DATA_DIR` to choose another local path.
Quality assessments and processing-run metadata are kept in a separate
application-owned SQLite file beside the catalog, not in dataset records. The
UI can upload a ZIP archive up to 512 MiB with `manifest.json` at its root.
ZIP entry paths, entry count, and expanded size are checked before the package
importer runs.

The frontend previews original PNG/JPEG bytes only after the media pipeline
has verified and decoded the source. A processing run records decoded
dimensions, format, pixel hash, decoder version, and source hash separately;
it does not persist decoded pixels or alter the original payload.

## Offline example

```python
from pathlib import Path

from drone3d.datasets import DatasetStore

store = DatasetStore("./offline-data")
dataset = store.create_dataset(
    "Local flight 01",
    dataset_id="flight-01",
    description="Offline fixture data",
    metadata={"acquired_offline": True},
)

result = store.import_package(dataset.dataset_id, Path("./offline-package"))
print(result.added_observations, result.idempotent)
print(store.get_dataset_summary(dataset.dataset_id))
print(store.check_consistency(dataset.dataset_id))
```

A package for the example has:

```text
offline-package/
├── manifest.json
└── media/
    └── frame-001.rgb
```

Representative manifest fields:

```json
{
  "format": "drone3d.dataset",
  "format_version": "1.0",
  "source": {
    "source_id": "offline-camera-1",
    "source_type": "directory",
    "metadata": {"fixture": true}
  },
  "images": [
    {
      "payload_path": "media/frame-001.rgb",
      "metadata": {
        "frame_id": "frame-001",
        "sequence_number": 1,
        "capture_timestamp": {
          "value_ns": "1000000000",
          "clock_domain": "device",
          "semantics": "exposure_midpoint",
          "clock_id": "camera-1-clock"
        },
        "resolution": {"width": 640, "height": 480},
        "pixel_format": "rgb8",
        "color_space": "srgb",
        "channel_layout": "rgb",
        "camera_id": "camera-1"
      }
    }
  ]
}
```

No package entry is considered registered until all contract validation and catalog/payload operations succeed.
