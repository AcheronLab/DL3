# DRONE LAB 3.0

DRONE LAB 3.0 is an offline-first research workstation foundation for managing
drone datasets, validating metadata and payload integrity, inspecting supported
still images, and running bounded image-decoding preflight. It works without a
connected drone, GPU, external service, or model download.

## Current application workflow

The local application supports:

1. Creating and selecting datasets in a local SQLite catalog.
2. Importing the versioned `drone3d.dataset` interchange format from a ZIP
   package containing `manifest.json` at its root.
3. Inspecting dataset statistics, observation metadata, timestamps, clocks,
   payload references, and supported PNG/JPEG previews.
4. Running the existing dataset-quality checks with general, image-sequence,
   image+IMU, or pose-analysis readiness profiles.
5. Running Pillow-backed still-image decoding and reopening saved quality
   assessments and processing metadata without changing original dataset files.

Quality and integrity reports do not establish reconstruction, SLAM, or
algorithmic accuracy. Video decoding, Tello integration, reconstruction,
sensor fusion, AI inference, and GPU acceleration remain outside the
implemented offline workflow.

## Developer setup

Python 3.12 is required. Install the project and its test tools plus the
approved optional Pillow media extra:

```bash
poetry install --with dev --extras media
```

Install the frontend dependencies from the existing npm lockfile:

```bash
npm --prefix frontend ci
```

The locked frontend build toolchain requires Node.js `^20.19.0` or
`>=22.12.0`.

## Run the application

For a single local application serving a production-built frontend:

```bash
npm --prefix frontend run build
poetry run uvicorn drone3d.api.application:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>. When `frontend/dist/index.html` exists, FastAPI
serves the built UI and API from the same origin.

For frontend development with Vite hot reload, run the API in one terminal:

```bash
poetry run uvicorn drone3d.api.application:app --host 127.0.0.1 --port 8000
```

Then start Vite in another terminal:

```bash
npm --prefix frontend run dev
```

Open the local URL printed by Vite. Its `/api`, `/health`, and `/hardware`
requests proxy to `127.0.0.1:8000`.

The catalog and payloads default to `~/.local/share/drone3d`. Set
`DRONE3D_DATA_DIR` to use another local directory. Keep this application bound
to loopback unless deployment security and access control have been designed.

## Import a dataset package

Create a dataset in the UI, select it, then choose a ZIP package. The package
must have `manifest.json` at its root and contain each relative payload path
declared by the manifest. For example:

```text
recording/
├── manifest.json
└── media/
    └── frame-000001.png
```

From inside `recording/`, create the archive:

```bash
zip -r ../recording.zip manifest.json media/
```

The local API accepts archives up to 512 MiB and validates member paths,
symbolic links, entry count, and expanded size before import. Import validation
errors are shown in the UI; the dataset can be selected again and corrected
after an error. Reimporting an identical package is idempotent.

The manifest is versioned and strictly validated. See
[Offline Dataset Management and Ingestion](docs/OFFLINE_DATASETS.md) for the
package schema and storage semantics.

## Development checks

```bash
poetry check --lock
poetry run pytest -q
poetry run python -m compileall -q src/drone3d tests
npm --prefix frontend run build
git diff --check
```

The frontend currently has a production TypeScript/Vite build check; no
browser-test framework or browser binary is configured. Python API integration
tests exercise create/import/inspect/quality/decode/result-reopen workflows offline.
Verification runs and known limitations are recorded in
[docs/TEST_HISTORY.md](docs/TEST_HISTORY.md).

## Architecture and roadmap

See [Phase 0 decisions](docs/DRONE_LAB_3_0_PHASE0_DECISION.md),
[dataset quality and preflight](docs/DATASET_QUALITY_AND_PREFLIGHT.md), and
[media pipeline architecture](docs/MEDIA_PIPELINE_AND_DEPENDENCIES.md).
CPU correctness is the guaranteed baseline. GPU capability is not inferred
from the host, and optional drone, video, reconstruction, or learned-model
features require separate implementation and dependency approval.
