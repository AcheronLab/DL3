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
5. Running Pillow-backed still-image decoding and, with the optional `sfm`
   extra, calibrated CPU two-view sparse SfM; reopening quality, processing,
   and reconstruction history; and downloading verified JSON/PLY artifacts
   without changing original dataset files.

Quality and integrity reports do not establish reconstruction, SLAM, or
algorithmic accuracy. Video decoding, Tello integration, reconstruction,
sensor fusion, AI inference, and GPU acceleration remain outside the
implemented offline workflow.

## Developer setup

Python 3.12.x and Poetry 2.x are required (verified with Python 3.12.3 and
Poetry 2.5.2). When more than one Python version is installed, select the
supported interpreter and install the project, test tools, and approved
optional Pillow media extra:

```bash
poetry env use 3.12
poetry install --with dev --extras "media sfm"
```

Install the frontend dependencies from the existing npm lockfile:

```bash
npm --prefix frontend ci
```

The locked frontend build toolchain requires Node.js `^20.19.0` or
`>=22.12.0`.
The native smoke-test target requires CMake 3.20 or newer and a C++20 compiler
(verified with CMake 3.28.3 and GCC 13.3.0).

Install the pinned Playwright Chromium browser for real-browser acceptance
tests:

```bash
npm --prefix frontend exec -- playwright install chromium
```

On Linux hosts missing browser system libraries, install them with
`npm --prefix frontend exec -- playwright install --with-deps chromium`.
Run the end-to-end suite from the repository root with:

```bash
npm --prefix frontend run test:e2e
```

The suite starts the real API with an isolated temporary data directory and
removes its fixtures and results when it finishes.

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
npm --prefix frontend ci
npm --prefix frontend run build
npm --prefix frontend audit
npm --prefix frontend run test:e2e
cmake -S cpp -B /tmp/drone3d-cpp-build -DCMAKE_BUILD_TYPE=Debug
cmake --build /tmp/drone3d-cpp-build --parallel 2
ctest --test-dir /tmp/drone3d-cpp-build --output-on-failure
git diff --check
```

The frontend has a production TypeScript/Vite build check and a Playwright
Chromium end-to-end suite. Python API integration tests exercise
create/import/inspect/quality/decode/result-reopen workflows offline, including
synthetic reconstruction success, quality rejection, diagnostics persistence,
and artifact downloads. Browser/API evidence is synthetic-only and not a
real-world reconstruction validation claim.
Verification runs and known limitations are recorded in
[docs/TEST_HISTORY.md](docs/TEST_HISTORY.md). Reconstruction API results now
include optional canonical geometry, scale, algorithm, coordinate, environment,
and provenance metadata while remaining backward compatible. Reconstruction artifacts
also carry optional storage, run, dataset, observation, frame, scale, and creation provenance. Reconstruction
requests may omit `adapter_id` to use the existing ORB/SfM adapter or specify
an unavailable adapter ID to receive an explicit failure. The model-independent
adapter, canonical result, provenance, and evaluation boundaries are in
[docs/RECONSTRUCTION_ARCHITECTURE.md](docs/RECONSTRUCTION_ARCHITECTURE.md).

Phases 3.8A through 3.8D add model-independent benchmark contracts, a persistent
definition/plan/trial/aggregate store, deterministic trial execution through
the existing reconstruction and evaluation services, and descriptive
aggregation with explicit scientific comparability and acceptance outcomes.
Reconstruction contracts support variable inputs and typed output declarations; only the existing calibrated two-view ORB/SfM algorithm is implemented. Trials pin exact plan, dataset import revision, adapter/model identity, source frames,
run references, artifacts, and available provenance. Aggregates preserve
included and excluded trials, per-metric eligibility, comparability groups,
statistics, and criterion evidence. Interrupted RUNNING trials become
outcome-unknown and are not retried; neither execution nor aggregation claims
exactly-once or crash-atomic behavior. Phase 3.10A exposes evaluation and
benchmark lifecycle APIs; ground-truth discovery and metric-required benchmark
evaluation remain injected capabilities, and frontend workflows remain
deferred. See
[docs/EVALUATION_BENCHMARK_ARCHITECTURE.md](docs/EVALUATION_BENCHMARK_ARCHITECTURE.md)
for the audited domain model and deferred decisions.

## Architecture and roadmap

See [Phase 0 decisions](docs/DRONE_LAB_3_0_PHASE0_DECISION.md),
[dataset quality and preflight](docs/DATASET_QUALITY_AND_PREFLIGHT.md), and
[media pipeline architecture](docs/MEDIA_PIPELINE_AND_DEPENDENCIES.md).
CPU correctness is the guaranteed baseline. GPU capability is not inferred
from the host, and optional drone, video, reconstruction, or learned-model
features require separate implementation and dependency approval.
