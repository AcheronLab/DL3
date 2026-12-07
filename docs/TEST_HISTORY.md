# Test and Verification History

Only commands actually run in this workspace are recorded here. This log
describes local verification, not CI or deployment results.
Entries are chronological snapshots; later entries supersede earlier status
and dependency notes where the project changed.

## 2026-12-07 — Phase 3.10A evaluation and benchmark API integration

The local API now exposes evaluation validation/execution/history and benchmark definition registration/retrieval, planning, trial materialization/execution/history, and aggregate creation/retrieval/verification/history. Evaluation reports retain a canonical pose-input snapshot. API tests use temporary stores, synthetic image packages, and test-only adapter metadata; no algorithm is claimed from those fakes.

| Check | Command | Result |
| --- | --- | --- |
| Focused API/evaluation/benchmark | `poetry run pytest -q tests/test_api_evaluation_benchmark.py tests/test_api.py tests/test_evaluation_core.py tests/test_benchmark_planning.py tests/test_benchmark_registry.py tests/test_benchmark_contracts.py` | Passed: **171 passed**, 1 existing Starlette/httpx deprecation warning. |
| Full Python suite | `poetry run pytest -q` | Passed: **316 passed**, 1 existing Starlette/httpx deprecation warning. |
| SQLite migration slice | `poetry run pytest -q tests/test_evaluation_core.py tests/test_benchmark_registry.py tests/test_benchmark_planning.py -k 'migration or schema_v'` | Passed: **11 passed, 82 deselected**. |
| C++ | `cmake -S . -B build && cmake --build build && ctest --test-dir build --output-on-failure` | Passed: **1/1**. |
| Frontend production build | `npm run build` | Passed. |
| Playwright | `npm run test:e2e` | Build passed; browser execution blocked because the Chromium binary is not installed. |
| Static checks | `poetry check --lock`, `python -m compileall -q src tests`, `git diff --check` | Passed. |
| Optional dependencies | Import availability check | NumPy/OpenCV/Pillow installed; PyTorch absent. |

## 2026-12-07 — Phase 3.9D artifact integrity and aggregate snapshots

Phase 3.9D hardens reconstruction artifact containment and verification. Artifact paths are validated against a resolved storage root, dataset IDs and digests are checked, payload files reject symlinks, writes use exclusive atomic replacement, and retrieval verifies size and SHA-256. Artifact metadata can retain exact import, algorithm/model/checkpoint, coordinate, scale, and serializer provenance.

Application state schema 8 adds canonical aggregate `snapshot_json` and `snapshot_sha256` columns. Schema 7 rows remain readable with absent snapshots; new aggregates retain the canonical source trial/reconstruction/evaluation snapshot. Tampered or incomplete new snapshots fail independently of mutable source rows.

Verification at Phase 3.9D closure: focused artifact/reconstruction/benchmark/migration suite passed 177 tests; full Python suite passed 310 tests; migration slice passed 11 tests; C++ 1/1 and frontend build passed. Playwright browser execution was blocked by the missing Chromium binary.

## 2026-12-07 — Phase 3.9C reconstruction architecture generalization

Phase 3.9C adds additive variable-length input, typed output collection, generalized successful-run, and adapter capability contracts. Existing ORB/SfM remains the sole implemented reconstruction algorithm and retains its exact two-image and sparse-relative-unknown-scale behavior. Contract-level pose-only, dense, depth, confidence, mesh, and mixed declarations are tested without implementing those algorithms.

Verification: focused reconstruction/evaluation/benchmark suite passed 179 tests; reconstruction/SfM compatibility passed 36 tests; migration slice passed 11 tests; full Python suite passed 307 tests with one existing FastAPI/httpx deprecation warning. Frontend production build passed. C++ smoke test passed 1/1. Playwright build passed but browser execution was blocked because Chromium was not installed.

## 2026-12-07 — Phase 3.9B revision-scoped dataset access

| Check | Command | Result |
| --- | --- | --- |
| Revision-focused dataset/reader/reconstruction/benchmark suite | `poetry run pytest -q tests/test_datasets.py tests/test_dataset_processing.py tests/test_reconstruction.py tests/test_benchmark_planning.py tests/test_benchmark_contracts.py` | Passed: **150 passed**. |

This phase adds catalog schema 2, canonical `import_observations` membership,
exact import reader validation, trial/selection identity guards, and real
package-import planning coverage. Legacy schema migration preserves observations
without inventing membership.

## 2026-12-07 — Phase 3.9A platform architecture and scientific-integrity audit

Scope: read-only audit of dataset/import identity, payload storage, temporal and
quality paths, reconstruction/evaluation/benchmark services, SQLite schemas,
API/frontend reachability, C++ responsibilities, optional imports, Saru
compatibility notes, and performance evidence. Findings and proposed phases are
recorded in `docs/PLATFORM_ARCHITECTURE_AUDIT.md`. No runtime source, schemas,
dependencies, datasets, or model weights were changed for this audit.

| Check | Command | Result |
| --- | --- | --- |
| Full Python suite | `poetry run python -m pytest -q` | Passed: **298 passed**, 1 existing Starlette/httpx deprecation warning. |
| Historical SQLite migrations | `poetry run python -m pytest -q tests/test_evaluation_core.py tests/test_benchmark_registry.py tests/test_benchmark_planning.py -k 'migration or schema_v'` | Passed: **11 passed** across supported application-state schemas 1–6, including schema 6-to-7 aggregate-table migration. |
| Poetry lock consistency | `poetry check --lock` | Passed (`All set!`). |
| Python compilation | `poetry run python -m compileall -q src/drone3d tests` | Passed (exit 0). |
| Optional-import boundary | `poetry run python -c "import sys; import drone3d.benchmarking; import drone3d.contracts.benchmark_aggregation; assert not {'numpy', 'cv2', 'torch'} & sys.modules.keys()"` | Passed; NumPy, OpenCV, and PyTorch remain unloaded. |
| C++ configure/build/CTest | `cmake -S cpp -B /tmp/drone3d-phase39a-cpp-build -DCMAKE_BUILD_TYPE=Debug && cmake --build /tmp/drone3d-phase39a-cpp-build --parallel 2 && ctest --test-dir /tmp/drone3d-phase39a-cpp-build --output-on-failure` | Passed: build successful, **1/1** smoke test. |
| Frontend production build | `npm --prefix frontend run build` | Not run successfully: `tsc` was not installed (`frontend/node_modules` absent). Dependencies were not installed under audit scope restrictions. |
| Diff whitespace | `git diff --check` | Passed (exit 0). |

The separate Saru checkout was not present at `/workspaces/saru`; its current
source and tests could not be inspected or rerun. The compatibility matrix uses
only conventions already recorded in DRONE LAB documentation. No Saru
integration or implementation claims are made.

## 2026-12-07 — Phase 3.8D benchmark aggregation and scientific comparison

Scope: typed aggregation contracts, trial/metric eligibility, Phase 3.8A
comparability extension, deterministic descriptive statistics, acceptance
outcomes, additive schema-7 persistence, and immutable input-snapshot identity.

| Check | Command | Result |
| --- | --- | --- |
| Focused benchmark/reconstruction/evaluation tests | `poetry run python -m pytest -q tests/test_benchmark_contracts.py tests/test_benchmark_planning.py tests/test_benchmark_registry.py tests/test_reconstruction.py tests/test_evaluation_core.py` | Passed: **155 passed**. |
| Full Python suite | `poetry run python -m pytest -q` | Passed: **298 passed**, 1 existing Starlette/httpx deprecation warning. |
| Historical SQLite migrations | `poetry run python -m pytest -q tests/test_evaluation_core.py tests/test_benchmark_registry.py tests/test_benchmark_planning.py -k 'migration or schema_v'` | Passed: **11 passed**. Covers application state schemas 1–4, benchmark registry schemas 4/5, and schema 6-to-7 with trial JSON preserved. |
| Lock consistency | `poetry check --lock` | Passed (`All set!`). |
| Python compilation | `poetry run python -m compileall -q src/drone3d tests` | Passed (exit 0). |
| Optional-import boundary | `poetry run python -c "import sys; import drone3d.benchmarking; import drone3d.contracts.benchmark_aggregation; assert not {'numpy', 'cv2', 'torch'} & sys.modules.keys()"` | Passed; benchmark aggregation imports no NumPy, OpenCV, or PyTorch. |
| Diff whitespace | `git diff --check` | Passed (exit 0). |

Synthetic regressions cover multi-trial and single-trial statistics, empty
groups, Type-7 quantiles, population standard deviation (`ddof=0`), large finite
values, missing/invalid/partial/unsupported/non-finite metrics, failed/invalid/
cancelled/unsupported/outcome-unknown trials, reconstruction-only trials,
metric-specific eligibility, model subgroups, dataset/configuration/unit/frame
comparability, acceptance pass/fail/indeterminate cases, persistence,
duplicate conflicts, tampering, and changing trial snapshots. No datasets,
checkpoints, model weights, or new dependencies were downloaded or added.

## 2026-12-07 — Phase 3.8C benchmark trial execution and result capture

Scope: public trial execution interfaces, deterministic materialization,
SQLite trial persistence/recovery, shared reconstruction/evaluation orchestration,
and provenance capture. The existing schema-5-to-6 migration adds the trial
table transactionally without rewriting historical records.

| Check | Command | Result |
| --- | --- | --- |
| Focused benchmark/reconstruction/evaluation tests | `poetry run python -m pytest -q tests/test_benchmark_contracts.py tests/test_benchmark_planning.py tests/test_benchmark_registry.py tests/test_reconstruction.py tests/test_evaluation_core.py` | Passed: **128 passed**. |
| Full Python suite | `poetry run python -m pytest -q` | Passed: **271 passed**, 1 existing Starlette/httpx deprecation warning. |
| Benchmark SQLite persistence/migrations | `poetry run python -m pytest -q tests/test_benchmark_registry.py` | Passed: **6 passed**, including legacy schema 4-to-6 preservation and schema 5-to-6 additive migration/retrieval. |
| Lock consistency | `poetry check --lock` | Passed (`All set!`). |
| Python compilation | `poetry run python -m compileall -q src/drone3d tests` | Passed (exit 0). |
| Optional-import boundary | `poetry run python -c "import sys; import drone3d.benchmarking; assert not {'numpy', 'cv2', 'torch'} & sys.modules.keys()"` | Passed; importing benchmark planning/execution does not import NumPy, OpenCV, or PyTorch. |
| Diff whitespace | `git diff --check` | Passed (exit 0). |

The focused regressions cover exported lifecycle transitions, deterministic
trial/attempt identity, exact source and dataset references, duplicate
materialization rejection, PENDING versus RUNNING interruption recovery,
terminal immutability, reconstruction-only success, provenance availability,
reconstruction failure with its run reference retained, successful evaluation
report capture/configuration forwarding, and required evaluation failure
preventing a successful trial. No datasets, checkpoints, or model weights were
downloaded. The pre-existing optional `media` and `sfm`
extras were installed from the lockfile only to collect and run the complete
test suite; no dependency or lockfile changes were made.

## 2026-12-02 — Offline application and roadmap integration

Scope: Pillow-backed media pipeline, dataset API and ZIP import, persisted
processing metadata, React dataset workflow, and dependency-free geometry and
evaluation baseline.

| Check | Command | Result |
| --- | --- | --- |
| Poetry manifest and lock | `poetry check --lock` | Passed (`All set!`). |
| Full Python tests | `poetry run pytest -q` | Passed: **111 passed** in 3.05s. |
| Python syntax/bytecode compilation | `poetry run python -m compileall -q src/drone3d tests` | Passed (exit 0). |
| Frontend TypeScript and production bundle | `npm --prefix frontend run build` | Passed with Vite 5.4.21; 31 modules transformed. |
| Diff whitespace validation | `git diff --check` | Passed (exit 0). |
| Local application smoke test | Started `poetry run uvicorn drone3d.api.application:app --host 127.0.0.1 --port 8765`; fetched `/health`, `/`, and `/api/not-a-route` with `curl` | Passed: health 200, built UI served at `/`, unknown API returns JSON 404. Server stopped after the check. |

The API integration tests exercise dataset creation, ZIP import, observation
and timestamp inspection, quality reporting, source image preview, real Pillow
decoding, and reopening persisted processing metadata from a new app instance.
They also verify saved quality-report history survives reopening.
Geometry tests cover rigid/similarity transforms, Sim(3)/SE(3) trajectory
alignment, depth metrics, frame validation, and invalid input handling.

## Historical frontend package audit findings

This snapshot predates the Vite 8 upgrade recorded in Phase 2.7 below.

`npm --prefix frontend audit --json` was run locally after the dependency
install and Vite patch. It exited nonzero and reported **3 advisories (2
moderate, 1 high)** in the existing development toolchain (`vite`,
`@vitejs/plugin-react`, and transitive `esbuild`). Vite was patched from 5.4.11
to 5.4.21, which builds successfully, but npm reports that the remaining
advisory set needs a breaking Vite 8 upgrade. That major upgrade was not
applied. The development server should remain bound to loopback; a future
toolchain upgrade needs a compatibility review.

No browser automation framework is configured in the existing frontend
package. UI interactions are type-checked and the production bundle is built;
end-to-end browser behavior has not been independently automated.

## 2026-12-02 — Phase 2.7 integration, audit, and numerical validation

Scope: React/Vite and API integration review, npm advisory remediation,
geometry stability/invalid-input checks, ZIP/import error handling, and
verification of available local browser tooling.

| Check | Command | Result |
| --- | --- | --- |
| Python lock consistency | `poetry check --lock` | Passed (`All set!`). |
| Full Python tests | `poetry run pytest -q` | Passed: **119 passed** in 3.12s. |
| Python compile | `poetry run python -m compileall -q src/drone3d tests` | Passed (exit 0). |
| Frontend lock reinstall | `npm --prefix frontend ci` | Passed; 72 packages added, audit reported 0 vulnerabilities. |
| Frontend type-check and production build | `npm --prefix frontend run build` | Passed with Vite 8.4.1; 15 modules transformed. |
| Frontend dependency audit | `npm --prefix frontend audit` | Passed: **0 vulnerabilities**. |
| Whitespace validation | `git diff --check` | Passed (exit 0). |
| Live API / frontend smoke | `poetry run uvicorn drone3d.api.application:app --host 127.0.0.1 --port 8000`; `npm --prefix frontend run dev -- --host 127.0.0.1 --port 5176 --strictPort`; `curl http://127.0.0.1:8000/health`, `curl http://127.0.0.1:5176/`, `curl http://127.0.0.1:5176/health`, `curl http://127.0.0.1:5176/api/not-a-route` | Passed: health and frontend return 200; Vite proxy reaches API; unknown API returns JSON 404. Both servers were stopped after verification. |

The API tests now cover invalid dataset inputs, deleted datasets, ZIP
traversal and file/directory collisions, pagination boundaries, corrupt image
preview and decode errors, saved quality/processing history, and application
state migration/refusal behavior. Geometry tests cover identity, known rigid
and similarity transforms, small-coordinate numerical stability, deterministic
alignment, underconstrained trajectories, empty/mismatched paths, masked
depth samples, and explicit rejection of unmasked non-finite/nonpositive depth.

### Browser status at the time (superseded by Phase 2.8 below)

No Chromium, Chrome, Firefox, Playwright, Selenium, or pytest browser plugin
was present in the inspected environment or frontend dependencies. Therefore
the requested real-browser workflow, browser console/network inspection,
responsive visual verification, and keyboard/screen-reader browser checks
remain **not run**. No browser dependency or binary was installed without
approval. The npm registry reports `@playwright/test` 1.65.2 requires Node
`>=20`; exact next-phase proposal:

```bash
npm --prefix frontend install --save-dev --save-exact @playwright/test@1.65.2
npm --prefix frontend exec -- playwright install chromium
```

The second command downloads a Chromium browser binary. Both the package and
browser installation require approval before real-browser automation can be
added and run.

### Dependency security review

Before the toolchain upgrade, npm audit reported three advisories in Vite
5.4.21, transitive esbuild 0.21.5, and `@vitejs/plugin-react` 4.3.3. The user
approved remediation including a Vite major upgrade. Vite 8.4.1 requires Node
`^20.19.0 || >=22.12.0`; this host's Node 24.22.2 satisfies that requirement.
The originally suggested React plugin 4.7.0 does not declare Vite 8 peer
compatibility, so the compatible `@vitejs/plugin-react` 5.2.0 was selected.
The updated lockfile no longer includes esbuild as a direct installed tool;
final `npm audit` reports zero vulnerabilities.

Python dependency versions and the Poetry lock were checked, but no
independent Python vulnerability scan was performed: `pip-audit` is not
installed, and no audit package was added. The local API remains unauthenticated
and intended for loopback-only use; do not expose it on a network without an
access-control design.

## 2026-12-02 — Phase 2.7 follow-up verification

Scope: frontend state/error fixes, clean-install Python test dependency,
geometry edge cases, live HTTP workflow, and current dependency advisory scan.

| Check | Command | Result |
| --- | --- | --- |
| Corrected Python test dependency | `poetry install --with dev --extras media` | Passed from lock; replaced the incorrect dev dependency `httpx2` with the `httpx` package required by FastAPI `TestClient`. |
| Python lock consistency | `poetry check --lock` | Passed (`All set!`). |
| Full Python tests | `poetry run pytest -q` | Passed: **121 passed** in 3.59s. |
| API and geometry regression tests | `poetry run pytest tests/test_api.py tests/test_geometry_evaluation.py -q` | Passed: **29 passed** in 0.83s. |
| Python compile | `poetry run python -m compileall -q src/drone3d tests` | Passed (exit 0). |
| Frontend dependency restore | `npm --prefix frontend ci` | Passed; 72 packages installed from lock, 0 audit findings. |
| Frontend type-check and production build | `npm --prefix frontend run build` | Passed with Vite 8.4.1; 15 modules transformed. |
| Frontend advisory audit | `npm --prefix frontend audit` | Passed: **0 vulnerabilities**. |
| Python lock advisory check | Queried all 24 exact locked packages through the public OSV batch API using Python stdlib `tomllib` and `urllib` | No known advisories returned for the locked versions. `pip-audit` remains unavailable and was not installed. |
| Live HTTP workflow | Temporary loopback Uvicorn server; fetched `/`, created dataset, imported a valid PNG package, inspected observations, assessed quality, previewed and decoded the image, checked persisted history, restarted the API, and re-read runs/history | Passed. Expected unknown-route JSON 404 was also verified; no unexpected API failures occurred in the normal flow. |
| Whitespace validation | `git diff --check` | Passed (exit 0). |

The UI fixes retain a saved quality assessment when a dataset is refreshed,
show failed decoder results as errors rather than green success notices, use
the shared HTTP error parser for ZIP imports, keep image-preview failures
local and accessible, and prevent stale observation-page responses from
overwriting the active dataset. The frontend build and API workflow passed;
without a browser, these React interactions were not exercised in a rendered
browser.

Geometry regression coverage now explicitly includes zero-length trajectories,
non-finite coordinates rejected by the geometry contract, exact single-sample
depth metrics, and non-finite depth metric overflow rejection. Existing tests
also cover identity, known rigid and similarity transforms, degeneracy,
insufficient correspondences, depth masking, and deterministic alignment.

### Browser/audit status at the time (superseded by later entries)

No Chromium/Chrome/Firefox binary, Playwright/Puppeteer/Selenium package,
browser-test runner, or browser interaction tool was available. Therefore the
requested real-browser journey, browser console and network assertions,
responsive viewport checks, and keyboard navigation checks remain **not run**.
The live HTTP workflow and API tests do not substitute for browser verification.
No browser dependency or browser binary was installed without approval. The
exact proposal remains:

```bash
npm --prefix frontend install --save-dev --save-exact @playwright/test@1.65.2
npm --prefix frontend exec -- playwright install chromium
```

The second command downloads Chromium. The recorded Node runtime is
`v24.22.2`, compatible with the proposed Playwright release.

The three previously reported npm advisories affected Vite 5.4.21 and direct
development dependency `@vitejs/plugin-react` 4.3.3, with esbuild 0.21.5
transitive under Vite. These are development/build-server dependencies, not
shipped production React runtime code; their development-server paths matter
while the dev server is running, so loopback binding remains required. The
checked-in/current toolchain is Vite 8.4.1 plus `@vitejs/plugin-react` 5.2.0;
`npm ls vite @vitejs/plugin-react esbuild --all` shows no installed esbuild,
and current `npm audit` reports zero advisories. No further framework upgrade
was made in this follow-up.

### Remaining roadmap status

No further roadmap phase could be responsibly advanced offline without
inventing validation data or adding unapproved runtime dependencies. Phase 2
external validation needs a real external dataset and adapter conventions;
Phase 3 needs an approved reconstruction baseline, dataset, and licenses;
Phase 4 needs an approved video decoder and representative codec fixtures;
Phases 5–7 need connected hardware, calibrated flight data, or a verified
deployment target; Phase 8 needs a validated depth/map stream and map
contracts; Phase 9 depends on these artifacts. See
[`IMPLEMENTATION_PLAN.md`](IMPLEMENTATION_PLAN.md) for phase-specific blockers.

### Reproduction commands

From the repository root, the verified lock, test, build, and frontend-audit
commands are:

```bash
poetry install --with dev --extras media
npm --prefix frontend ci
poetry check --lock
poetry run pytest -q
poetry run python -m compileall -q src/drone3d tests
npm --prefix frontend run build
npm --prefix frontend audit
```

For the API/geometry subset:

```bash
poetry run pytest tests/test_api.py tests/test_geometry_evaluation.py -q
```

To start the local app after building:

```bash
poetry run uvicorn drone3d.api.application:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>. Browser automation remains blocked pending
approval for the Playwright package and Chromium installation above.

## 2026-12-02 — Phase 2.8 real-browser acceptance

Scope: actual Chromium interaction with the built React application and live
FastAPI backend, isolated temporary catalog/payload storage, persistence,
error recovery, dataset switching, pagination, and responsive UI checks.

| Check | Command | Result |
| --- | --- | --- |
| Browser acceptance suite | `npm --prefix frontend run test:e2e` | Passed: **7 passed, 0 failed** in 39.3s on the final current-checkout run. The script runs the TypeScript/Vite production build before Playwright. |
| Browser/runtime versions | Node `v24.22.2`, npm `11.19.1`, Playwright `1.65.2`, Chromium `159.0.8154.6`, Vite `8.4.1`, TypeScript `5.6.3` | Verified from the running Chromium instance and installed frontend packages. |
| Isolated backend | Playwright webServer starts Uvicorn on loopback with `DRONE3D_DATA_DIR` inside a generated temporary directory | Passed; actual API requests and package imports are used. Fixtures, database, payloads, and test artifacts are removed at teardown. |
| Responsive UI | Chromium viewports `375 × 812`, `768 × 1024`, and `1440 × 900` | Passed: no horizontal overflow; navigation and active-dataset selector remain visible and switch datasets; image preview stays within the viewport. |
| Browser interaction and accessibility | E2E locators, visible focus assertion, named form controls, live status and alert roles | Passed for keyboard-visible focus, labeled fields, loading/disabled actions, textual status and error feedback. |
| Whitespace validation | `git diff --check` | Passed (exit 0). |

The browser suite covers the initial empty state, dataset creation, valid and
invalid ZIP imports, a corrupt image payload, rendered 2 × 2 PNG preview,
quality assessment and its reported status, successful and failed decoding,
processing and quality history after reload, empty datasets, missing media,
API/network failures and recovery, delayed loading states, 502-item
observation pagination, and a delayed response while switching datasets.
No success API responses are mocked; route interception is limited to delays
and deliberate failure cases. All test data is generated locally.

Install and run the browser tests from the repository root:

```bash
npm --prefix frontend ci
npm --prefix frontend exec -- playwright install chromium
npm --prefix frontend run test:e2e
```

Linux systems that do not already have the required OS libraries can install
them with `npm --prefix frontend exec -- playwright install --with-deps chromium`.
The suite was run in the current Linux dev container with Chromium installed.
It does not perform screen-reader testing or certify production browser
support beyond the pinned Chromium build; those remain limitations.

Final Phase 2.8 verification against the current checkout:

| Required check | Command | Result |
| --- | --- | --- |
| Python lock validation | `poetry check --lock` | Passed. |
| Full Python suite | `poetry run pytest -q` | Passed: **140 passed** in 14.47s. |
| Python compile | `poetry run python -m compileall -q src/drone3d tests` | Passed (exit 0). |
| Frontend lock install | `npm --prefix frontend ci` | Passed: 75 packages installed; 0 audit findings. |
| Frontend production build | `npm --prefix frontend run build` | Passed with Vite 8.4.1 and TypeScript 5.6.3. |
| Frontend audit | `npm --prefix frontend audit` | Passed: **0 vulnerabilities**. |
| Complete browser suite | `npm --prefix frontend run test:e2e` | Passed: **7 passed, 0 failed** in 39.3s using the real API and isolated temporary storage. |
| Whitespace validation | `git diff --check` | Passed (exit 0). |

The latest browser run recorded zero browser console errors and zero failed
API responses in the normal dataset-to-processing flow. Deliberate invalid
input, unavailable media, and network-interruption cases assert their explicit
error feedback; image preview of corrupt bytes intentionally returns HTTP 415.

## 2026-12-02 — Phase 2.9 cross-layer release readiness

Scope: review the preserved Phase 2.8 worktree, reproduce the Python stack in
a fresh isolated Poetry environment, verify the existing C++ CMake/CTest
target, and rerun frontend and browser acceptance from the npm lockfile.

| Check | Command | Result |
| --- | --- | --- |
| Python environment and locked installation | `env -u VIRTUAL_ENV POETRY_VIRTUALENVS_PATH=/tmp/drone3d-phase29-poetry-1Ork37 poetry install --with dev --extras media` | Passed in a newly created temporary virtualenv: 23 locked packages installed, including Pillow 13.0.0; package imports resolved inside that virtualenv, not system site-packages. |
| Python lock validation | `poetry check --lock` | Passed (`All set!`). |
| Full Python suite | `poetry run pytest -q` | Passed: **121 passed** in 2.80s. The same 121 tests also passed in the isolated temporary environment. |
| API/dataset integration subset | `poetry run pytest tests/test_api.py tests/test_dataset_processing.py tests/test_datasets.py -q` | Passed: **51 passed** in 1.74s. |
| Python compile | `poetry run python -m compileall -q src/drone3d tests` | Passed (exit 0). |
| Native configure | `cmake -S cpp -B /tmp/drone3d-phase29-cpp-build -DCMAKE_BUILD_TYPE=Debug` | Passed with CMake 3.28.3 and GNU C++ 13.3.0. Build directory is outside the worktree. |
| Native build | `cmake --build /tmp/drone3d-phase29-cpp-build --parallel 2` | Passed: `drone3d_native` and `drone3d_smoke_test` built. |
| Registered native tests | `ctest --test-dir /tmp/drone3d-phase29-cpp-build --output-on-failure` | Passed: **1/1** (`drone3d.smoke_test`). This is a version/header smoke test, not a reconstruction implementation. |
| Frontend lock install | `npm --prefix frontend ci` | Passed: 75 packages installed; 0 audit findings. |
| Frontend production build | `npm --prefix frontend run build` | Passed with TypeScript 5.6.3 and Vite 8.4.1. |
| Frontend security audit | `npm --prefix frontend audit` | Passed: **0 vulnerabilities**. |
| Browser end-to-end suite | `npm --prefix frontend run test:e2e` | Passed: **6 passed, 0 failed** in 27.5s, using Playwright 1.65.2 and Chromium 159.0.8154.6 against the real backend and isolated temporary data. |
| Whitespace validation | `git diff --check` | Passed after documentation updates (exit 0). |

## 2026-12-03 - Phase 3.1 reconstruction preflight and history

| Check | Command | Result |
| --- | --- | --- |
| Focused reconstruction tests | `poetry -C /workspaces/saru run pytest -q /workspaces/saru/tests/test_reconstruction.py /workspaces/saru/tests/test_api.py::test_reconstruction_preflight_and_run_persist_failure_history /workspaces/saru/tests/test_api.py::test_application_result_store_adds_quality_history_to_schema_version_one` | Passed: **5 passed**. |
| Full Python suite | `poetry -C /workspaces/saru run pytest -q` | Passed: **125 passed** in 2.63s. |
| Python compile | `poetry -C /workspaces/saru run python -m compileall -q /workspaces/saru/src/drone3d /workspaces/saru/tests` | Passed (exit 0). |
| C++ configure/build/test | `cmake -S /workspaces/saru/cpp -B /tmp/drone3d-phase31-cpp-build -DCMAKE_BUILD_TYPE=Debug && cmake --build ... && ctest ...` | Passed: **1/1** native smoke test. |
| Frontend production build | `npm --prefix /workspaces/saru/frontend run build` | Passed with TypeScript 5.6.3 and Vite 8.4.1. |
| Frontend security audit | `npm --prefix /workspaces/saru/frontend audit` | Passed: **0 vulnerabilities**. |
| Playwright acceptance suite | `npm --prefix /workspaces/saru/frontend run test:e2e` | Passed: **6 passed**, 32.1s. |
| Whitespace validation | `git diff --check` | Passed (exit 0). |

Phase 3.1 adds dependency-free preflight, an explicit unconfigured algorithm
boundary, an additive application-state schema v3 reconstruction history table,
API routes, and a frontend status/history view. It does not implement sparse
SfM geometry, point-cloud artifacts, image matching, triangulation, or binary
artifact persistence. Missing algorithms return and persist
`not_implemented`; failed preflight states remain explicit and non-successful.

Toolchain observed for this verification: Python 3.12.3 selected by Poetry
2.5.2 (the shell's active Python 3.14.2 is outside the declared range), Node
24.22.2, npm 11.19.1, CMake 3.28.3, GNU C++ 13.3.0, Vite 8.4.1, TypeScript
5.6.3, Playwright 1.65.2, and Chromium 159.0.8154.6. Frontend packages are
installed from the project lockfile; Playwright is a development dependency.
## 2026-12-03 - Phase 3.4 geometric hardening and artifact access

| Check | Command | Result |
| --- | --- | --- |
| Multi-seed ground truth | `poetry run pytest -q tests/test_sfm.py::test_multi_seed_ground_truth_geometry_metrics -s` | Passed; measured results recorded below. |
| Artifact/API integration | `poetry run pytest -q tests/test_sfm.py tests/test_api.py tests/test_reconstruction.py` | Passed: **34 passed** after pending/terminal persistence hardening. |
| Browser success/reload workflow | `npm --prefix frontend run test:e2e` | Passed: **7 passed** in 24.7s, including real synthetic SfM success and artifact links. |

Measured ground truth across seeds 314159, 271828, 161803, and 57721:

- Rotation error: 1.425°, 0.628°, 0.736°, 0.340°.
- Translation-direction angular error with monocular sign ambiguity accounted for: 13.586°, 11.212°, 8.702°, 7.713°.
- Positive-depth ratio: 1.000 in every seed.
- Triangulated points: 281, 258, 245, 259.
- Median reprojection error: 0.252001, 0.254072, 0.206648, 0.275486 pixels.
- P95 reprojection for the single-measurement fixture equals the median at each seed; percentile distribution automation is not yet a repeated benchmark.

The real 640x480 API success run reported 281 geometric inliers, 281 triangulated
points, 3.770° median parallax, 0.252-pixel median reprojection error, JSON and
PLY artifacts, and unknown-relative-scale poses.

Repeated detector/matcher benchmark over 7 runs: median 0.054427 seconds,
p95 0.056263 seconds, 81,484 KiB peak RSS, 1,200 features per view, and 338
mutual matches. Complete-pipeline cold/warm timing is not yet benchmarked.

## 2026-12-03 - Phase 3.5 false-pose acceptance investigation

| Check | Command | Result |
| --- | --- | --- |
| Deterministic 4-seed × 4-ratio experiment | `poetry run pytest -q -s tests/test_sfm.py::test_seeded_ratio_threshold_matrix` | Passed: **16 configurations**; all geometric and pose diagnostics printed and recorded below. |
| Ground-truth and rejection regression | `poetry run pytest -q tests/test_sfm.py::test_multi_seed_ground_truth_geometry_metrics tests/test_sfm.py::test_spatially_concentrated_correspondences_are_rejected` | Passed: correct seed/ratio rejection and concentrated-region rejection. |
| Focused SfM tests | `poetry run pytest -q tests/test_sfm.py` | Passed: **13 passed**. |
| SfM/API/reconstruction integration | `poetry run pytest -q tests/test_sfm.py tests/test_api.py tests/test_reconstruction.py` | Passed: **39 passed**. |
| Full Python suite | `poetry run pytest -q` | Passed: **142 passed**. |
| Python compilation | `poetry run python -m compileall -q src/drone3d tests` | Passed (exit 0). |

Experiment configuration: Python 3.12.3, OpenCV 4.12.0, ORB maximum
features 1200, default `SfmConfig`, ratio thresholds 0.75/0.70/0.65/0.60,
with OpenCV RNG reset to 123456 immediately before each geometry run. Each
seed's rendered input pair is reused unchanged across its four thresholds.
“Positive-depth support” is the bounded, finite triangulated point count
divided by raw essential-matrix RANSAC inliers; it is not the fraction of
ground-truth synthetic landmarks that happen to be in front of a camera.

| Seed | Ratio | Tentative matches | Essential inliers (ratio) | Pose inliers (ratio) | Homography support (ratio) | Rotation error ° | Translation error ° | Positive-depth support | Median parallax ° | Median reprojection px | Triangulated points |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 314159 | .75 | 376 | 313 (.832) | 313 (.832) | 73 (.194) | .51 | 7.11 | 1.000 | 2.263 | .2494 | 313 |
| 314159 | .70 | 325 | 285 (.877) | 285 (.877) | 67 (.206) | .38 | 6.35 | 1.000 | 2.715 | .1894 | 285 |
| 314159 | .65 | 263 | 233 (.886) | 233 (.886) | 60 (.228) | .32 | 2.21 | 1.000 | 2.244 | .1765 | 233 |
| 314159 | .60 | 218 | 198 (.908) | 198 (.908) | 54 (.248) | .26 | 2.36 | 1.000 | 2.528 | .2594 | 198 |
| 271828 | .75 | 400 | 307 (.767) | 307 (.767) | 89 (.223) | .56 | 12.14 | 1.000 | 2.543 | .2591 | 307 |
| 271828 | .70 | 343 | 268 (.781) | 268 (.781) | 82 (.239) | 1.62 | 17.24 | 1.000 | 3.735 | .3064 | 268 |
| 271828 | .65 | 298 | 264 (.886) | 264 (.886) | 70 (.235) | .31 | 5.63 | 1.000 | 2.700 | .2083 | 264 |
| 271828 | .60 | 247 | 209 (.846) | 209 (.846) | 70 (.283) | 1.03 | 8.13 | 1.000 | 3.451 | .2527 | 209 |
| 161803 | .75 | 344 | 263 (.765) | 123 (.358) | 77 (.224) | 3.06 | 59.10 | .468 | 1.058 | .3416 | 123 |
| 161803 | .70 | 297 | 245 (.825) | 245 (.825) | 67 (.226) | 1.27 | 13.74 | 1.000 | 3.426 | .2646 | 245 |
| 161803 | .65 | 260 | 230 (.885) | 230 (.885) | 67 (.258) | .61 | 8.57 | 1.000 | 2.600 | .2451 | 230 |
| 161803 | .60 | 220 | 173 (.786) | 172 (.782) | 53 (.241) | 1.05 | 18.99 | .994 | 2.730 | .2759 | 172 |
| 57721 | .75 | 387 | 340 (.879) | 340 (.879) | 86 (.222) | .34 | 6.53 | 1.000 | 2.532 | .2323 | 340 |
| 57721 | .70 | 348 | 294 (.845) | 294 (.845) | 81 (.233) | 1.38 | 16.85 | 1.000 | 3.540 | .2760 | 294 |
| 57721 | .65 | 303 | 242 (.799) | 242 (.799) | 67 (.221) | 1.22 | 5.35 | 1.000 | 3.690 | .2174 | 242 |
| 57721 | .60 | 250 | 222 (.888) | 208 (.832) | 59 (.236) | .75 | 1.75 | .937 | 1.856 | .2158 | 208 |

Spatial coverage is reported as occupied 4×4 image bins / convex-hull image
area for first and second views:

| Seed | Ratio | First view | Second view |
| ---: | ---: | ---: | ---: |
| 314159 | .75 | 14 / .398 | 11 / .389 |
| 314159 | .70 | 14 / .394 | 11 / .386 |
| 314159 | .65 | 14 / .392 | 11 / .384 |
| 314159 | .60 | 14 / .389 | 11 / .381 |
| 271828 | .75 | 14 / .417 | 12 / .408 |
| 271828 | .70 | 14 / .402 | 12 / .394 |
| 271828 | .65 | 14 / .413 | 12 / .404 |
| 271828 | .60 | 13 / .387 | 11 / .376 |
| 161803 | .75 | 10 / .212 | 10 / .219 |
| 161803 | .70 | 13 / .398 | 12 / .392 |
| 161803 | .65 | 15 / .391 | 12 / .385 |
| 161803 | .60 | 14 / .357 | 12 / .353 |
| 57721 | .75 | 15 / .420 | 12 / .413 |
| 57721 | .70 | 15 / .416 | 12 / .411 |
| 57721 | .65 | 13 / .371 | 12 / .371 |
| 57721 | .60 | 15 / .415 | 12 / .409 |

The false 161803/.75 estimate has 59.10° translation-direction error despite
123 recovered pose inliers from 263 essential inliers,
1.058° median parallax, 0.3416-pixel median reprojection, and 123 triangulated
points. Its essential inlier ratio and homography ratio look plausible, so those
metrics alone did not expose the failure. OpenCV `recoverPose` decomposes the
essential matrix and applies a cheirality check; independently evaluating its
four pose candidates found positive-depth support counts of 0, 0, 214, and 49.
The selected candidate had the wrong translation direction (59.10°), while the
other candidate with nonzero support had only 49 points. A diagnostic
nearest-rendered-landmark association also found about 20.3% of the selected
123 correspondences nearest to different synthetic landmarks. This supports
ambiguous/incorrect feature matches and weak geometric support; it does not
prove that repeated texture alone is the cause.

A separate upper-left-quadrant-only repro used 113 tentative matches and
produced 91 pose/triangulated inliers, 1.0 positive-depth support, 6.9° median
parallax, 0.237-pixel reprojection error, but only 0.096/0.089 image-hull
coverage and 4/6 occupied bins. It passed the previous count, ratio,
triangulation, parallax, reprojection, and homography checks, then failed the
new spatial concentration gate. Existing four-seed cases have hull coverage
at least .353 and 11 or more bins per view. The two existing noisy/baseline
fixtures had .407/.400 and .387/.373 hull coverage and remained accepted.

The acceptance path now exposes raw essential-inlier count, recoverPose
support, bounded positive-depth support, and per-view inlier bins/hull coverage
in reconstruction quality. It rejects when fewer than 60% of essential inliers
survive bounded positive-depth triangulation, or when either view has fewer
than six occupied 4×4 bins or less than 25% convex-hull image coverage. These
are conservative safeguards based on the observed 16-case matrix and
concentrated-region regression, not a proof of globally correct geometry.
Existing inlier, parallax, reprojection, and homography thresholds are
unchanged. Ratio .70 through .60 happened to avoid the 59° failure in this
matrix, but ratio .70 still had 13.74° error and ratio .60 had 18.99°; changing
the feature ratio is not a robust substitute for geometric validation.

The earlier Phase 3.4 “positive-depth ratio 1.000 in every seed” described
synthetic ground-truth point visibility, not reconstructed positive-depth
support, and its seed 161803 error summary is superseded by this controlled
experiment. Remaining limitation: these support and coverage gates reduce
known false acceptance but cannot guarantee pose accuracy for arbitrary
correspondence sets or scenes. No dependencies or external datasets were
added.

## 2026-12-03 - Phase 3.3 first two-view SFM implementation

| Check | Command | Result |
| --- | --- | --- |
| Optional SfM dependencies | `poetry lock && poetry install --extras "media sfm"` | NumPy 2.2.6 and OpenCV headless 4.12.0.88 installed; `opencv-python` absent. |
| SFM dependency/import validation | `poetry check --lock`; package/version and normal-import checks | Passed. Normal application startup did not load NumPy or `cv2`. |
| Focused SFM suite | `poetry -C /workspaces/saru run pytest -q /workspaces/saru/tests/test_sfm.py` | Passed: **6 passed**. |
| SFM/reconstruction/API/contracts | `poetry -C /workspaces/saru run pytest -q /workspaces/saru/tests/test_sfm.py /workspaces/saru/tests/test_reconstruction.py /workspaces/saru/tests/test_api.py /workspaces/saru/tests/test_contracts.py` | Passed: **36 passed**. |

A 640x480 synthetic benchmark on the observed 2-vCPU Xeon Platinum 8370C host
measured 0.089936 seconds for detection/matching, 1,200 features per view,
338 retained mutual matches, and 82,448 KiB peak RSS for that stage. Full pose,
triangulation, and end-to-end wall time require repeated benchmark automation
before release claims.

The acceptance test renders two seeded 640x480 Pillow PNG views, detects ORB
features, performs mutual ratio matching and RANSAC essential-matrix estimation,
recovers unit-relative camera geometry, triangulates positive-depth points, and
checks inlier, parallax, and reprojection quality. Synthetic success currently
creates JSON/PLY artifacts and unknown-relative-scale reconstruction metadata.

## 2026-12-03 - Phase 3.0 strategy refresh

No code or dependency changes were made. The reconstruction strategy now
identifies the exact reader, decoder, contract, algorithm, persistence, API,
and frontend boundaries for the first implementation. It recommends CPU-only
calibrated two-view ORB/SfM, defers COLMAP and learned approaches, and requires
separate approval for NumPy/OpenCV and external datasets. No dataset, model,
package, binary, commit, or drone connection was added.

## 2026-12-03 - Phase 3.2 assessment and Phase 3.1 audit

| Check | Command | Result |
| --- | --- | --- |
| Phase 3.1 reconstruction/API/contracts | `poetry run pytest -q tests/test_reconstruction.py tests/test_api.py tests/test_contracts.py` | Passed: **30 passed** in 0.94s. |
| Full Python suite | `poetry run pytest -q` | Passed: **126 passed** in 2.64s. |
| Whitespace validation | `git diff --check` | Passed. |

The audit added a source-integrity/decode-failure precedence rule: corrupt or
missing payloads classify as `failed`; missing or unsupported calibration is
`not_available` or `insufficient_data` as appropriate. Existing v3 persistence,
NOT_IMPLEMENTED behavior, and strict contracts remained intact.

Hardware observed: Ubuntu-family Linux 6.8 Azure VM, Intel Xeon Platinum 8370C,
2 logical CPUs, 7.8 GiB RAM, no exposed compute GPU, Python 3.12.3 under Poetry,
and Pillow 13.0.0 installed. NumPy, OpenCV, SciPy, Torch, and Three.js are not
installed. CUDA and ROCm were not assumed or claimed.

The browser suite uses the real API, generates local valid/invalid/corrupt
packages, and cleans up its temporary database, payloads, and results.

## 2026-12-07 - Phase 3.8B benchmark registry and experiment planning

Schema v4-to-v5 migration is verified with a temporary SQLite database holding
legacy reconstruction/evaluation rows and indexes. Schema versions 1 through 4
upgrade to 5; definition payloads and plan payloads are canonicalized and
digest-checked on retrieval. Synthetic planning fixtures cover exact dataset
revisions, adapter versions/capabilities, metric requirements, acceptance rules,
provenance, warning/error/not-supported plans, and the no-execution boundary.
No runtime dependencies were added.

| Check | Result |
|---|---|
| Focused benchmark, registry, planning, evaluation, reconstruction, catalog, and core-contract tests | Passed: **150 passed**. |
| Full Python suite | Passed: **264 passed**, 1 upstream deprecation warning. |
| Poetry lock | Passed: **All set!** |
| Python compilation | Passed. |
| NumPy/cv2/PyTorch import guards | Passed. |
| `git diff --check` | Passed. |

## 2026-12-06 - Phase 3.8A benchmark architecture and contracts

Added frozen, version-pinned benchmark definitions; explicit dataset/model
variants; experiment overrides and provenance; trial/run references; result
coverage and metric observations; and pairwise metric comparability checks.
Benchmark execution, persistence, and aggregation remain deferred. No runtime
dependencies were added.

| Check | Result |
|---|---|
| Focused benchmark, evaluation, reconstruction, and core-contract tests | Passed: **95 passed**. |
| Full Python suite | Passed: **230 passed**, 1 upstream deprecation warning. |
| Poetry lock | Passed: **All set!** |
| Python compilation | Passed. |
| NumPy/cv2/PyTorch import guards | Passed. |
| `git diff --check` | Passed. |

## 2026-12-06 - Phase 3.7D-H persistence and RPE hardening

Actual temporary SQLite databases verify schema versions 1, 2, 3, and 4; legacy
reconstruction JSON remains unchanged; repeated initialization remains idempotent;
and unsupported future schemas are rejected. Synthetic RPE tests verify prediction
order, reversed ground-truth storage, missing intermediate frames, irregular IDs,
duplicates, and translation/rotation direction.

| Check | Result |
|---|---|
| Full Python suite | Passed: **191 passed**. |
| Poetry lock | Passed: **All set!** |
| Python compilation | Passed. |
| NumPy/cv2/PyTorch import guards | Passed. |
| `git diff --check` | Passed. |

## 2026-12-06 - Phase 3.7D evaluation orchestration and persistence

| Check | Result |
|---|---|
| Focused evaluation orchestration/persistence/geometry tests | Run in the full suite. |
| RPE missing-gap and irregular-ID regression coverage | Added synthetic coverage. |
| Schema migration from v3 to v4 | Added deterministic state-store coverage. |
| Terminal evaluation immutability | Duplicate evaluation ID insertion rejected. |
| Full Python suite | Passed: **182 passed**. |
| Poetry lock | Passed: **All set!** |
| Python compilation | Passed. |
| Evaluation/persistence optional-dependency import guard | NumPy, cv2, and PyTorch remained unloaded. |
| `git diff --check` | Passed. |

## 2026-12-06 - Phase 3.7C metric engine

| Check | Result |
|---|---|
| Metric engine, ATE/RPE, correspondence, and legacy geometry tests | Passed: **28 passed**. |
| Full Python suite | Passed: **178 passed**. |
| Poetry lock | Passed: **All set!** |
| Python compilation | Passed. |
| `git diff --check` | Passed. |

Phase 3.7C implements ATE wrapping and RPE with explicit direct SE(3) relative
transform conventions. Existing ATE/depth calculations were not modified.
Benchmark execution, evaluation persistence/API, and timestamp-based RPE remain
deferred.

## 2026-12-06 - Phase 3.7B evaluation core contracts

| Check | Result |
|---|---|
| Evaluation core and legacy geometry tests | Passed: **21 passed**. |
| Full Python suite | Passed: **172 passed**. |
| Poetry lock | Passed: **All set!** |
| Python compilation | Passed. |
| `git diff --check` | Passed. |

Phase 3.7B implements dependency-free core contracts and frame-ID correspondence
only. Existing ATE/depth metric calculations are unchanged. Evaluation storage,
API routes, timestamp matching, RPE, and benchmark execution remain deferred.

## 2026-12-06 - Phase 3.7A evaluation architecture audit

Documentation-only verification: no runtime source or test files were changed;
`git diff --check` passed; no dependencies, datasets, model weights, or commits
were introduced. The new architecture document inventories implemented ATE and
depth evaluators, missing RPE and benchmark persistence, and a separate Saru
compatibility boundary. The separate Saru workspace was not available for
repository-specific interface inspection.

## 2026-12-06 - Phase 3.6D execution lifecycle

| Check | Result |
|---|---|
| Full Python suite | Passed: **161 passed**. |
| Lifecycle transitions and stale RUNNING recovery | Added and passed. |
| Terminal-persistence compensation | Added and passed. |
| Sfm/API/adapter compatibility | Existing focused suites preserved. |
| C++ configure/build/CTest | Passed: **1/1** smoke test. |
| Frontend production build | Passed. |
| npm audit | Passed: **0 vulnerabilities**. |
| Playwright real-backend suite | Passed: **8/8** Chromium tests. |
| Poetry lock, compilation, and `git diff --check` | Passed. |

The implementation provides deterministic local recovery for stale PENDING or
RUNNING rows after 15 minutes. It does not provide exactly-once execution,
process-crash atomicity, or cancellation. Terminal rows are not overwritten.

## 2026-12-06 - Phase 3.6C artifact storage

| Check | Result |
|---|---|
| Full Python suite | Passed: **158 passed**. |
| Generic kinds, shared payload digests, cleanup, and legacy metadata | Added focused temporary-store coverage. |
| Sfm PLY/manifest/download compatibility | Existing API and SfM regressions preserved. |
| Shared storage optional dependency import | NumPy and cv2 remain unloaded. |
| `git diff --check` | Passed. |

Phase 3.6C separates serialization from shared payload persistence and adds
run/dataset/source/frame/scale provenance to artifact metadata. Existing PLY,
manifest, download, and content-addressed behavior remain compatible.

## 2026-12-06 - Phase 3.6B adapter interface

| Check | Result |
|---|---|
| Adapter, Sfm, API, reconstruction, and contract suite | Passed: **57 passed**. |
| Unknown adapter API behavior | Passed: explicit `not_available` / `algorithm_not_available`. |
| Existing Sfm success and rejection behavior | Preserved through focused API/SfM tests. |
| Shared reconstruction import boundary | NumPy and cv2 remain unloaded by normal application imports. |
| `git diff --check` | Passed. |

Phase 3.6B adds adapter selection and capability declarations while retaining
existing PLY/manifest, SQLite, API, and two-view Sfm behavior. No additional
reconstruction algorithm or plugin framework was added.

## 2026-12-06 - Phase 3.6A canonical metadata contracts

| Check | Result |
|---|---|
| Metadata contract and SQLite/API compatibility tests | Passed: **18 focused tests**. |
| Full Python suite | Passed: **151 passed**. |
| Normal import optional dependency check | NumPy and cv2 remain unloaded. |
| `git diff --check` | Passed. |

Phase 3.6A added only additive reconstruction metadata. It did not change the
existing two-view success shape, pose semantics, PLY format, or algorithm logic.
Legacy persisted runs deserialize with no fabricated metadata.

## 2026-12-06 - Phase 3.6 architecture audit

No application code or contracts changed. Documentation validation included
`git diff --check` and section-presence verification for
[RECONSTRUCTION_ARCHITECTURE.md](RECONSTRUCTION_ARCHITECTURE.md).
Existing Phase 3.5 runtime behavior remains unchanged. Re-run the existing
relevant tests only if implementation work is added in a later phase.

## 2026-12-06 - Phase 3.5 integration verification

| Check | Command | Result |
|---|---|---|
| Full Python suite | `poetry run pytest -q` | Passed: **145 passed**. |
| Focused reconstruction/API suite | `poetry run pytest -q tests/test_sfm.py tests/test_reconstruction.py tests/test_api.py` | Passed: **41 passed** before the final artifact-lifecycle regression; the full suite rerun included the new test. |
| Lock and project validation | `poetry check --lock` | Passed: **All set!** |
| Python compilation | `poetry run python -m compileall -q src tests` | Passed. |
| Normal application import | `poetry run python` importing `drone3d.api.application` | Passed: NumPy and cv2 remained unloaded. |
| C++ configure/build/CTest | CMake release build plus CTest | Passed: **1/1** smoke test. |
| Frontend production build | `npm --prefix frontend run build` | Passed. |
| Frontend audit | `npm --prefix frontend audit` | Passed: **0 vulnerabilities**. |
| Playwright real-backend suite | `npm --prefix frontend run test:e2e` | Passed: **8/8** Chromium tests against Uvicorn. |
| Diff formatting | `git diff --check` | Passed. |

Phase 3.5 verified synthetic success/rejection diagnostics, SQLite restart
persistence, manifest/PLY downloads, frontend history/reload behavior, and
explicit artifact-creation failure classification. It also fixed the browser
spec and lifecycle reporting defects found during verification. These results
are synthetic and browser/API evidence only; they are not real-world reconstruction
validation or crash-recovery guarantees. Existing PENDING recovery remains a
15-minute, age-based incomplete-run recovery mechanism.

The clean Python install and full test suite emitted one non-failing
`StarletteDeprecationWarning`: `starlette.testclient` currently supports the
installed `httpx` path but recommends migrating to `httpx2`. Tests pass with
the existing locked `httpx` dependency; no dependency change was made during
this release-readiness review. No independent Python advisory scan was run.
The C++ layer currently contains only the native version executable and its
smoke test; no reconstruction functionality is claimed. Browser coverage is
Chromium-only and does not include screen-reader certification.
