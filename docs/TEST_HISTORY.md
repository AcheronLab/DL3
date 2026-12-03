# Test and Verification History

Only commands actually run in this workspace are recorded here. This log
describes local verification, not CI or deployment results.
Entries are chronological snapshots; later entries supersede earlier status
and dependency notes where the project changed.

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

The clean Python install and full test suite emitted one non-failing
`StarletteDeprecationWarning`: `starlette.testclient` currently supports the
installed `httpx` path but recommends migrating to `httpx2`. Tests pass with
the existing locked `httpx` dependency; no dependency change was made during
this release-readiness review. No independent Python advisory scan was run.
The C++ layer currently contains only the native version executable and its
smoke test; no reconstruction functionality is claimed. Browser coverage is
Chromium-only and does not include screen-reader certification.
