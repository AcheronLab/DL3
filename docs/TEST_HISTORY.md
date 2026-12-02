# Test and Verification History

Only commands actually run in this workspace are recorded here. This log
describes local verification, not CI or deployment results.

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

## Known frontend package audit findings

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

### Browser-level test status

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
