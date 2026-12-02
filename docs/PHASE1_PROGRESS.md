# DRONE LAB 3.0 — Phase 1 Progress

## Approved scope

Phase 1 is limited to repository, Python workspace, C++ build, shared contract, FastAPI, frontend, logging, testing and configuration foundations. It must remain independent of GPU, reconstruction and drone-hardware functionality.

No dependencies are to be installed in this phase-initiation step. No learned model, dataset, checkpoint or Tello implementation is approved by Phase 1.

## Phase 1 dependency whitelist

Permitted foundation tools and packages are limited to:

- Git
- GCC/G++
- CMake
- Ninja
- uv
- pytest
- FastAPI
- Pydantic
- the required ASGI server
- Node.js/npm
- the minimal React, TypeScript and Vite toolchain

PyTorch, NumPy, SciPy, OpenCV, Open3D, COLMAP, FFmpeg/PyAV, ROCm/HIP, CUDA/TensorRT, ONNX Runtime GPU backends, model checkpoints and Tello or video implementation remain outside Phase 1 and require separate approval.

## Seven implementation work packages

1. **Repository and root metadata** — initialize Git, establish root documentation and ignore rules.
2. **Python workspace foundation** — add workspace metadata and the independently importable `drone3d` package foundation after implementation approval; no scientific package implementation in Task 1.
3. **Shared contract foundation** — add Pydantic contract and schema infrastructure without reconstruction implementations.
4. **C++ build foundation** — add the minimal CMake/Ninja build infrastructure and a future smoke target; no C++ sources in Task 1.
5. **FastAPI foundation** — add a later application shell, health route and hardware capability reporting.
6. **Frontend foundation** — add a minimal React/TypeScript/Vite shell only after implementation begins; no reconstruction UI in Task 1.
7. **Testing and development foundation** — add logging, pytest, development scripts and CPU-only configuration infrastructure.

## Task 1 status

- Repository initialized.
- Root `README.md` added.
- Root `.gitignore` added.
- Existing Phase 0 decision document preserved.
- No Python packages, C++ sources, frontend sources, dependencies or commits created.

## Task 7 — Development and Test Integration

A unified developer entry point is available at `scripts/dev.sh` with `python`, `cpp`, `frontend`, `all`, and `help` commands. It detects missing tools and never installs dependencies or modifies source files.

### Verification status

- **Structurally completed:** Phase 1 repository, Python workspace, Pydantic contract package, C++ CMake foundation, FastAPI foundation, frontend shell, and developer workflow.
- **Static checks passed:** Python metadata and source syntax checks performed by available standard-library tools; CMake and C++ source files inspected statically; frontend package metadata and required files validated statically.
- **Runtime tests passed:** No runtime tests are claimed as passed in this environment.
- **Runtime tests pending:** Pydantic, pytest, FastAPI and HTTP test execution remain pending because uv, Pydantic, pytest, FastAPI, uvicorn and httpx are unavailable.
- **C++ runtime pending:** CMake, GCC/G++, CTest and Ninja are unavailable, so configuration, compilation and CTest remain pending.
- **Frontend runtime pending:** Node.js and npm are unavailable, so dependency installation, Vite development server startup and production build remain pending.

No dependency was installed, no build artifact or cache was intentionally created, and no Git commit was created while adding the development workflow.
