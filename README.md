# DRONE LAB 3.0

DRONE LAB 3.0 is a modular Linux-based AI drone research workstation for drone telemetry, video recording, visual perception, scientific 3D reconstruction, spatial mapping, and interactive visualization.

## Architecture principles

- CPU correctness is the guaranteed baseline.
- GPU acceleration is optional and must never be assumed.
- The AMD Radeon RX 5700 XT / gfx1010 is not declared an officially supported PyTorch/ROCm GPU.
- Python provides research orchestration and AI integration; C++20 provides profile-identified native performance paths; TypeScript provides the frontend.
- Shared, versioned contracts separate drone, geometry, reconstruction, mapping, evaluation, and application components.
- Recording remains independent from reconstruction and inference.
- Phase 1 is limited to repository and software-foundation planning. It does not create reconstruction, drone, model, or frontend implementations.

## Repository status

Phase 1 creates only the root project documentation and Git foundation. Scientific dependencies, GPU stacks, model checkpoints, dataset downloads, Tello communication, and video reconstruction are not part of this phase.

## Phase 0 documentation

See `docs/DRONE_LAB_3_0_PHASE0_DECISION.md` for the approved architecture and hardware assessment.

See `docs/PHASE1_PROGRESS.md` for the Phase 1 scope and work-package status.

## Development workflow

All development checks use the repository root. The provided script detects missing tools and does not install dependencies.

### Python

Install the approved runtime and test dependencies later when `uv` is available. Run these commands from the repository root so they create and populate the project environment at `.venv`:

```bash
uv venv
uv pip install --python .venv/bin/python "fastapi>=0.115,<1" "pydantic>=2,<3" "uvicorn>=0.30,<1" pytest
```

Run syntax and tests from the repository root:

```bash
scripts/dev.sh python
.venv/bin/python -c 'import ast, pathlib; [ast.parse(p.read_text(), filename=str(p)) for d in (pathlib.Path("src"), pathlib.Path("tests")) for p in d.rglob("*.py")]'
.venv/bin/python -m pytest -p no:cacheprovider -q
```

Both the script and the manual test command use `.venv/bin/python`. If `.venv/bin/python` is missing, recreate `.venv` and install the dependencies before running tests.

### C++20

With CMake and a C++ compiler available:

```bash
cmake -S cpp -B build -G Ninja  # omit -G Ninja when Ninja is unavailable
cmake --build build
ctest --test-dir build --output-on-failure
scripts/dev.sh cpp
```

CMake build files remain under `build/`, outside the source directories.

### Frontend

Run these commands from the repository root; `--prefix frontend` selects the package directory:

```bash
npm --prefix frontend install
npm --prefix frontend run dev
npm --prefix frontend run build
scripts/dev.sh frontend
```

`npm --prefix frontend install` is intentionally not executed by repository scripts. Static frontend validation is available without dependencies.

### Unified entry point

```bash
scripts/dev.sh python
scripts/dev.sh cpp
scripts/dev.sh frontend
scripts/dev.sh all
scripts/dev.sh help
```

Missing tools return a clear error and a non-zero exit status. The script never installs dependencies, silently skips failed tests, or modifies source files.
