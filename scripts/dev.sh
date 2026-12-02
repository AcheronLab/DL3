#!/usr/bin/env bash

set -u

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

usage() {
    cat <<'EOF'
Usage: scripts/dev.sh <command>

Commands:
  python    Check Python syntax and run pytest when pytest is available
  cpp       Configure, build, and run CTest when CMake/C++ tools are available
  frontend  Validate the frontend package metadata when Node/npm are available
  all       Run all available checks and return failure for any unavailable check
EOF
}

python_check() {
    if ! command -v python3 >/dev/null 2>&1; then
        echo "ERROR: python3 is unavailable. Install Python 3.12 separately before running Python checks." >&2
        return 127
    fi

    cd "$ROOT_DIR" || return 1

    PYTHONDONTWRITEBYTECODE=1 python3 - <<'PY'
import ast
from pathlib import Path

root = Path.cwd()
failed = False
for directory in (root / "src", root / "tests"):
    if not directory.exists():
        continue
    for path in sorted(directory.rglob("*.py")):
        try:
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except (SyntaxError, UnicodeDecodeError) as error:
            print(f"SYNTAX_ERROR: {path}: {error}")
            failed = True

raise SystemExit(1 if failed else 0)
PY
    syntax_status=$?
    if [[ $syntax_status -ne 0 ]]; then
        return "$syntax_status"
    fi

    local python_bin="$ROOT_DIR/.venv/bin/python"
    if [[ ! -x "$python_bin" ]]; then
        echo "ERROR: $python_bin is missing. Create the project environment with 'uv venv' and install dependencies before running pytest." >&2
        return 127
    fi

    if ! "$python_bin" -c 'import pytest' >/dev/null 2>&1; then
        echo "PENDING: pytest is unavailable in $python_bin. Python syntax passed; pytest tests were not executed." >&2
        return 2
    fi

    PYTHONDONTWRITEBYTECODE=1 "$python_bin" -m pytest -p no:cacheprovider -q
}

cpp_check() {
    if ! command -v cmake >/dev/null 2>&1; then
        echo "ERROR: cmake is unavailable. Install CMake separately before running C++ checks." >&2
        return 127
    fi
    if ! command -v ctest >/dev/null 2>&1; then
        echo "ERROR: ctest is unavailable. Install CMake/CTest separately before running C++ checks." >&2
        return 127
    fi
    if ! command -v g++ >/dev/null 2>&1 && ! command -v c++ >/dev/null 2>&1; then
        echo "ERROR: a C++ compiler (g++ or c++) is unavailable. Install GCC/G++ separately before running C++ checks." >&2
        return 127
    fi

    cd "$ROOT_DIR" || return 1

    if command -v ninja >/dev/null 2>&1; then
        cmake -S cpp -B build -G Ninja || return 1
    else
        echo "NOTE: Ninja is unavailable; using CMake's default generator." >&2
        cmake -S cpp -B build || return 1
    fi

    cmake --build build || return 1
    ctest --test-dir build --output-on-failure
}

frontend_check() {
    if ! command -v node >/dev/null 2>&1; then
        echo "ERROR: Node.js is unavailable. Install Node.js separately before frontend checks." >&2
        return 127
    fi
    if ! command -v npm >/dev/null 2>&1; then
        echo "ERROR: npm is unavailable. Install npm separately before frontend checks." >&2
        return 127
    fi

    cd "$ROOT_DIR" || return 1

    node <<'JS'
const fs = require('fs')
const path = require('path')

const root = path.resolve('frontend')
const packagePath = path.join(root, 'package.json')
const packageJson = JSON.parse(fs.readFileSync(packagePath, 'utf8'))

const runtime = new Set(Object.keys(packageJson.dependencies || {}))
const development = new Set(Object.keys(packageJson.devDependencies || {}))
const allowedRuntime = new Set(['react', 'react-dom'])
const allowedDevelopment = new Set([
  '@types/react',
  '@types/react-dom',
  '@vitejs/plugin-react',
  'typescript',
  'vite',
])

const unexpected = [
  ...[...runtime].filter((name) => !allowedRuntime.has(name)),
  ...[...development].filter((name) => !allowedDevelopment.has(name)),
]

if (unexpected.length > 0) {
  console.error(`ERROR: unexpected frontend dependencies: ${unexpected.join(', ')}`)
  process.exit(1)
}

const requiredFiles = [
  'index.html',
  'tsconfig.json',
  'vite.config.ts',
  'src/main.tsx',
  'src/App.tsx',
  'src/styles.css',
]

for (const relativePath of requiredFiles) {
  if (!fs.existsSync(path.join(root, relativePath))) {
    console.error(`ERROR: missing frontend file: frontend/${relativePath}`)
    process.exit(1)
  }
}

console.log('Frontend metadata and required files passed static validation.')
console.log('Dependencies are not installed and no build was executed.')
JS
}

if [[ $# -ne 1 ]]; then
    usage >&2
    exit 64
fi

case "$1" in
    python)
        python_check
        ;;
    cpp)
        cpp_check
        ;;
    frontend)
        frontend_check
        ;;
    all)
        status=0

        python_check
        python_status=$?
        if [[ $python_status -eq 0 ]]; then
            echo "SUMMARY: python check PASSED"
        else
            echo "SUMMARY: python check FAILED (exit $python_status)"
            if [[ $status -eq 0 ]]; then
                status=$python_status
            fi
        fi

        cpp_check
        cpp_status=$?
        if [[ $cpp_status -eq 0 ]]; then
            echo "SUMMARY: cpp check PASSED"
        else
            echo "SUMMARY: cpp check FAILED (exit $cpp_status)"
            if [[ $status -eq 0 ]]; then
                status=$cpp_status
            fi
        fi

        frontend_check
        frontend_status=$?
        if [[ $frontend_status -eq 0 ]]; then
            echo "SUMMARY: frontend check PASSED"
        else
            echo "SUMMARY: frontend check FAILED (exit $frontend_status)"
            if [[ $status -eq 0 ]]; then
                status=$frontend_status
            fi
        fi

        exit "$status"
        ;;
    help|-h|--help)
        usage
        ;;
    *)
        echo "ERROR: unknown command '$1'." >&2
        usage >&2
        exit 64
        ;;
esac
