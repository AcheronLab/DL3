import { defineConfig } from '@playwright/test'
import { mkdtempSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const frontendRoot = dirname(fileURLToPath(import.meta.url))
const repositoryRoot = resolve(frontendRoot, '..')
const temporaryRoot =
  process.env.DRONE3D_E2E_ROOT ??
  mkdtempSync(resolve(tmpdir(), 'drone3d-playwright-'))
const dataDirectory = resolve(temporaryRoot, 'data')
const fixtureDirectory = resolve(temporaryRoot, 'fixtures')

process.env.DRONE3D_E2E_ROOT = temporaryRoot
process.env.DRONE3D_E2E_FIXTURES = fixtureDirectory

export default defineConfig({
  testDir: './e2e',
  outputDir: resolve(temporaryRoot, 'results'),
  fullyParallel: false,
  workers: 1,
  retries: 0,
  reporter: 'list',
  use: {
    baseURL: 'http://127.0.0.1:8765',
    browserName: 'chromium',
    trace: 'retain-on-failure',
    screenshot: 'only-on-failure',
  },
  globalSetup: './e2e/global-setup.ts',
  globalTeardown: './e2e/global-teardown.ts',
  webServer: {
    command:
      'poetry run uvicorn drone3d.api.application:app --host 127.0.0.1 --port 8765 --log-level warning',
    cwd: repositoryRoot,
    url: 'http://127.0.0.1:8765/health',
    reuseExistingServer: false,
    timeout: 120_000,
    env: {
      ...process.env,
      DRONE3D_DATA_DIR: dataDirectory,
    },
  },
})
