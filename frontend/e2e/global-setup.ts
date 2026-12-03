import { execFileSync } from 'node:child_process'
import { mkdirSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

export default function globalSetup() {
  const frontendRoot = dirname(dirname(fileURLToPath(import.meta.url)))
  const repositoryRoot = resolve(frontendRoot, '..')
  const fixtureDirectory = process.env.DRONE3D_E2E_FIXTURES
  if (!fixtureDirectory) {
    throw new Error('DRONE3D_E2E_FIXTURES is not configured')
  }
  mkdirSync(fixtureDirectory, { recursive: true })
  execFileSync(
    'poetry',
    [
      'run',
      'python',
      resolve(frontendRoot, 'e2e', 'generate_packages.py'),
      fixtureDirectory,
    ],
    { cwd: repositoryRoot, stdio: 'inherit' },
  )
}
