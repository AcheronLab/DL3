import { rmSync } from 'node:fs'
import { resolve } from 'node:path'

export default function globalTeardown() {
  const temporaryRoot = process.env.DRONE3D_E2E_ROOT
  if (temporaryRoot) {
    rmSync(temporaryRoot, { recursive: true, force: true })
  }
}
