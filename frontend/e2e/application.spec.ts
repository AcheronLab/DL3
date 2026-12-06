import { expect, test } from '@playwright/test'
import { createHash } from 'node:crypto'
import { readFileSync, unlinkSync, writeFileSync } from 'node:fs'
import { join, resolve } from 'node:path'

function packagePath(name: string): string {
  const directory = process.env.DRONE3D_E2E_FIXTURES
  if (!directory) throw new Error('DRONE3D_E2E_FIXTURES is not configured')
  return join(directory, name)
}

async function createDataset(page: import('@playwright/test').Page, name: string) {
  await page.getByLabel('Dataset name').fill(name)
  await page.getByRole('button', { name: 'Create dataset' }).click()
  await expect(page.getByRole('heading', { name })).toBeVisible()
}

test.describe.configure({ mode: 'serial' })

test('real dataset, image, quality, processing, and persistence workflow', async ({
  page,
}) => {
  const consoleErrors: string[] = []
  const pageErrors: string[] = []
  const failedApiResponses: string[] = []
  page.on('console', (message) => {
    if (message.type() === 'error') consoleErrors.push(message.text())
  })
  page.on('pageerror', (error) => pageErrors.push(error.message))
  page.on('response', (response) => {
    if (response.url().includes('/api/') && response.status() >= 400) {
      failedApiResponses.push(`${response.status()} ${response.url()}`)
    }
  })

  await page.goto('/')
  await expect(page.getByRole('heading', { name: 'Start with a dataset' })).toBeVisible()
  await expect(page.getByLabel('Active dataset')).toBeDisabled()

  const validName = `acceptance-valid-${Date.now()}`
  await page.route('**/api/datasets', async (route) => {
    if (route.request().method() === 'POST') await new Promise((resolve) => setTimeout(resolve, 400))
    await route.continue()
  })
  await page.getByLabel('Dataset name').fill(validName)
  const createButton = page.getByRole('button', { name: 'Create dataset' })
  await createButton.click()
  await expect(page.getByRole('button', { name: 'Creating…' })).toBeDisabled()
  await expect(page.getByRole('heading', { name: validName })).toBeVisible()
  await page.unroute('**/api/datasets')

  await page.getByLabel('Interchange ZIP package').setInputFiles(packagePath('valid-image.zip'))
  await page.getByRole('button', { name: 'Import into selected dataset' }).click()
  await expect(page.getByRole('status')).toContainText('Imported 1 observations and 1 payloads')

  await page.getByRole('button', { name: 'Observations', exact: true }).click()
  await expect(page.getByRole('button', { name: /frame-1/ })).toBeVisible()
  await page.getByRole('button', { name: /frame-1/ }).click()
  const preview = page.getByRole('img', { name: 'Image observation frame-1' })
  await expect(preview).toBeVisible()
  await expect(preview).toHaveJSProperty('naturalWidth', 2)
  await expect(preview).toHaveJSProperty('naturalHeight', 2)
  await expect(page.getByLabel('Dataset observations')).toBeVisible()

  await page.getByRole('button', { name: 'Quality & preflight', exact: true }).click()
  await page.route(/\/quality\?/, async (route) => {
    await new Promise((resolve) => setTimeout(resolve, 300))
    await route.continue()
  })
  await page.getByRole('button', { name: 'Run quality assessment' }).click()
  await expect(page.getByRole('button', { name: 'Assessing…' })).toBeDisabled()
  await expect(page.getByText('Assessment checks')).toBeVisible()
  await expect(page.getByText('PROFILE READINESS')).toBeVisible()
  await expect(page.locator('.quality-panel .panel-heading .status')).toHaveText(/warning|pass|fail/i)
  await page.unroute(/\/quality\?/)
  expect(failedApiResponses).toEqual([])

  await page.getByRole('button', { name: 'Observations', exact: true }).click()
  const processButton = page.getByRole('button', { name: 'Decode image and save result' })
  await page.route(/\/process\?/, async (route) => {
    await new Promise((resolve) => setTimeout(resolve, 300))
    await route.continue()
  })
  await processButton.click()
  await expect(page.getByRole('button', { name: 'Verifying & decoding…' })).toBeDisabled()
  await expect(page.getByRole('heading', { name: 'Image processing runs' })).toBeVisible()
  await expect(page.locator('.run-card .status-succeeded')).toHaveText('succeeded')
  await expect(page.getByText('2 × 2 RGB8')).toBeVisible()
  await page.unroute(/\/process\?/)

  await page.reload()
  await page.getByRole('button', { name: 'Processing results', exact: true }).click()
  await expect(page.locator('.run-card .status-succeeded')).toHaveCount(1)
  await page.getByRole('button', { name: 'Quality & preflight', exact: true }).click()
  await expect(page.getByText('Assessment checks')).toBeVisible()
  expect(consoleErrors).toEqual([])

  await page.getByRole('button', { name: 'Overview' }).click()
  const corruptName = `acceptance-corrupt-${Date.now()}`
  await createDataset(page, corruptName)
  await page.getByLabel('Interchange ZIP package').setInputFiles(packagePath('corrupt-image.zip'))
  await page.getByRole('button', { name: 'Import into selected dataset' }).click()
  await expect(page.getByRole('status')).toContainText('Imported 1 observations and 1 payloads')
  await page.getByRole('button', { name: 'Observations', exact: true }).click()
  await expect(page.locator('.image-preview [role="alert"]')).toContainText(/corrupt|decode/i)
  await page.getByRole('button', { name: 'Decode image and save result' }).click()
  await expect(page.locator('.alert-error')).toContainText(/corrupt|decode/i)
  await page.getByRole('button', { name: 'Processing results', exact: true }).click()
  await expect(page.locator('.run-card .status-failed')).toHaveText('failed')
  await expect(page.locator('.run-card .inline-error')).toBeVisible()

  await page.reload()
  await page.getByLabel('Active dataset').selectOption({ label: corruptName })
  await page.getByRole('button', { name: 'Processing results', exact: true }).click()
  await expect(page.locator('.run-card .status-failed')).toHaveCount(1)
  expect(consoleErrors).toHaveLength(2)
  expect(consoleErrors.every((message) => message.includes('415'))).toBe(true)
  expect(pageErrors).toEqual([])
  expect(failedApiResponses.filter((response) => !response.startsWith('415 '))).toEqual([])
})

test('invalid packages, empty datasets, missing observations, and API recovery are visible', async ({
  page,
}) => {
  await page.goto('/')
  const emptyName = `acceptance-empty-${Date.now()}`
  await createDataset(page, emptyName)
  await page.getByRole('button', { name: 'Observations', exact: true }).click()
  await expect(page.getByRole('heading', { name: 'No observations imported' })).toBeVisible()

  await page.getByRole('button', { name: 'Overview' }).click()
  await page.getByLabel('Interchange ZIP package').setInputFiles(packagePath('invalid-package.zip'))
  await page.getByRole('button', { name: 'Import into selected dataset' }).click()
  await expect(page.getByRole('alert')).toContainText(/valid supported ZIP/i)

  const datasetId = await page.getByLabel('Active dataset').inputValue()
  const missing = await page.request.get(
    `/api/datasets/${datasetId}/observations/not-present/media?kind=image_frame`,
  )
  expect(missing.status()).toBe(404)

  await page.route('**/quality/history', (route) => route.abort())
  await page.reload()
  await expect(page.getByRole('alert')).toContainText(/failed to fetch|network/i)
  await page.unroute('**/quality/history')
  await page.reload()
  await page.getByLabel('Active dataset').selectOption(datasetId)
  await page.getByRole('button', { name: 'Observations', exact: true }).click()
  await expect(page.getByRole('heading', { name: 'No observations imported' })).toBeVisible()
})

test('network interruption on startup gives feedback and recovers on reload', async ({
  page,
}) => {
  await page.route('**/api/datasets', (route) => route.abort())
  await page.goto('/')
  await expect(page.getByRole('alert')).toContainText(/failed to fetch|network/i)
  await page.unroute('**/api/datasets')
  await page.reload()
  await expect(page.getByLabel('Active dataset')).toBeEnabled()
})

test('observation pagination appends the remaining server page', async ({ page }) => {
  await page.goto('/')
  const datasetName = `acceptance-pagination-${Date.now()}`
  await createDataset(page, datasetName)
  await page.getByLabel('Interchange ZIP package').setInputFiles(packagePath('many-images.zip'))
  await page.getByRole('button', { name: 'Import into selected dataset' }).click()
  await expect(page.getByRole('status')).toContainText('Imported 502 observations')
  await page.getByRole('button', { name: 'Observations', exact: true }).click()
  await expect(page.getByText('500 loaded')).toBeVisible()
  const loadMore = page.getByRole('button', { name: 'Load more observations' })
  await loadMore.click()
  await expect(page.getByText('502 loaded')).toBeVisible()
  await expect(page.getByRole('button', { name: 'frame-502' })).toBeVisible()
})

test('switching datasets during a delayed response cannot show stale observations', async ({
  page,
}) => {
  await page.goto('/')
  const firstName = `acceptance-switch-first-${Date.now()}`
  await createDataset(page, firstName)
  await page.getByLabel('Interchange ZIP package').setInputFiles(packagePath('valid-image.zip'))
  await page.getByRole('button', { name: 'Import into selected dataset' }).click()
  await expect(page.getByRole('status')).toContainText('Imported 1 observations')
  const firstId = await page.getByLabel('Active dataset').inputValue()

  await page.getByRole('button', { name: 'Overview' }).click()
  const secondName = `acceptance-switch-second-${Date.now()}`
  await createDataset(page, secondName)
  await page.getByLabel('Interchange ZIP package').setInputFiles(packagePath('alternate-image.zip'))
  await page.getByRole('button', { name: 'Import into selected dataset' }).click()
  await expect(page.getByRole('status')).toContainText('Imported 1 observations')
  const secondId = await page.getByLabel('Active dataset').inputValue()

  await page.getByRole('button', { name: 'Overview' }).click()
  await page.getByRole('button', { name: 'Observations', exact: true }).click()
  const delayedResponse = page.waitForRequest(
    (request) =>
      request.url().includes(`/api/datasets/${firstId}`) &&
      request.method() === 'GET',
  )
  let releaseFirstResponse: (() => void) | undefined
  await page.route(`**/api/datasets/${firstId}`, async (route) => {
    await new Promise<void>((resolve) => {
      releaseFirstResponse = resolve
    })
    await route.continue()
  })
  await page.getByLabel('Active dataset').selectOption(firstId)
  await delayedResponse
  await expect.poll(() => Boolean(releaseFirstResponse)).toBe(true)
  await page.getByLabel('Active dataset').selectOption(secondId)
  await expect(page.getByRole('heading', { name: 'alternate-frame' })).toBeVisible()
  releaseFirstResponse?.()
  await expect(page.getByRole('heading', { name: 'alternate-frame' })).toBeVisible()
  await expect(page.getByRole('heading', { name: 'frame-1' })).toHaveCount(0)
  await page.unroute(`**/api/datasets/${firstId}`)
})

test('successful synthetic two-view reconstruction persists and exposes artifacts', async ({
  page,
}) => {
  await page.goto('/')
  const name = `acceptance-sfm-${Date.now()}`
  await createDataset(page, name)
  await page.getByLabel('Interchange ZIP package').setInputFiles(packagePath('synthetic-reconstruction.zip'))
  await page.getByRole('button', { name: 'Import into selected dataset' }).click()
  await expect(page.getByRole('status')).toContainText('Imported 3 observations and 2 payloads')

  await page.getByRole('button', { name: 'Processing results', exact: true }).click()
  await page.getByRole('button', { name: 'Run two-view reconstruction' }).click()

  await expect(page.getByText('succeeded', { exact: true })).toBeVisible()
  const datasetId = await page.getByLabel('Active dataset').inputValue()
  const history = await page.request.get(`/api/datasets/${datasetId}/reconstruction/runs`)
  const savedRuns = await history.json()
  const savedRun = savedRuns.at(-1)
  expect(savedRun.result.status).toBe('succeeded')
  const savedQuality = savedRun.result.quality
  const successfulRow = page.locator(
    '.reconstruction-history-row[data-reconstruction-status="succeeded"]',
  )
  await expect(successfulRow).toContainText(
    `${savedRun.result.points.length} accepted points · 2 saved artifacts`,
  )
  await expect(successfulRow).toContainText(
    `${savedQuality.geometric_inlier_count} geometric inliers`,
  )
  await expect(successfulRow).toContainText('unknown relative scale')
  await expect(page.getByRole('link', { name: 'Download manifest' })).toBeVisible()
  await expect(page.getByRole('link', { name: 'Download PLY' })).toBeVisible()
  const artifactUrl = (artifact: { sha256: string }) =>
    `/api/datasets/${datasetId}/reconstruction/runs/${savedRun.run_id}/artifacts/${artifact.sha256}`
  const root = resolve(process.env.DRONE3D_E2E_ROOT ?? '', 'data', 'reconstruction-artifacts', datasetId)
  for (const artifact of savedRun.result.artifacts as Array<{ kind: string; sha256: string; size_bytes: number }>) {
    const downloadPromise = page.waitForEvent('download')
    await page.getByRole('link', {
      name: artifact.kind === 'sparse_point_cloud' ? 'Download PLY' : 'Download manifest',
    }).click()
    const download = await downloadPromise
    const downloadedPath = await download.path()
    expect(createHash('sha256').update(readFileSync(downloadedPath!)).digest('hex')).toBe(artifact.sha256)
    const response = await page.request.get(artifactUrl(artifact))
    expect(response.status()).toBe(200)
    const payload = await response.body()
    expect(payload.length).toBe(artifact.size_bytes)
    expect(createHash('sha256').update(payload).digest('hex')).toBe(artifact.sha256)
    const storedPath = join(root, artifact.sha256.slice(0, 2), artifact.sha256)
    if (artifact.kind === 'sparse_point_cloud') {
      unlinkSync(storedPath)
      expect((await page.request.get(artifactUrl(artifact))).status()).toBe(404)
    } else {
      writeFileSync(storedPath, 'corrupt artifact payload')
      expect((await page.request.get(artifactUrl(artifact))).status()).toBe(409)
    }
  }
  await expect(page.locator('.geometry-diagnostics')).toContainText(
    `${(savedQuality.positive_depth_support_ratio * 100).toFixed(1)}%`,
  )
  await expect(page.locator('.geometry-diagnostics')).toContainText(
    `${savedQuality.first_inlier_spatial_bin_count}/16 bins`,
  )
  await expect(page.locator('.geometry-diagnostics')).toContainText(
    `${(savedQuality.first_inlier_hull_area_ratio * 100).toFixed(1)}% hull`,
  )
  await page.reload()
  await page.getByLabel('Active dataset').selectOption({ label: name })
  await page.getByRole('button', { name: 'Processing results', exact: true }).click()
  await expect(page.getByText(/Reconstruction history/)).toBeVisible()
  await expect(page.getByText(/accepted points · 2 saved artifacts/)).toBeVisible()
  await expect(page.getByText(/unknown relative scale/)).toBeVisible()
  await expect(page.locator('.geometry-diagnostics')).toContainText(
    `${(savedQuality.positive_depth_support_ratio * 100).toFixed(1)}%`,
  )
})

test('false synthetic pose is rejected with persisted diagnostics and no success artifacts', async ({
  page,
}) => {
  const consoleErrors: string[] = []
  const pageErrors: string[] = []
  const failedApiResponses: string[] = []
  page.on('console', (message) => {
    if (message.type() === 'error') consoleErrors.push(message.text())
  })
  page.on('pageerror', (error) => pageErrors.push(error.message))
  page.on('response', (response) => {
    if (response.url().includes('/api/') && response.status() >= 400) {
      failedApiResponses.push(`${response.status()} ${response.url()}`)
    }
  })

  await page.goto('/')
  const name = `acceptance-sfm-rejected-${Date.now()}`
  await createDataset(page, name)
  await page.getByLabel('Interchange ZIP package').setInputFiles(
    packagePath('synthetic-reconstruction-rejected.zip'),
  )
  await page.getByRole('button', { name: 'Import into selected dataset' }).click()
  await expect(page.getByRole('status')).toContainText('Imported 3 observations and 2 payloads')

  await page.getByRole('button', { name: 'Processing results', exact: true }).click()
  await page.getByRole('button', { name: 'Run two-view reconstruction' }).click()
  const rejectedRow = page.locator(
    '.reconstruction-history-row[data-reconstruction-status="quality_rejected"]',
  )
  await expect(rejectedRow).toBeVisible()
  await expect(rejectedRow.getByRole('status')).toHaveText('quality rejected')
  await expect(rejectedRow).toContainText('No accepted reconstruction or downloadable artifacts')
  await expect(rejectedRow.locator('a')).toHaveCount(0)
  await expect(rejectedRow.locator('.status-succeeded')).toHaveCount(0)
  await expect(rejectedRow).not.toContainText(/\d+ accepted points|\d+ triangulated points/)
  await expect(rejectedRow).toContainText('Positive-depth support')
  await expect(rejectedRow).toContainText('First image inlier coverage')
  await expect(rejectedRow).toContainText('Second image inlier coverage')
  await expect(rejectedRow).toContainText('insufficient cheirality')
  await expect(page.locator('.alert-error')).toContainText('Reconstruction quality rejected')

  const datasetId = await page.getByLabel('Active dataset').inputValue()
  const history = await page.request.get(`/api/datasets/${datasetId}/reconstruction/runs`)
  const savedRun = (await history.json()).at(-1)
  expect(savedRun.result.status).toBe('quality_rejected')
  expect(savedRun.result.points).toEqual([])
  expect(savedRun.result.artifacts).toEqual([])
  const quality = savedRun.result.quality
  await expect(rejectedRow.locator('.geometry-diagnostics')).toContainText(
    `${(quality.positive_depth_support_ratio * 100).toFixed(1)}%`,
  )
  await expect(rejectedRow.locator('.geometry-diagnostics')).toContainText(
    `${(quality.first_inlier_hull_area_ratio * 100).toFixed(1)}% hull`,
  )

  await page.reload()
  await page.getByLabel('Active dataset').selectOption({ label: name })
  await page.getByRole('button', { name: 'Processing results', exact: true }).click()
  const restoredRow = page.locator(
    '.reconstruction-history-row[data-reconstruction-status="quality_rejected"]',
  )
  await expect(restoredRow).toBeVisible()
  await expect(restoredRow.getByRole('status')).toHaveText('quality rejected')
  await expect(restoredRow.locator('a')).toHaveCount(0)
  await expect(restoredRow).toContainText('insufficient cheirality')
  await expect(restoredRow.locator('.geometry-diagnostics')).toContainText(
    `${(quality.positive_depth_support_ratio * 100).toFixed(1)}%`,
  )
  await expect(restoredRow.locator('.geometry-diagnostics')).toContainText(
    `${(quality.second_inlier_hull_area_ratio * 100).toFixed(1)}% hull`,
  )
  expect(consoleErrors).toEqual([])
  expect(pageErrors).toEqual([])
  expect(failedApiResponses).toEqual([])
}
)

test('layout, labels, and keyboard focus are usable at requested viewports', async ({
  page,
}) => {
  await page.goto('/')
  const firstName = `acceptance-responsive-first-${Date.now()}`
  await createDataset(page, firstName)
  await page.getByLabel('Interchange ZIP package').setInputFiles(packagePath('valid-image.zip'))
  await page.getByRole('button', { name: 'Import into selected dataset' }).click()
  await expect(page.getByRole('status')).toContainText('Imported 1 observations')
  const firstId = await page.getByLabel('Active dataset').inputValue()

  await page.getByRole('button', { name: 'Overview' }).click()
  const secondName = `acceptance-responsive-second-${Date.now()}`
  await createDataset(page, secondName)
  const secondId = await page.getByLabel('Active dataset').inputValue()
  expect(firstId).not.toBe(secondId)

  await page.setViewportSize({ width: 375, height: 812 })
  const datasetSelect = page.getByLabel('Active dataset')
  await expect(datasetSelect).toBeVisible()
  await datasetSelect.selectOption(firstId)
  await page.getByRole('button', { name: 'Observations', exact: true }).click()
  const observationRow = page.getByRole('button', { name: /frame-1/ })
  await expect(observationRow).toBeVisible()
  await datasetSelect.selectOption(secondId)
  await expect(page.getByRole('heading', { name: 'No observations imported' })).toBeVisible()
  await datasetSelect.selectOption(firstId)
  await expect(observationRow).toBeVisible()
  await observationRow.click()

  for (const viewport of [
    { width: 375, height: 812 },
    { width: 768, height: 1024 },
    { width: 1440, height: 900 },
  ]) {
    await page.setViewportSize(viewport)
    await page.getByRole('button', { name: 'Overview' }).click()
    await expect(datasetSelect).toBeVisible()
    await expect(page.getByLabel('Dataset name')).toBeVisible()
    await expect(page.getByLabel('Interchange ZIP package')).toBeVisible()
    await page.getByRole('button', { name: 'Observations', exact: true }).click()
    const preview = page.getByRole('img', { name: 'Image observation frame-1' })
    await expect(preview).toBeVisible()
    const previewBounds = await page.locator('.image-preview').boundingBox()
    expect(previewBounds).not.toBeNull()
    expect(previewBounds!.x + previewBounds!.width).toBeLessThanOrEqual(viewport.width)

    const dimensions = await page.evaluate(() => ({
      clientWidth: document.documentElement.clientWidth,
      scrollWidth: document.documentElement.scrollWidth,
    }))
    expect(dimensions.scrollWidth, `horizontal overflow at ${viewport.width}px`).toBeLessThanOrEqual(
      dimensions.clientWidth,
    )
    await expect(page.getByRole('navigation', { name: 'Dataset navigation' })).toBeVisible()
    await page.keyboard.press('Tab')
    const focusStyle = await page.evaluate(() => {
      const active = document.activeElement
      return active ? getComputedStyle(active).outlineStyle : ''
    })
    expect(focusStyle).toBe('solid')
  }
})
