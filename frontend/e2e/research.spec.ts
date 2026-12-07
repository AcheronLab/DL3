import { expect, test } from '@playwright/test'
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

function fixture(name: string): Buffer {
  const directory = process.env.DRONE3D_E2E_FIXTURES
  if (!directory) throw new Error('DRONE3D_E2E_FIXTURES is not configured')
  return readFileSync(resolve(directory, name))
}

test('benchmark registry and planning surface backend capability limits without offering unsupported execution', async ({ page }) => {
  const suffix = Date.now()
  const datasetId = `research-${suffix}`
  const name = `Research ${suffix}`
  const created = await page.request.post('/api/datasets', { data: { dataset_id: datasetId, name } })
  expect(created.status()).toBe(201)
  const imported = await page.request.post(`/api/datasets/${datasetId}/import`, {
    data: fixture('synthetic-reconstruction.zip'),
    headers: { 'content-type': 'application/zip' },
  })
  expect(imported.status()).toBe(200)
  const importId = (await imported.json()).import_id as string

  await page.goto('/')
  await expect(page.getByLabel('Active dataset')).toHaveValue(datasetId)
  await page.getByRole('button', { name: 'Benchmarks', exact: true }).click()
  await expect(page.getByRole('heading', { name: 'Benchmark workspace' })).toBeVisible()
  const definitionId = `research-benchmark-${suffix}`
  await page.getByLabel('Definition ID').fill(definitionId)
  await page.getByLabel('Immutable version').fill('1.0.0')
  await page.getByLabel('Name').fill(`Research benchmark ${suffix}`)
  await page.getByRole('button', { name: 'Register immutable definition' }).click()
  await expect(page.getByRole('status')).toContainText('Registered immutable')
  await expect(page.getByText(/Immutable definition SHA-256/)).toBeVisible()

  const duplicate = await page.request.post('/api/benchmarks/definitions', {
    data: await (await page.request.get(`/api/benchmarks/definitions/${definitionId}/1.0.0`)).json().then((body) => body.definition),
  })
  expect(duplicate.status()).toBe(409)

  await page.getByRole('tab', { name: 'Plans' }).click()
  await page.getByLabel('Definition and version').selectOption({ label: `${definitionId} · 1.0.0` })
  await page.getByRole('button', { name: 'Create persisted plan' }).click()
  await expect(page.getByText(/Persisted plan/)).toBeVisible()
  const planStatus = page.locator('.plan-detail .status')
  await expect(planStatus).toBeVisible()
  const statusText = (await planStatus.textContent())?.toLowerCase() ?? ''
  expect(['valid', 'valid with warnings', 'not supported', 'invalid']).toContain(statusText)
  await expect(page.getByText(new RegExp(importId))).toBeVisible()

  await page.getByRole('tab', { name: 'Trials' }).click()
  await expect(page.getByText(/Plan revision:/)).toContainText(importId)
  await expect(page.getByRole('button', { name: 'Materialize pending trials' })).toBeDisabled()

  await page.setViewportSize({ width: 390, height: 844 })
  await page.getByRole('button', { name: 'Evaluation', exact: true }).click()
  await expect(page.getByRole('heading', { name: 'Evaluation workspace' })).toBeVisible()
  const viewportWidths = await page.evaluate(() => ({
    document: document.documentElement.scrollWidth,
    viewport: document.documentElement.clientWidth,
  }))
  expect(viewportWidths.document).toBeLessThanOrEqual(viewportWidths.viewport)
})

test('evaluation workspace exposes explicit inline sources and history empty state', async ({ page }) => {
  await page.goto('/')
  await page.getByRole('button', { name: 'Evaluation', exact: true }).click()
  await expect(page.getByRole('heading', { name: 'Evaluation workspace' })).toBeVisible()
  await expect(page.getByLabel('Prediction pose samples')).toBeVisible()
  await expect(page.getByLabel('Ground truth pose samples')).toBeVisible()
  await expect(page.getByText(/caller-provided|No artifact decoding/i)).toBeVisible()
  await expect(page.getByText('No saved evaluations for this dataset.')).toBeVisible()
  await expect(page.getByRole('button', { name: 'Run evaluation' })).toBeDisabled()
})
