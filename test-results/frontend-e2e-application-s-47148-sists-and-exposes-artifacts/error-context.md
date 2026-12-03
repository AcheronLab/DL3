# Instructions

- Following Playwright test failed.
- Explain why, be concise, respect Playwright best practices.
- Provide a snippet of code with the fix, if possible.

# Test info

- Name: frontend/e2e/application.spec.ts >> successful synthetic two-view reconstruction persists and exposes artifacts
- Location: frontend/e2e/application.spec.ts:220:1

# Error details

```
Error: page.goto: Protocol error (Page.navigate): Cannot navigate to invalid URL
Call log:
  - navigating to "/", waiting until "load"

```

# Test source

```ts
  123 |   await page.goto('/')
  124 |   const emptyName = `acceptance-empty-${Date.now()}`
  125 |   await createDataset(page, emptyName)
  126 |   await page.getByRole('button', { name: 'Observations', exact: true }).click()
  127 |   await expect(page.getByRole('heading', { name: 'No observations imported' })).toBeVisible()
  128 | 
  129 |   await page.getByRole('button', { name: 'Overview' }).click()
  130 |   await page.getByLabel('Interchange ZIP package').setInputFiles(packagePath('invalid-package.zip'))
  131 |   await page.getByRole('button', { name: 'Import into selected dataset' }).click()
  132 |   await expect(page.getByRole('alert')).toContainText(/valid supported ZIP/i)
  133 | 
  134 |   const datasetId = await page.getByLabel('Active dataset').inputValue()
  135 |   const missing = await page.request.get(
  136 |     `/api/datasets/${datasetId}/observations/not-present/media?kind=image_frame`,
  137 |   )
  138 |   expect(missing.status()).toBe(404)
  139 | 
  140 |   await page.route('**/quality/history', (route) => route.abort())
  141 |   await page.reload()
  142 |   await expect(page.getByRole('alert')).toContainText(/failed to fetch|network/i)
  143 |   await page.unroute('**/quality/history')
  144 |   await page.reload()
  145 |   await page.getByLabel('Active dataset').selectOption(datasetId)
  146 |   await page.getByRole('button', { name: 'Observations', exact: true }).click()
  147 |   await expect(page.getByRole('heading', { name: 'No observations imported' })).toBeVisible()
  148 | })
  149 | 
  150 | test('network interruption on startup gives feedback and recovers on reload', async ({
  151 |   page,
  152 | }) => {
  153 |   await page.route('**/api/datasets', (route) => route.abort())
  154 |   await page.goto('/')
  155 |   await expect(page.getByRole('alert')).toContainText(/failed to fetch|network/i)
  156 |   await page.unroute('**/api/datasets')
  157 |   await page.reload()
  158 |   await expect(page.getByLabel('Active dataset')).toBeEnabled()
  159 | })
  160 | 
  161 | test('observation pagination appends the remaining server page', async ({ page }) => {
  162 |   await page.goto('/')
  163 |   const datasetName = `acceptance-pagination-${Date.now()}`
  164 |   await createDataset(page, datasetName)
  165 |   await page.getByLabel('Interchange ZIP package').setInputFiles(packagePath('many-images.zip'))
  166 |   await page.getByRole('button', { name: 'Import into selected dataset' }).click()
  167 |   await expect(page.getByRole('status')).toContainText('Imported 502 observations')
  168 |   await page.getByRole('button', { name: 'Observations', exact: true }).click()
  169 |   await expect(page.getByText('500 loaded')).toBeVisible()
  170 |   const loadMore = page.getByRole('button', { name: 'Load more observations' })
  171 |   await loadMore.click()
  172 |   await expect(page.getByText('502 loaded')).toBeVisible()
  173 |   await expect(page.getByRole('button', { name: 'frame-502' })).toBeVisible()
  174 | })
  175 | 
  176 | test('switching datasets during a delayed response cannot show stale observations', async ({
  177 |   page,
  178 | }) => {
  179 |   await page.goto('/')
  180 |   const firstName = `acceptance-switch-first-${Date.now()}`
  181 |   await createDataset(page, firstName)
  182 |   await page.getByLabel('Interchange ZIP package').setInputFiles(packagePath('valid-image.zip'))
  183 |   await page.getByRole('button', { name: 'Import into selected dataset' }).click()
  184 |   await expect(page.getByRole('status')).toContainText('Imported 1 observations')
  185 |   const firstId = await page.getByLabel('Active dataset').inputValue()
  186 | 
  187 |   await page.getByRole('button', { name: 'Overview' }).click()
  188 |   const secondName = `acceptance-switch-second-${Date.now()}`
  189 |   await createDataset(page, secondName)
  190 |   await page.getByLabel('Interchange ZIP package').setInputFiles(packagePath('alternate-image.zip'))
  191 |   await page.getByRole('button', { name: 'Import into selected dataset' }).click()
  192 |   await expect(page.getByRole('status')).toContainText('Imported 1 observations')
  193 |   const secondId = await page.getByLabel('Active dataset').inputValue()
  194 | 
  195 |   await page.getByRole('button', { name: 'Overview' }).click()
  196 |   await page.getByRole('button', { name: 'Observations', exact: true }).click()
  197 |   const delayedResponse = page.waitForRequest(
  198 |     (request) =>
  199 |       request.url().includes(`/api/datasets/${firstId}`) &&
  200 |       request.method() === 'GET',
  201 |   )
  202 |   let releaseFirstResponse: (() => void) | undefined
  203 |   await page.route(`**/api/datasets/${firstId}`, async (route) => {
  204 |     await new Promise<void>((resolve) => {
  205 |       releaseFirstResponse = resolve
  206 |     })
  207 |     await route.continue()
  208 |   })
  209 |   await page.getByLabel('Active dataset').selectOption(firstId)
  210 |   await delayedResponse
  211 |   await expect.poll(() => Boolean(releaseFirstResponse)).toBe(true)
  212 |   await page.getByLabel('Active dataset').selectOption(secondId)
  213 |   await expect(page.getByRole('heading', { name: 'alternate-frame' })).toBeVisible()
  214 |   releaseFirstResponse?.()
  215 |   await expect(page.getByRole('heading', { name: 'alternate-frame' })).toBeVisible()
  216 |   await expect(page.getByRole('heading', { name: 'frame-1' })).toHaveCount(0)
  217 |   await page.unroute(`**/api/datasets/${firstId}`)
  218 | })
  219 | 
  220 | test('successful synthetic two-view reconstruction persists and exposes artifacts', async ({
  221 |   page,
  222 | }) => {
> 223 |   await page.goto('/')
      |              ^ Error: page.goto: Protocol error (Page.navigate): Cannot navigate to invalid URL
  224 |   const name = `acceptance-sfm-${Date.now()}`
  225 |   await createDataset(page, name)
  226 |   await page.getByLabel('Interchange ZIP package').setInputFiles(packagePath('synthetic-reconstruction.zip'))
  227 |   await page.getByRole('button', { name: 'Import into selected dataset' }).click()
  228 |   await expect(page.getByRole('status')).toContainText('Imported 3 observations and 2 payloads')
  229 | 
  230 |   await page.getByRole('button', { name: 'Processing results', exact: true }).click()
  231 |   await page.getByRole('button', { name: 'Run reconstruction preflight' }).click()
  232 | 
  233 |   await expect(page.getByText('succeeded', { exact: true })).toBeVisible()
  234 |   await expect(page.getByText(/281|geometric inlier|triangulated point|unknown relative scale/i)).toBeVisible()
  235 |   await expect(page.getByRole('link', { name: 'Download manifest' })).toBeVisible()
  236 |   await expect(page.getByRole('link', { name: 'Download PLY' })).toBeVisible()
  237 |   await page.reload()
  238 |   await page.getByRole('button', { name: 'Processing results', exact: true }).click()
  239 |   await expect(page.getByText(/Reconstruction history/)).toBeVisible()
  240 |   await expect(page.getByText(/281|unknown relative scale|succeeded/i)).toBeVisible()
  241 | }
  242 | )
  243 | 
  244 | test('layout, labels, and keyboard focus are usable at requested viewports', async ({
  245 |   page,
  246 | }) => {
  247 |   await page.goto('/')
  248 |   const firstName = `acceptance-responsive-first-${Date.now()}`
  249 |   await createDataset(page, firstName)
  250 |   await page.getByLabel('Interchange ZIP package').setInputFiles(packagePath('valid-image.zip'))
  251 |   await page.getByRole('button', { name: 'Import into selected dataset' }).click()
  252 |   await expect(page.getByRole('status')).toContainText('Imported 1 observations')
  253 |   const firstId = await page.getByLabel('Active dataset').inputValue()
  254 | 
  255 |   await page.getByRole('button', { name: 'Overview' }).click()
  256 |   const secondName = `acceptance-responsive-second-${Date.now()}`
  257 |   await createDataset(page, secondName)
  258 |   const secondId = await page.getByLabel('Active dataset').inputValue()
  259 |   expect(firstId).not.toBe(secondId)
  260 | 
  261 |   await page.setViewportSize({ width: 375, height: 812 })
  262 |   const datasetSelect = page.getByLabel('Active dataset')
  263 |   await expect(datasetSelect).toBeVisible()
  264 |   await datasetSelect.selectOption(firstId)
  265 |   await page.getByRole('button', { name: 'Observations', exact: true }).click()
  266 |   const observationRow = page.getByRole('button', { name: /frame-1/ })
  267 |   await expect(observationRow).toBeVisible()
  268 |   await datasetSelect.selectOption(secondId)
  269 |   await expect(page.getByRole('heading', { name: 'No observations imported' })).toBeVisible()
  270 |   await datasetSelect.selectOption(firstId)
  271 |   await expect(observationRow).toBeVisible()
  272 |   await observationRow.click()
  273 | 
  274 |   for (const viewport of [
  275 |     { width: 375, height: 812 },
  276 |     { width: 768, height: 1024 },
  277 |     { width: 1440, height: 900 },
  278 |   ]) {
  279 |     await page.setViewportSize(viewport)
  280 |     await page.getByRole('button', { name: 'Overview' }).click()
  281 |     await expect(datasetSelect).toBeVisible()
  282 |     await expect(page.getByLabel('Dataset name')).toBeVisible()
  283 |     await expect(page.getByLabel('Interchange ZIP package')).toBeVisible()
  284 |     await page.getByRole('button', { name: 'Observations', exact: true }).click()
  285 |     const preview = page.getByRole('img', { name: 'Image observation frame-1' })
  286 |     await expect(preview).toBeVisible()
  287 |     const previewBounds = await page.locator('.image-preview').boundingBox()
  288 |     expect(previewBounds).not.toBeNull()
  289 |     expect(previewBounds!.x + previewBounds!.width).toBeLessThanOrEqual(viewport.width)
  290 | 
  291 |     const dimensions = await page.evaluate(() => ({
  292 |       clientWidth: document.documentElement.clientWidth,
  293 |       scrollWidth: document.documentElement.scrollWidth,
  294 |     }))
  295 |     expect(dimensions.scrollWidth, `horizontal overflow at ${viewport.width}px`).toBeLessThanOrEqual(
  296 |       dimensions.clientWidth,
  297 |     )
  298 |     await expect(page.getByRole('navigation', { name: 'Dataset navigation' })).toBeVisible()
  299 |     await page.keyboard.press('Tab')
  300 |     const focusStyle = await page.evaluate(() => {
  301 |       const active = document.activeElement
  302 |       return active ? getComputedStyle(active).outlineStyle : ''
  303 |     })
  304 |     expect(focusStyle).toBe('solid')
  305 |   }
  306 | })
  307 | 
```