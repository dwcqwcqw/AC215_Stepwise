import { expect, test } from '@playwright/test';
import { mkdir, readFile } from 'node:fs/promises';
import { join } from 'node:path';

async function sample(page) {
  await page.goto('/', { waitUntil: 'domcontentloaded' });
  await expect(page.locator('#connection')).toHaveText('Official IELTS rubric connected');
  await page.getByRole('button', { name: 'Try a sample draft' }).click();
  await expect(page.locator('#essay')).not.toHaveValue('');
}

async function capture(page, name) {
  const destination = process.env.STEPWISE_EVIDENCE_DIR;
  if (destination) {
    await mkdir(destination, { recursive: true });
    await page.screenshot({ path: join(destination, name), fullPage: true });
  }
}

test('a learner reviews a draft and downloads an independently checked model essay', async ({ page }) => {
  await sample(page);
  const request = JSON.parse(await readFile(new URL('../../data/ms3/demo-request.json', import.meta.url), 'utf8'));
  await page.locator('#prompt').fill(request.prompt);
  await page.locator('#essay').fill(request.essay);
  await capture(page, 'draft.png');

  const response = page.waitForResponse(r => r.url().endsWith('/api/feedback/stream'));
  await page.getByRole('button', { name: 'Review my writing' }).click();
  expect((await response).headers()['content-type']).toContain('application/x-ndjson');
  await expect(page.locator('#feedback')).toBeVisible();
  await expect(page.locator('#score-summary strong').first()).toHaveText('7.0');
  await expect(page.locator('#criteria-tabs button')).toHaveCount(4);
  await page.locator('#criteria-tabs button').last().click();
  await expect(page.locator('#feedback-detail')).toContainText('Develop concrete support');
  await capture(page, 'feedback.png');

  await page.locator('#feedback').getByRole('button', { name: 'Create a model essay' }).click();
  await page.locator('#goal-band').selectOption('6.5-7.5');
  await capture(page, 'goals.png');
  await page.getByRole('button', { name: 'Generate my model essay' }).click();
  await expect(page.locator('#model')).toBeVisible();
  await expect(page.locator('#model-title')).toHaveText('Balancing digital services and public libraries');
  await expect(page.locator('#score-comparison tbody tr')).toHaveCount(4);
  await expect(page.locator('#score-comparison')).toBeVisible();
  await expect(page.locator('#model-estimate-value')).toHaveText('7.0');
  await expect(page.locator('#model-notice')).toContainText('Within target range');
  await capture(page, 'model.png');

  const download = page.waitForEvent('download');
  await page.getByRole('button', { name: 'Download essay & feedback' }).click();
  expect((await download).suggestedFilename()).toMatch(/\.txt$/);
});

test('a streamed provider error preserves the draft and allows retry', async ({ page }) => {
  await sample(page);
  const essay = page.locator('#essay');
  const original = await essay.inputValue();
  await essay.fill(`Test provider unavailable. ${original}`);
  await page.getByRole('button', { name: 'Review my writing' }).click();
  await expect(page.getByRole('alert')).toContainText('temporarily unavailable');
  await expect(essay).toHaveValue(`Test provider unavailable. ${original}`);

  await essay.fill(original);
  await page.getByRole('button', { name: 'Review my writing' }).click();
  await expect(page.locator('#feedback')).toBeVisible();
  await expect(page.getByRole('alert')).toBeHidden();
});
