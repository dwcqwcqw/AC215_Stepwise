import { expect, test } from '@playwright/test';
import { mkdir } from 'node:fs/promises';
import { join } from 'node:path';

test('the Docker app shows all four real MoE scores without Google credentials', async ({ page }) => {
  await page.goto('/', { waitUntil: 'domcontentloaded' });
  await page.getByRole('button', { name: 'Try a sample draft' }).click();
  const scored = page.waitForResponse(response => response.url().endsWith('/api/research-score'));
  await page.getByRole('button', { name: 'Score my writing' }).click();
  const response = await scored;
  expect(response.ok()).toBe(true);
  const result = await response.json();
  expect(result.checkpoint_sha256).toBe('9a0348f147fe4fce580bcbb38bafc282f820c11affbf24e27da520a17582b77f');
  await expect(page.locator('#local-score-summary strong').first()).toHaveText(result.overall_band.toFixed(1));
  const cards = page.locator('#local-score-criteria strong');
  await expect(cards).toHaveCount(4);
  for (const [index, criterion] of ['TR', 'CC', 'LR', 'GRA'].entries()) {
    await expect(cards.nth(index)).toHaveText(result.scores[criterion].toFixed(1));
  }
  await expect(page.locator('.steps [data-step="goals"]')).toBeHidden();
  await expect(page.locator('.steps [data-step="model"]')).toBeHidden();
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(1440);
  const directory = process.env.STEPWISE_EVIDENCE_DIR;
  if (directory) {
    await mkdir(directory, { recursive: true });
    await page.screenshot({ path: join(directory, 'real-local-score.png'), fullPage: true });
  }
});
