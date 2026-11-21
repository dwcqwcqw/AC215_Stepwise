import { defineConfig } from '@playwright/test';

export default defineConfig({
  testDir: './tests/system',
  testMatch: 'local-score.mjs',
  timeout: 180_000,
  expect: { timeout: 150_000 },
  use: {
    baseURL: process.env.STEPWISE_URL || `http://127.0.0.1:${process.env.STEPWISE_WEB_PORT || 8080}`,
    channel: process.env.PLAYWRIGHT_CHROMIUM_CHANNEL,
    viewport: { width: 1440, height: 1050 },
    trace: 'retain-on-failure',
  },
});
