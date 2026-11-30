import { defineConfig } from '@playwright/test';

const python = 'uv run --project services/api --frozen --group dev';
const api = 'http://127.0.0.1:18000';
const web = 'http://127.0.0.1:18080';
const noProxy = [process.env.no_proxy || process.env.NO_PROXY, '127.0.0.1', 'localhost']
  .filter(Boolean).join(',');

export default defineConfig({
  testDir: './tests/system',
  use: {
    baseURL: web,
    browserName: 'chromium',
    channel: process.env.PLAYWRIGHT_CHROMIUM_CHANNEL,
    viewport: { width: 1440, height: 1050 },
    trace: 'retain-on-failure',
    screenshot: 'only-on-failure',
  },
  webServer: [
    { command: `${python} uvicorn tests.support.system_api:app --port 18000`, url: `${api}/ready` },
    {
      command: `${python} uvicorn services.web.main:app --port 18080`,
      env: { API_URL: api, NO_PROXY: noProxy, no_proxy: noProxy },
      url: `${web}/health`,
    },
  ],
});
