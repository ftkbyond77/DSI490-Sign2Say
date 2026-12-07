// Smoke tests: every route opens without a crash (no uncaught page error, no error screen), the Thai 404 / offline / camera messages work.
// Runs against the production build with no back ends (they answer 404 / fail, as when the stack is still starting):
//   npm run build && npm run test:e2e         (CI: .github/workflows/web.yml)
// PW_CHANNEL=chrome uses the installed Chrome instead of Playwright's Chromium (no browser download needed locally).
import { defineConfig, devices } from "@playwright/test";

const PORT = Number(process.env.PW_PORT ?? 3100);

export default defineConfig({
  testDir: "./e2e",
  timeout: 60_000,
  fullyParallel: true,
  retries: process.env.CI ? 1 : 0,
  reporter: process.env.CI ? [["list"], ["html", { open: "never" }]] : "list",
  use: {
    baseURL: `http://localhost:${PORT}`,
    trace: "retain-on-failure",
    ...devices["Desktop Chrome"],
    ...(process.env.PW_CHANNEL ? { channel: process.env.PW_CHANNEL } : {}),
  },
  webServer: {
    command: `npx next start -p ${PORT}`,
    url: `http://localhost:${PORT}/privacy`,
    reuseExistingServer: !process.env.CI,
    timeout: 120_000,
  },
});
