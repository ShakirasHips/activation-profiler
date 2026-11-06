// Browser tests of the site (e2e/): what the pages do, and screenshots of each in both themes at desktop and
// phone width, compared with the saved ones. Screenshots differ a little between machines (fonts are drawn
// differently), so the saved ones in __screenshots__/ci/ are the CI runner's, and a local run compares with its
// own in __screenshots__/local/ (not in git; `npm run e2e -- --update-snapshots` makes them).
import { defineConfig, devices } from '@playwright/test';

const PORT = 4173;
const where = process.env.CI ? 'ci' : 'local';

export default defineConfig({
  testDir: 'e2e',
  outputDir: 'results',
  snapshotPathTemplate: `__screenshots__/${where}/{projectName}/{arg}{ext}`,
  fullyParallel: true,
  forbidOnly: !!process.env.CI,
  retries: process.env.CI ? 1 : 0,
  reporter: process.env.CI ? [['list'], ['html', { open: 'never', outputFolder: 'report' }]] : 'list',
  // A screenshot passes unless 2% of its pixels differ (each by more than `threshold` of the colour range): a page
  // that really changed (a table row gone, a panel moved) differs far more, while fonts' antialiasing between
  // machines and a stray pixel don't. At 0.2% (until 2026-11-06) every change of environment failed them all (the
  // user: "these screenshots tests are so flakey"); the references are the ones Playwright's container image renders.
  expect: { toHaveScreenshot: { maxDiffPixelRatio: 0.02, threshold: 0.3, animations: 'disabled', caret: 'hide' } },
  // The site's service worker (sw.js) would serve requests that the tests' stand-ins replace (page.route doesn't see
  // what a service worker answers), so it is kept out, except in offline.spec.mjs, which tests it.
  use: { baseURL: `http://127.0.0.1:${PORT}`, reducedMotion: 'reduce', trace: 'retain-on-failure', serviceWorkers: 'block' },
  projects: [
    { name: 'desktop', use: { ...devices['Desktop Chrome'], viewport: { width: 1280, height: 800 } } },
    { name: 'phone', use: { ...devices['Pixel 7'] } },
    // Safari's engine on an iPhone's screen. WebKit needs Ubuntu's libraries (the CI runner has them), so it
    // runs in CI, or locally with WEBKIT=1 (WEBKIT=<launcher> for a WebKit launched another way, as one with those
    // libraries beside it).
    ...(process.env.CI || process.env.WEBKIT
      ? [{ name: 'iphone', use: { ...devices['iPhone 14'], ...(/\//.test(process.env.WEBKIT ?? '') ? { launchOptions: { executablePath: process.env.WEBKIT } } : {}) } }]
      : []),
    // Firefox, for what the code page's console says only (its errors and Fix with tiny-ai): it hid every error of
    // the page's scripts as "Script error." until 2026-11-04 (web-code.js's fromData). In CI, or locally with FIREFOX=1.
    ...(process.env.CI || process.env.FIREFOX
      ? [{ name: 'firefox', grep: /in every browser|Fix with tiny-ai sends/, grepInvert: /narrow screen/, use: { ...devices['Desktop Firefox'], viewport: { width: 1280, height: 800 } } }]
      : []),
  ],
  webServer: { command: `node serve.mjs`, env: { PORT: String(PORT), SITE: process.env.SITE ?? "" }, url: `http://127.0.0.1:${PORT}/robots.txt`, reuseExistingServer: !process.env.CI },
});
