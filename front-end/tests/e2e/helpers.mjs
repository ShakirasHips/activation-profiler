import { readFileSync } from 'node:fs';

const fake = readFileSync(new URL('fake-worker.js', import.meta.url), 'utf8');

/** The headers every response of the site has (cross-origin isolation): a page that has them may only start workers
 *  whose scripts have them too, so stand-ins need them. */
export const ISOLATED = { 'cross-origin-embedder-policy': 'require-corp', 'cross-origin-opener-policy': 'same-origin', 'cross-origin-resource-policy': 'same-origin' };

/** The chat page with fake-worker.js for its model; with `thinks`, a model that can think first (as Qwen3.5); `base`
 *  changes what models/base.json says (`packages: false`, or `cached: true` for a model kept by the browser);
 *  `check` leaves the chat's trying of pages on. */
export async function openChat(page, path = '/', { thinks = false, base = null, check = false } = {}) {
  let body = thinks ? fake.replace('const THINKS = false;', 'const THINKS = true;') : fake;
  if (base) body = body.replace("cached: false }, m.model));", `cached: false, ...${JSON.stringify(base)} }, m.model));`);
  // chat/chat-worker.js, or assets/chat-worker-<hash>.js in the built site.
  await page.route(/\/chat-worker[-.\w]*\.js$/, (r) => r.fulfill({ contentType: 'text/javascript', headers: ISOLATED, body }));
  // The same "random" order every run (the starter questions are shuffled), so screenshots compare.
  // The chat tries each page a reply writes and asks again for one that fails (code/page-check.js): off here unless
  // a test is about it (`check`), so a reply with a page stays as it first came.
  await page.addInitScript((on) => localStorage.setItem('page-check', on ? '1' : '0'), check);
  await page.addInitScript(() => {
    let seed = 1;
    Math.random = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  });
  await page.goto(path);
}

/** A theme chosen before the page loads, as the theme button would keep it. */
export async function useTheme(page, theme) {
  await page.addInitScript((t) => localStorage.setItem('theme', t), theme);
}

/** The chat's settings, in a dialog over the page: opened here, and closed with `closeSettings` before the page
 *  behind it is used again. */
export async function openSettings(page) {
  if (!(await page.locator('#settings-box').isVisible())) await page.locator('#settings').click();
}
export async function closeSettings(page) {
  if (await page.locator('#settings-box').isVisible()) await page.locator('#settings-x').click();
}
