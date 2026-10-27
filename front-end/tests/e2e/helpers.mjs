import { readFileSync } from 'node:fs';

const fake = readFileSync(new URL('fake-worker.js', import.meta.url), 'utf8');

/** The chat page with fake-worker.js for its model. */
export async function openChat(page, path = '/') {
  await page.route('**/chat/chat-worker.js', (r) => r.fulfill({ contentType: 'text/javascript', body: fake }));
  await page.goto(path);
}

/** A theme chosen before the page loads, as the theme button would keep it. */
export async function useTheme(page, theme) {
  await page.addInitScript((t) => localStorage.setItem('theme', t), theme);
}
