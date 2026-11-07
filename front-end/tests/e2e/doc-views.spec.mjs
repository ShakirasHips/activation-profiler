// A document's view as the side panel shows it, in the browser: what the page makes, set at the panel's width.
import { test, expect } from '@playwright/test';
import { makeDocument } from '../../chat/documents.js';

// A deck's cover with a title of two lines and a subtitle of two: the title was cut off above the slide in a
// narrow panel (the band a fixed height, the words sized in px; the 4B's renewables deck, 2026-11-07).
test('a deck cover\'s long title and subtitle stay on the slide in a narrow view', async ({ page }) => {
  const md = '---\ntype: slides\nlook: modern\n---\n# Renewables: Powering Our Future\nA comprehensive overview of renewable energy sources for university tutorials.\n\n## Solar Energy\n- Panels turn light into power\n';
  const { html } = makeDocument('pptx', md, 'Make a 6-slide presentation on renewable energy for my uni tutorial');
  await page.setViewportSize({ width: 560, height: 900 });
  await page.setContent(html);
  const [slide, title] = await Promise.all([page.locator('.slide.cover').boundingBox(), page.locator('.slide.cover h2').boundingBox()]);
  expect(title.y).toBeGreaterThanOrEqual(slide.y);
  expect(title.y + title.height).toBeLessThanOrEqual(slide.y + slide.height);
});

// The documents' own fonts in a Word file's view (doc-fonts.js's @font-face): an elegant document's headings in the
// display serif, loaded from the site (2026-11-07).
test('a Word document\'s view loads the display serif for an elegant look\'s headings', async ({ page }) => {
  // (The built site names its fonts by their contents: this reads them where the sources are.)
  test.skip(!!process.env.SITE, 'the sources\' fonts');
  const { loadDocFonts } = await import('../../chat/doc-fonts.js');
  await loadDocFonts();
  await page.goto('/chat/chat.html?selftest=0').catch(() => {});
  const { html } = makeDocument('docx', '---\ntype: invitation\nlook: elegant\n---\n# The Winter Gala\nAn evening of music\n\n## Details\nDinner at seven.', 'Write a Word document invitation to our gala');
  // The view as the page shows it: from the site, so its fonts' addresses resolve (here, the site's own path).
  const site = html.replace(/url\("file:\/\/[^"]*\/front-end\/chat\/fonts\//g, 'url("/chat/fonts/');
  await page.setContent(site);
  await page.evaluate(() => document.fonts.ready);
  const ok = await page.evaluate(() => document.fonts.check('20px "DM Serif Display"'));
  const family = await page.locator('h2').first().evaluate((e) => getComputedStyle(e).fontFamily);
  expect(family).toContain('DM Serif Display');
  expect(ok).toBe(true);
});
