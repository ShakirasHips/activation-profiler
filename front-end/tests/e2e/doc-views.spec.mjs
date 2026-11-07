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
