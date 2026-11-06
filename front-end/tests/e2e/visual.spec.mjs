// Screenshots of every page in both themes, compared with the saved ones (see playwright.config.mjs). Motion is
// off (reduced motion, CSS animations finished), and what changes from run to run (timings) is masked.
import { test, expect } from '@playwright/test';
import { openChat } from './helpers.mjs';

// The references are the pages as Playwright's container image renders them (test.yml), so the comparison runs
// there (CI), or where asked (SHOTS=1): on another machine the fonts differ and every page comes out a different
// height (2026-11-06, the user: "these screenshots tests are so flakey").
test.skip(!process.env.CI && !process.env.SHOTS, 'screenshots are compared in CI, or with SHOTS=1');

const PAGES = [
  { name: 'chat', path: '/' },
  { name: 'packages', path: '/packages/', ready: '#grid > article' },
  { name: 'about', path: '/about/' },
  { name: '404', path: '/no-such-page' },
];

async function settle(page) {
  await page.evaluate(() => document.fonts.ready);
  // Smooth scrolling and the reply's reveal run on frames; let them finish.
  await page.waitForTimeout(300);
}

for (const scheme of ['dark', 'light']) {
  test.describe(scheme, () => {
    test.beforeEach(async ({ page }) => page.emulateMedia({ colorScheme: scheme }));

    for (const p of PAGES) {
      test(p.name, async ({ page }) => {
        await openChat(page, p.path);
        if (p.ready) await expect(page.locator(p.ready).first()).toBeVisible({ timeout: 20000 });
        await settle(page);
        await expect(page).toHaveScreenshot(`${p.name}-${scheme}.png`, { fullPage: true, mask: (p.mask ?? []).map((m) => page.locator(m)) });
      });
    }

    test('chat with a reply', async ({ page }) => {
      await openChat(page);
      await page.getByRole('button', { name: 'How do I stop my sourdough being so dense?' }).click();
      await expect(page.locator('.followups button')).toHaveCount(3);
      // Two things change on timers after a reply, so a screenshot could catch either look (the iPhone's failed now
      // and then by 1,297 pixels): a package just downloaded is highlighted for 1.5 s, and the duck looks pleased
      // for 1.2 s. Wait for both to rest.
      await expect(page.locator('#packs .chip.new')).toHaveCount(0);
      await expect(page.locator('header .duck')).not.toContainText('^');
      await settle(page);
      // The question box is pinned to the window's bottom, so where it lands in a full-page screenshot depends on
      // how far the page is scrolled, and whether the follow-ups have been scrolled into view yet is a matter of
      // timing: always from the top.
      await page.evaluate(() => scrollTo(0, 0));
      await expect(page).toHaveScreenshot(`chat-reply-${scheme}.png`, { fullPage: true });
    });
  });
}
