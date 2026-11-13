import { test, expect } from '@playwright/test';
import { openChat } from './helpers.mjs';

const PAGES = [
  { path: '/', name: 'Chat', heading: 'tiny-ai chat' },
  { path: '/packages/', name: 'Packages', heading: 'Packages' },
  { path: '/about/', name: 'About', heading: 'About tiny-ai' },
  { path: '/experiments/', name: 'Experiments', heading: 'Experiments' },
];

for (const p of PAGES) {
  test(`${p.name}: the bar links every page and marks this one`, async ({ page }) => {
    const errors = [];
    page.on('pageerror', (e) => errors.push(e.message));
    await openChat(page, p.path);
    await expect(page.locator('h1')).toHaveText(p.heading);
    const nav = page.locator('.topnav');
    for (const q of PAGES) await expect(nav.getByRole('link', { name: q.name })).toBeVisible();
    await expect(nav.locator('[aria-current="page"]')).toHaveText(p.name);
    expect(errors).toEqual([]);
  });
}

test('going between pages fades from one to the other, the bar staying still, but not with reduced motion', async ({ page }) => {
  await page.addInitScript(() => addEventListener('pagereveal', (e) => (window.faded_ = !!e.viewTransition)));
  await page.emulateMedia({ reducedMotion: 'no-preference' });
  await page.goto('/about/');
  await page.locator('.topnav').getByRole('link', { name: 'Packages' }).click();
  await expect(page).toHaveURL(/\/packages\/$/);
  expect(await page.evaluate(() => window.faded_)).toBe(true);
  expect(await page.evaluate(() => getComputedStyle(document.querySelector('.topnav')).viewTransitionName)).toBe('topnav');
  // Links to the site's pages are fetched ahead of a click.
  expect(await page.locator('script[type=speculationrules]').count()).toBe(1);
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.locator('.topnav').getByRole('link', { name: 'About' }).click();
  await expect(page).toHaveURL(/\/about\/$/);
  expect(await page.evaluate(() => window.faded_)).toBe(false);
});

test('the theme button goes auto, light, dark, and is remembered', async ({ page }) => {
  await page.goto('/about/');
  const b = page.locator('.topnav .theme');
  await expect(b).toHaveText('theme: auto');
  await b.click();
  await expect(b).toHaveText('theme: light');
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'light');
  await b.click();
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark');
  await page.goto('/packages/');
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark');
  await expect(page.locator('.topnav .theme')).toHaveText('theme: dark');
  await page.locator('.topnav .theme').click();
  await expect(page.locator('html')).not.toHaveAttribute('data-theme', /./);
});

test('a missing address gets the 404 page', async ({ page }) => {
  const res = await page.goto('/no-such-page');
  expect(res.status()).toBe(404);
  await expect(page.locator('h1')).toHaveText('This page swam off');
  await expect(page.locator('#path')).toHaveText('/no-such-page');
  await page.getByRole('link', { name: 'Back to the chat' }).click();
  await expect(page).toHaveURL(/\/$/);
});

test('the packages page lists every package and routes a question', async ({ page }) => {
  await page.goto('/packages/');
  await expect(page.locator('#grid > *')).toHaveCount(10);
  await expect(page.locator('#summary')).toContainText('packages');
  await page.getByLabel('A question to route').fill('How do I stop my sourdough being so dense?');
  await page.getByRole('button', { name: 'Route' }).click();
  await expect(page.locator('main')).toContainText('Gets cooking-r2 (0.72 MB)');
});

