import { test, expect } from '@playwright/test';
import { openChat } from './helpers.mjs';

test('offers the model download and starter questions', async ({ page }) => {
  await openChat(page);
  await expect(page.locator('#model-text')).toContainText('226 MB to download once');
  await expect(page.locator('#load')).toBeVisible();
  await expect(page.locator('.try button')).toHaveCount(3);
});

test('More examples shows other starter questions, and comes back round', async ({ page }) => {
  await openChat(page);
  const first = page.locator('.try button').first();
  await expect(first).toHaveText('Hey, how are you?');
  await page.getByRole('button', { name: 'More examples' }).click();
  await expect(page.locator('.try button')).toHaveCount(3);
  await expect(first).toHaveText('Should I pay off my car loan early?');
  for (let i = 0; i < 7; i++) await page.getByRole('button', { name: 'More examples' }).click();
  await expect(first).toHaveText('Hey, how are you?');
});

test('a reply can be copied', async ({ page, context }) => {
  await context.grantPermissions(['clipboard-read', 'clipboard-write']);
  await openChat(page);
  await page.getByRole('button', { name: 'How do I stop my sourdough being so dense?' }).click();
  const copy = page.locator('.msg.bot .meta button');
  await copy.click();
  await expect(copy).toHaveText('Copied');
  expect(await page.evaluate(() => navigator.clipboard.readText())).toContain('Dense sourdough is usually **underproofed**.');
});

test('a starter question gets the router line, a Markdown reply and follow-ups', async ({ page }) => {
  await openChat(page);
  await page.getByRole('button', { name: 'How do I stop my sourdough being so dense?' }).click();
  await expect(page.locator('.msg.user')).toHaveText('How do I stop my sourdough being so dense?');
  await expect(page.locator('.route')).toContainText('cooking package, downloaded 0.72 MB');
  const reply = page.locator('.msg.bot');
  await expect(reply.locator('strong')).toHaveText('underproofed');
  await expect(reply.locator('ol li')).toHaveCount(2);
  await expect(reply.locator('.meta')).toContainText('31 tokens');
  await expect(page.locator('#model-text')).toContainText('ready on the CPU');
  await expect(page.locator('#packs .chip')).toHaveText('cooking');
  const chips = reply.locator('.followups button');
  await expect(chips).toHaveCount(3);
  await expect(chips.first()).toHaveText('How warm should the kitchen be?');
});

test('a follow-up asks it, and the old suggestions go', async ({ page }) => {
  await openChat(page);
  await page.locator('#input').fill('How do I stop my sourdough being so dense?');
  await page.locator('#input').press('Enter');
  await page.locator('.followups button').first().click();
  await expect(page.locator('.msg.user')).toHaveCount(2);
  await expect(page.locator('.msg.user').last()).toHaveText('How warm should the kitchen be?');
  await expect(page.locator('.msg.bot').last().locator('.followups button')).toHaveCount(2);
  await expect(page.locator('.followups')).toHaveCount(1);
});

test('follow-ups and packages can be switched off, and stay off', async ({ page }) => {
  await openChat(page);
  await page.getByLabel('Follow-ups').uncheck();
  await page.getByLabel('Packages').uncheck();
  await expect(page.locator('#privacy')).toContainText('nothing leaves your device');
  await page.locator('#input').fill('Hello');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.route')).toHaveText('Packages off: the base model alone.');
  await expect(page.locator('.msg.bot .meta')).toBeVisible();
  await page.waitForTimeout(200);
  await expect(page.locator('.followups')).toHaveCount(0);
  await page.reload();
  await expect(page.getByLabel('Follow-ups')).not.toBeChecked();
  await expect(page.getByLabel('Packages')).not.toBeChecked();
});

test('the context starts at 2K, can be changed once loaded, and is remembered', async ({ page }) => {
  await openChat(page);
  const ctx = page.locator('#context');
  await expect(ctx).toHaveValue('2048');
  await page.locator('#input').fill('Hello');
  await page.locator('#input').press('Enter');
  await expect(page.locator('#model-text')).toContainText('Context 2048 tokens');
  await expect(page.locator('.msg.bot .meta')).toBeVisible();
  await ctx.selectOption('4096');
  await expect(page.locator('#model-text')).toContainText('Context 4096 tokens');
  await page.reload();
  await expect(ctx).toHaveValue('4096');
});

test('New chat clears the conversation', async ({ page }) => {
  await openChat(page);
  await page.locator('#input').fill('Hello');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.bot .meta')).toBeVisible();
  await page.getByRole('button', { name: 'New chat' }).click();
  await expect(page.locator('.msg')).toHaveCount(0);
});

test('scrolling up while a reply is written stays put, and scrolling back down follows again', async ({ page, isMobile }) => {
  test.skip(isMobile, 'the mouse wheel is a desktop test');
  await openChat(page);
  await page.locator('#input').fill('Give me a long answer about sourdough.');
  await page.locator('#input').press('Enter');
  const reply = page.locator('.msg.bot');
  await expect(reply).toContainText('Paragraph 20');
  const top = () => page.evaluate(() => document.scrollingElement.scrollTop);
  const fromBottom = () => page.evaluate(() => {
    const el = document.scrollingElement;
    return el.scrollHeight - el.scrollTop - innerHeight;
  });
  await page.mouse.move(640, 400);
  await page.mouse.wheel(0, -600);
  await page.waitForTimeout(300);
  const up = await top();
  await expect(reply).toContainText('Paragraph 45');
  expect(Math.abs((await top()) - up)).toBeLessThan(5);
  expect(await fromBottom()).toBeGreaterThan(300);
  await page.mouse.wheel(0, 100000);
  await expect(reply.locator('.meta')).toContainText('31 tokens');
  await expect.poll(fromBottom).toBeLessThan(40);
});

test('a compacted conversation shows its summary above the question, and sends it with the next one', async ({ page }) => {
  await openChat(page);
  await page.getByLabel('Follow-ups').uncheck();
  await page.locator('#input').fill('How do I stop my sourdough being so dense?');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.bot .meta')).toHaveCount(1);
  await page.locator('#input').fill('Now compact this');
  await page.locator('#input').press('Enter');
  const note = page.locator('details.compacted');
  await expect(note).toContainText('Earlier messages summarised to fit the context (1 exchange)');
  await expect(page.locator('.msg.user').last().locator('xpath=preceding-sibling::*[1]')).toHaveClass(/compacted/);
  await note.locator('summary').click();
  await expect(note.locator('p')).toHaveText('The user asked about sourdough.');
  await expect(page.locator('.msg.bot .meta')).toHaveCount(2);
  await page.locator('#input').fill('Do you remember?');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.bot').last()).toContainText('Remembered (2): The user asked about sourdough.');
  await page.locator('#new').click();
  await page.locator('#input').fill('Do you remember?');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.bot').last()).toContainText('Remembered (undefined): undefined');
});
