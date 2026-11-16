// Asking again: Retry and Edit on the last exchange, a package chosen on the router's line, keeping every package
// on the device, and trying a failed question again.
import { test, expect } from '@playwright/test';
import { openChat, openSettings } from './helpers.mjs';

const SOURDOUGH = 'How do I stop my sourdough being so dense?';

async function askSourdough(page) {
  await page.getByRole('button', { name: SOURDOUGH }).click();
  await expect(page.locator('.msg.bot .meta')).toContainText('31 tokens');
}

test('Retry writes the last reply again, in place, and the conversation keeps the new one', async ({ page }) => {
  await openChat(page);
  await askSourdough(page);
  await expect(page.locator('.msg.bot strong')).toHaveText('underproofed');
  await page.getByRole('button', { name: 'Retry' }).click();
  await expect(page.locator('.msg.bot strong')).toHaveText('rise longer');
  await expect(page.locator('.msg.user')).toHaveCount(1);
  await expect(page.locator('.route')).toHaveCount(1);
  await expect(page.locator('.msg.bot')).toHaveCount(1);
  // Saved as it is now.
  await page.reload();
  await expect(page.locator('.msg.bot strong')).toHaveText('rise longer');
  await expect(page.locator('.msg.bot')).toHaveCount(1);
  // A reopened chat can be retried too.
  await expect(page.getByRole('button', { name: 'Retry' })).toBeVisible();
});

test('Edit takes the question back into the box; with nothing left, the chat goes from Chats', async ({ page }) => {
  await openChat(page);
  await askSourdough(page);
  await page.getByRole('button', { name: 'Edit' }).click();
  await expect(page.locator('#input')).toHaveValue(SOURDOUGH);
  await expect(page.locator('#input')).toBeFocused();
  await expect(page.locator('.msg')).toHaveCount(0);
  await expect(page.locator('.try button')).toHaveCount(3);
  await expect(page.locator('#chats-b')).toHaveText('Chats');
  await page.locator('#input').fill('How do I stop my rye bread being so dense?');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.user')).toHaveText('How do I stop my rye bread being so dense?');
  await expect(page.locator('#chats-b')).toHaveText('Chats (1)');
});

test('Edit on a later question keeps what came before, and only the last reply has Retry and Edit', async ({ page }) => {
  await openChat(page);
  await askSourdough(page);
  await page.locator('#input').fill('And for rye?');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.bot')).toHaveCount(2);
  await expect(page.locator('.msg.bot').last().locator('.meta')).toContainText('31 tokens');
  await expect(page.getByRole('button', { name: 'Retry' })).toHaveCount(1);
  await expect(page.locator('.msg.bot').last().getByRole('button', { name: 'Retry' })).toBeVisible();
  await page.getByRole('button', { name: 'Edit' }).click();
  await expect(page.locator('#input')).toHaveValue('And for rye?');
  await expect(page.locator('.msg.user')).toHaveText([SOURDOUGH]);
  await expect(page.locator('.msg.bot')).toHaveCount(1);
  // The first exchange is the last now, so it can be retried or edited.
  await expect(page.locator('.msg.bot').getByRole('button', { name: 'Retry' })).toBeVisible();
  await page.reload();
  await expect(page.locator('.msg.user')).toHaveText([SOURDOUGH]);
});

test('a package chosen on the router line answers again with it, and stays chosen for the chat', async ({ page }) => {
  await openChat(page);
  await askSourdough(page);
  const route = page.locator('.route');
  await route.locator('summary').click();
  const pick = route.getByLabel('Answer with');
  await expect(pick).toHaveValue('');
  // Ordered by the router's scores, the rest after.
  await expect(pick.locator('option')).toHaveText(["the router's pick", 'the cooking package', 'the parenting package', 'the law package', 'the base model alone']);
  await pick.selectOption('law');
  await expect(page.locator('.route summary')).toHaveText('law package (your choice)');
  await expect(page.locator('.msg.bot strong')).toHaveText('rise longer');
  await expect(page.locator('.msg.user')).toHaveCount(1);
  // The next question too, and after a reload.
  await page.reload();
  await page.locator('#input').fill('And for rye?');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.route').last().locator('summary')).toHaveText('law package (your choice)');
  await page.locator('.route').last().locator('summary').click();
  await expect(page.locator('.route').last().getByLabel('Answer with')).toHaveValue('law');
  // Back to the router, or the base model alone.
  await expect(page.locator('.msg.bot').last().locator('.meta')).toContainText('31 tokens');
  await page.locator('.route').last().getByLabel('Answer with').selectOption('base');
  await expect(page.locator('.route').last().locator('summary')).toHaveText('your choice: the base model alone');
  await expect(page.locator('.msg.bot').last().locator('.meta')).toContainText('31 tokens');
  await page.locator('.route').last().locator('summary').click();
  await page.locator('.route').last().getByLabel('Answer with').selectOption('');
  await expect(page.locator('.route').last().locator('summary')).toHaveText('cooking package');
  // Only the last exchange's line offers the choice.
  await expect(page.locator('.route .pick')).toHaveCount(1);
});

test('On device keeps every package here and says nothing leaves the device; it needs packages on', async ({ page }) => {
  await openChat(page);
  await openSettings(page);
  await page.getByLabel('On device').check();
  await expect(page.locator('#privacy')).toHaveText('Packages are picked on your device (all 13 kept here): nothing about your questions leaves it.');
  await askSourdough(page);
  await page.locator('.route summary').click();
  await expect(page.locator('.route p:not(.pick)')).toContainText('picked on this device in 12 ms');
  await page.reload();
  await openSettings(page);
  await expect(page.getByLabel('On device')).toBeChecked();
  await expect(page.locator('#privacy')).toContainText('all 13 kept here');
  await page.getByLabel('Packages').uncheck();
  await expect(page.getByLabel('On device')).toBeDisabled();
  await expect(page.locator('#privacy')).toContainText('nothing leaves your device');
});

test('a question that failed can be tried again', async ({ page }) => {
  await openChat(page);
  await page.locator('#input').fill('Please fail first');
  await page.locator('#input').press('Enter');
  const error = page.locator('.msg.error');
  await expect(error).toContainText('the router answered 503');
  await error.getByRole('button', { name: 'Try again' }).click();
  await expect(page.locator('.msg.error')).toHaveCount(0);
  await expect(page.locator('.msg.user')).toHaveCount(1);
  await expect(page.locator('.msg.bot strong')).toHaveText('underproofed');
  await page.reload();
  await expect(page.locator('.msg.user')).toHaveText(['Please fail first']);
});

test('A page that fails when the chat tries it is written again, and the reply says how it went', async ({ page }) => {
  await openChat(page, '/', { check: true });
  await page.locator('#input').fill('Make a counter with a button');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.bot .page-check')).toHaveText('Page tried: it works, try 2 of 4', { timeout: 15000 });
  await expect(page.locator('.msg.bot')).toHaveCount(1);
  await expect(page.locator('.msg.user')).toHaveCount(1);
  await expect(page.locator('.msg.bot pre')).not.toContainText('nothing.here');
  // The conversation keeps the one that works.
  await page.reload();
  await expect(page.locator('.msg.bot')).toHaveCount(1);
  await expect(page.locator('.msg.bot pre')).not.toContainText('nothing.here');
});

test('A page that fails every time is written four times, and the last says why', async ({ page }) => {
  await openChat(page, '/', { check: true });
  await page.locator('#input').fill('Make a stubborn counter');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.bot .page-check')).toContainText('Page tried: it stopped with an error (', { timeout: 20000 });
  await expect(page.locator('.msg.bot .page-check')).toContainText('try 4 of 4');
  await expect(page.locator('.msg.bot')).toHaveCount(1);
});

test('A page that works the first time is left as it is', async ({ page }) => {
  await openChat(page, '/', { check: true });
  await page.locator('#input').fill('Show me options');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.bot .page-check')).toHaveText('Page tried: it works');
});
