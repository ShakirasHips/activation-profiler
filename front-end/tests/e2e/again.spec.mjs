// Asking again: Retry and Edit on the last exchange, a package chosen on the router's line, keeping every package
// on the device, and trying a failed question again.
import { test, expect } from '@playwright/test';
import { closeSettings, openChat, openSettings } from './helpers.mjs';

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
  await closeSettings(page);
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
  // The tries as dot points under the reply: what was wrong with the first and what was done, then how it ended.
  await expect(page.locator('.msg.bot .tries li')).toHaveCount(2);
  await expect(page.locator('.msg.bot .tries li').first()).toContainText(/^Try 1: it stopped with an error \(.*Fix: sent back with what went wrong, to be mended\. ?View$/);
  await expect(page.locator('.msg.bot .tries li').last()).toHaveText('Try 2: it works. Kept.');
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
  await expect(page.locator('.msg.bot .tries li')).toHaveCount(4);
  await expect(page.locator('.msg.bot .tries li').last()).toContainText('No tries left');
  await expect(page.locator('.msg.bot')).toHaveCount(1);
});

test('A page that works the first time is left as it is', async ({ page }) => {
  await openChat(page, '/', { check: true });
  await page.locator('#input').fill('Show me options');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.bot .page-check')).toHaveText('Page tried: it works');
});

test('A reply\'s code stays folded while its page is tried, and shows once that is done', async ({ page }) => {
  await openChat(page, '/', { check: true });
  await page.locator('#input').fill('Make a counter with a button');
  await page.locator('#input').press('Enter');
  // While it is written and tried (the first try fails and is written again), no code can be seen.
  await expect(page.locator('.msg.bot.hold-code')).toHaveCount(1);
  await expect(page.locator('.side.open, aside.side')).toHaveCount(0);
  await expect(page.locator('.msg.bot .page-check')).toHaveText('Page tried: it works, try 2 of 4', { timeout: 15000 });
  await expect(page.locator('.msg.bot.hold-code')).toHaveCount(0);
  await expect(page.locator('.msg.bot pre code').first()).toBeVisible();
});

test('JavaScript with no page is run too, and an error in it is sent back to be mended', async ({ page }) => {
  await openChat(page, '/', { check: true });
  await page.locator('#input').fill('Write a sum function');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.bot .page-check')).toHaveText('Page tried: it works, try 2 of 4', { timeout: 15000 });
  await expect(page.locator('.msg.bot .tries li').first()).toContainText(/missing is not defined|Can't find variable: missing/);
  await expect(page.locator('.msg.bot pre')).not.toContainText('missing.thing');
});

test('with Documents off a request for a letter is answered in the chat, not as a file', async ({ page }) => {
  await openChat(page, '/', { check: true });
  // (On a phone the switches are folded away under the question box: clicked in the page.)
  await page.locator('#documents').evaluate((el) => el.click());
  await page.locator('#input').fill('Write a letter to my landlord about the heating');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.bot .meta')).toHaveCount(1, { timeout: 15000 });
  await expect(page.locator('.msg.bot.doc')).toHaveCount(0);
  await page.reload();
  await expect(page.locator('#documents')).not.toBeChecked();
});

test('a Node program is run with stand-ins for Node\'s modules: a syntax error in it is found and sent back, and the mended one runs', async ({ page }) => {
  await openChat(page, '/', { check: true });
  await page.locator('#input').fill('Write a node program');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.bot .page-check')).toHaveText('Page tried: it works, try 2 of 4', { timeout: 15000 });
  await expect(page.locator('.msg.bot .tries li').first()).toContainText('SyntaxError');
});

test('a script with a syntax error (and exports behind a typeof test) is run, fails, and is sent back', async ({ page }) => {
  await openChat(page, '/', { check: true });
  await page.locator('#input').fill('Write a sorting script');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.bot .page-check')).toHaveText('Page tried: it works, try 2 of 4', { timeout: 15000 });
  await expect(page.locator('.msg.bot .tries li').first()).toContainText('SyntaxError');
});

test('the Claims button pops out the claims database: every run of the conversation and what was seen', async ({ page }) => {
  await openChat(page, '/', { check: true });
  await page.locator('#claims').evaluate((el) => el.click());
  await expect(page.locator('#claims-box')).toBeVisible();
  await expect(page.locator('#claims-body')).toContainText('Nothing run yet');
  await page.locator('#input').fill('Make a counter with a button');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.bot .page-check')).toHaveText('Page tried: it works, try 2 of 4', { timeout: 15000 });
  await expect(page.locator('#claims-body details.run')).toHaveCount(2);
  await expect(page.locator('#claims-body details.run').first()).toContainText('try 1');
  await expect(page.locator('#claims-body details.run').last()).toContainText('The page has these buttons: Add.');
  await page.locator('#claims-close').click();
  await expect(page.locator('#claims-box')).toBeHidden();
});

test('The claims are kept with their chat: back after a reload, gone in a new chat, back when the chat is opened again', async ({ page }) => {
  await openChat(page, '/', { check: true });
  await page.locator('#input').fill('Write a sum function');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.bot .page-check')).toHaveText('Page tried: it works, try 2 of 4', { timeout: 15000 });
  const box = page.locator('#claims-body');
  await page.locator('#claims').evaluate((el) => el.click());
  await expect(box).toContainText('Runs (2)');
  await page.reload();
  await page.locator('#claims').evaluate((el) => el.click());
  await expect(box).toContainText('Runs (2)');
  await page.locator('#new').evaluate((el) => el.click());
  await expect(box).toContainText('Runs (0)');
  await page.locator('#chats-list .open').first().evaluate((el) => el.click());
  await expect(box).toContainText('Runs (2)');
});

test('with the request check on, the model writes a test for each thing asked for and the tests decide: a failed one sends the program back with its code', async ({ page }) => {
  await page.addInitScript(() => { try { localStorage.setItem('page-world', '1'); } catch {} });
  await openChat(page, '/', { check: true, base: { packages: false } });
  await page.locator('#input').fill('Write a sum function');
  await page.locator('#input').press('Enter');
  const reply = page.locator('.msg.bot').last();
  await expect(reply.locator('.page-check')).toContainText('1 of 2 things asked for seen', { timeout: 20000 });
  await expect(reply.locator('.page-check')).toContainText('an earlier try kept');
  const store = reply.locator('.store');
  await store.evaluate((d) => { d.open = true; });
  await expect(store).toContainText('its test passed');
  await expect(store).toContainText('its test failed');
  await expect(reply.locator('.tries')).toContainText('not seen: "The program takes one number from another."');
});
