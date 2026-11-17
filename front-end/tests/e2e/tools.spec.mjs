// Tools (chat/tools.js): a question about the time shows what the model looked up on the device, in place of the
// router's line, and the switch in the settings turns them off and stays off.
import { test, expect } from '@playwright/test';
import { closeSettings, openChat, openSettings } from './helpers.mjs';

test('a question about the time shows the time looked up on this device, with the facts the page sent', async ({ page }) => {
  await openChat(page);
  await page.locator('#input').fill('what time is it?');
  await page.locator('#input').press('Enter');
  const route = page.locator('.route');
  await expect(route).toContainText('looked up the time on this device');
  await expect(page.locator('.msg.bot strong')).toHaveText('14:05');
  await route.locator('summary').click();
  // The page sends its own time zone with the question, for check_time.
  const zone = await page.evaluate(() => Intl.DateTimeFormat().resolvedOptions().timeZone);
  await expect(route).toContainText(`14:05 (${zone})`);
  await expect(route).toContainText('Nothing was sent anywhere');
});

test('Tools can be switched off, and stay off: the router answers as before', async ({ page }) => {
  await openChat(page);
  await openSettings(page);
  await page.getByLabel('Tools').uncheck();
  await closeSettings(page);
  await page.locator('#input').fill('what time is it?');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.route')).toContainText('cooking');
  await expect(page.locator('.route')).not.toContainText('looked up');
  await page.reload();
  await openSettings(page);
  await expect(page.getByLabel('Tools')).not.toBeChecked();
});

test('a timer the model sets shows above the question box, counts down and rings; OK stops it', async ({ page }) => {
  await openChat(page);
  await page.locator('#input').fill('set a timer for 2 seconds');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.route')).toContainText('set a timer for Timer on this device');
  const chip = page.locator('#timers .timer');
  await expect(chip).toHaveCount(1);
  await expect(chip.locator('.left')).toHaveText(/^0:0[0-2]$/);
  await expect(chip).toHaveClass(/ringing/, { timeout: 5000 });
  await expect(chip.locator('.left')).toHaveText('done');
  await expect(page).toHaveTitle(/^Timer: Timer - /);
  await chip.getByRole('button', { name: 'Stop the timer for Timer' }).click();
  await expect(page.locator('#timers')).toBeHidden();
});

test('a timer is kept through a reload, and × cancels it', async ({ page }) => {
  await openChat(page);
  await page.locator('#input').fill('set a timer for the pasta, 600 seconds');
  await page.locator('#input').press('Enter');
  await expect(page.locator('#timers .timer .what')).toHaveText('pasta');
  await expect(page.locator('#timers .timer .left')).toHaveText(/^(10:00|9:5\d)$/);
  await page.reload();
  await expect(page.locator('#timers .timer .what')).toHaveText('pasta');
  await page.getByRole('button', { name: 'Cancel the timer for pasta' }).click();
  await expect(page.locator('#timers')).toBeHidden();
  await page.reload();
  await expect(page.locator('#timers .timer')).toHaveCount(0);
});

test('a dice roll says it was picked at random on this device', async ({ page }) => {
  await openChat(page);
  await page.locator('#input').fill('roll a d20');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.route')).toContainText('picked at random on this device');
  await expect(page.locator('.msg.bot strong')).toHaveText('17');
});
