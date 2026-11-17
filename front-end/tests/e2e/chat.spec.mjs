import { test, expect } from '@playwright/test';
import { closeSettings, openChat, openSettings } from './helpers.mjs';

// A document's header (between its --- lines), as kept with the chat.
const front = (text) => /^---\n([\s\S]*?)\n---/.exec(String(text))?.[1] ?? '';
import { FILLER, fakeVoice, speak, startTalk, willHear } from './fake-voice.mjs';

test('offers the model download and starter questions', async ({ page }) => {
  await openChat(page);
  await expect(page.locator('#model-text')).toContainText('226 MB to download once');
  await expect(page.locator('#load')).toBeVisible();
  await expect(page.locator('.try button')).toHaveCount(3);
});

test('the starter questions are shuffled, the web page with a button and the sourdough one always among the first, and More examples comes back round', async ({ page }) => {
  for (let visit = 0; visit < 3; visit++) {
    await openChat(page);
    const first = await page.locator('.try button').allTextContents();
    expect(first).toHaveLength(3);
    expect(first).toContain('Write a website with an increment button');
    expect(first).toContain('How do I stop my sourdough being so dense?');
  }
  const shown = () => page.locator('.try button').allTextContents();
  const first = await shown();
  // 25 of them: eight pages of three, and a ninth of the last one and two from the start.
  const seen = new Set(first);
  for (let i = 0; i < 8; i++) {
    await page.getByRole('button', { name: 'More examples' }).click();
    const now = await shown();
    expect(now).toHaveLength(3);
    for (const q of now) seen.add(q);
  }
  expect(seen.size).toBe(25);
  await page.getByRole('button', { name: 'More examples' }).click();
  expect(await shown()).toEqual(first);
});

test('a reply can be copied', async ({ page, context, browserName }) => {
  test.skip(browserName === 'webkit', "WebKit can't be granted clipboard access");
  await context.grantPermissions(['clipboard-read', 'clipboard-write']);
  await openChat(page);
  await page.getByRole('button', { name: 'How do I stop my sourdough being so dense?' }).click();
  const copy = page.locator('.msg.bot .meta button:not(.again)');
  await copy.click();
  await expect(copy).toHaveText('Copied');
  expect(await page.evaluate(() => navigator.clipboard.readText())).toContain('Dense sourdough is usually **underproofed**.');
});

test('a starter question gets the router line, a Markdown reply and follow-ups', async ({ page }) => {
  await openChat(page);
  await page.getByRole('button', { name: 'How do I stop my sourdough being so dense?' }).click();
  await expect(page.locator('.msg.user')).toHaveText('How do I stop my sourdough being so dense?');
  const route = page.locator('.route');
  await expect(route.locator('summary')).toHaveText('cooking package');
  await expect(route.locator('p:not(.pick)')).toBeHidden();
  await route.locator('summary').click();
  await expect(route.locator('p:not(.pick)')).toHaveText('cooking: downloaded 0.72 MB in 0.3 s. Scores cooking 0.43, parenting 0.42, chitchat 0.42; routed in 12 ms.');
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
  await openSettings(page);
  await page.getByLabel('Follow-ups').uncheck();
  await page.getByLabel('Packages').uncheck();
  await closeSettings(page);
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

test('a model that can think thinks first by default, its thoughts folded above the reply, and Think turns it off', async ({ page }, info) => {
  await openChat(page, '/', { thinks: true });
  // Offered once the model is loaded and says it can.
  await expect(page.locator('#think-l')).toBeHidden();
  // The first question, asked while the model downloads, thinks too.
  await page.locator('#input').fill('How do I stop my sourdough being so dense?');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.bot .meta')).toBeVisible();
  const thought = page.locator('.thinking');
  await expect(thought).toHaveCount(1);
  await expect(thought.locator('summary')).toHaveText(/^Thought for \d+\.\d s$/);
  await expect(thought.locator('p')).toBeHidden();
  await thought.locator('summary').click();
  await expect(thought.locator('p')).toHaveText('The user asks about dense bread. Proofing is the usual cause.');
  await openSettings(page);
  // On by default on a desktop; Auto (the model decides for each question) on a phone, which also thinks less.
  await expect(page.locator('#think')).toHaveValue(/phone/.test(info.project.name) ? 'auto' : 'on');
  await expect(page.locator('#think-tokens')).toHaveValue(/phone/.test(info.project.name) ? '512' : '3072');
  await page.locator('#think').selectOption('off');
  await closeSettings(page);
  await page.locator('#input').fill('Why does it need to rise?');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.bot .meta')).toHaveCount(2);
  await expect(thought).toHaveCount(1);
  await page.reload();
  await openSettings(page);
  await expect(page.locator('#think')).toHaveValue('off');
  // Auto: a greeting gets no thinking, a question does (the earlier turns, shown again, keep only their answers).
  await page.locator('#think').selectOption('auto');
  await closeSettings(page);
  await page.locator('#input').fill('Hi there');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.bot .meta')).toHaveCount(3);
  await expect(thought).toHaveCount(0);
  await page.locator('#input').fill('How long should the second rise take?');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.bot .meta')).toHaveCount(4);
  await expect(thought).toHaveCount(1);
});

test('a question for a document gets its reply as a file: Generating while it is written, then the file to view, save or read as text, kept with the chat', async ({ page }) => {
  // The documents before the layout schema (Markdown and forms.js's forms): `?schema=0`, and the 0.8B with packages off.
  await openChat(page, '/?schema=0');
  // Whether the reply's text ever shows before it is folded under the file (it was typed out, then hidden: the
  // user: "the text quickly shows then fades away"), looked at every frame.
  await page.evaluate(() => {
    const look = () => {
      for (const md of document.querySelectorAll('.msg.bot > .md')) if (md.textContent.trim() && md.checkVisibility()) window.textShown = true;
      requestAnimationFrame(look);
    };
    look();
  });
  await page.locator('#input').fill('Write me a cover letter for a gardener job, slowly');
  await page.locator('#input').press('Enter');
  if (await page.locator('#load').isVisible().catch(() => false)) await page.locator('#load').click().catch(() => {});
  // Nothing of the text while it is written, only that it is being generated.
  await expect(page.locator('.msg.bot .wait')).toHaveText(/Generating the Word document/);
  await expect(page.locator('.msg.bot .md')).toHaveCount(0);
  const card = page.locator('.msg.bot .file');
  await expect(card).toBeVisible({ timeout: 30000 });
  await expect(card.locator('.kind')).toHaveText('DOCX');
  await expect(card.locator('.fname')).toHaveText('cover-letter.docx');
  await expect(card.locator('.fsize')).toHaveText(/\d+ KB/);
  await expect(card.locator('a.save')).toHaveAttribute('download', 'cover-letter.docx');
  await expect(card.locator('a.save')).toHaveAttribute('href', /^blob:/);
  expect(await page.evaluate(() => window.textShown ?? false)).toBe(false);
  // The text is there, folded, and Text shows it.
  await expect(page.locator('.msg.bot .md')).toBeHidden();
  await card.locator('button.text').click();
  await expect(page.locator('.msg.bot .md')).toContainText('Dear Ms Lee');
  await expect(page.locator('.msg.bot .md table')).toContainText('Head gardener');
  // View: the document as a page in the panel, with its name and a Close of its own above it.
  await card.locator('button.view').click();
  await expect(page.locator('aside.side')).toHaveClass(/open/);
  await expect(page.locator('aside.side .side-title')).toHaveText('cover-letter.docx');
  await expect(page.frameLocator('aside.side iframe').locator('h1')).toHaveText('Cover letter');
  await page.locator('aside.side .side-bar button').click();
  await expect(page.locator('aside.side')).not.toHaveClass(/open/);
  // Opened again from the kept chats, the reply is the file again.
  await page.reload();
  await expect(page.locator('.msg.bot .file .fname')).toHaveText('cover-letter.docx');
  await expect(page.locator('.msg.bot .md')).toBeHidden();
});

test('a follow-up about a document writes it again as a file (the user: a PDF checklist, then "adjust the style … camping theme"), kept with the chat', async ({ page }) => {
  // The documents before the layout schema (Markdown and forms.js's forms): `?schema=0`, and the 0.8B with packages off.
  await openChat(page, '/?schema=0');
  await page.locator('#input').fill('Make a PDF with a packing checklist for a week of camping.');
  await page.locator('#input').press('Enter');
  if (await page.locator('#load').isVisible().catch(() => false)) await page.locator('#load').click().catch(() => {});
  await expect(page.locator('.msg.bot .file')).toHaveCount(1, { timeout: 30000 });
  await expect(page.locator('.msg.bot .meta')).toHaveCount(1);
  await page.locator('#input').fill('can you adjust the style of the document to give it kind of a camping theme');
  await page.locator('#input').press('Enter');
  // Only its look changes: the same checklist laid out again in the camping look, without the model.
  await expect(page.locator('.msg.bot .file')).toHaveCount(2, { timeout: 30000 });
  const first = await page.locator('.msg.bot .file .fname').first().textContent();
  await expect(page.locator('.msg.bot .file .fname').nth(1)).toHaveText(first);
  await expect(page.locator('.route').nth(1)).toContainText('no model needed');
  await expect(page.locator('.msg.bot .meta')).toHaveCount(2);
  // A change to what it says is written again by the model, as the document again: the reply's title says so.
  await page.locator('#input').fill('can you add a section for cooking gear');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.bot .file')).toHaveCount(3, { timeout: 30000 });
  await expect(page.locator('.msg.bot .file .fname').nth(2)).toHaveText('camp-checklist-pdf.pdf');
  // An ordinary question after it is answered as text.
  await page.locator('#input').fill('How do I keep bears away?');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.bot .meta')).toHaveCount(4);
  await expect(page.locator('.msg.bot .file')).toHaveCount(3);
  // Opened again from the kept chats, the three replies are files again.
  await page.reload();
  await expect(page.locator('.msg.bot .file .fname')).toHaveText([first, first, 'camp-checklist-pdf.pdf']);
});

test('a request for a picture gets the picture the model drew (as SVG): shown, to view, save, or save as PNG; a follow-up redraws it', async ({ page }) => {
  await openChat(page, '/');
  await page.locator('#input').fill('Draw a cat wearing a hat');
  await page.locator('#input').press('Enter');
  if (await page.locator('#load').isVisible().catch(() => false)) await page.locator('#load').click().catch(() => {});
  const card = page.locator('.msg.bot .file');
  await expect(card).toBeVisible({ timeout: 30000 });
  await expect(page.locator('.route').first()).toHaveText('A picture: the base model draws it.');
  await expect(card.locator('.kind')).toHaveText('SVG');
  await expect(card.locator('.fname')).toHaveText('cat-wearing-a-hat.svg');
  // The picture itself, drawn (an image that loaded, as wide as its card).
  const thumb = card.locator('img.thumb');
  await expect(thumb).toBeVisible();
  expect(await thumb.evaluate((img) => img.complete && img.naturalWidth > 0)).toBe(true);
  // PNG: a download of the picture drawn on a canvas.
  const download = page.waitForEvent('download');
  await card.locator('button.png').click();
  expect((await download).suggestedFilename()).toBe('cat-wearing-a-hat.png');
  // View: the picture in the side panel, as an image.
  await card.locator('button.view').click();
  await expect(page.frameLocator('aside.side iframe').locator('img')).toBeVisible();
  await page.locator('aside.side .side-bar button').click();
  // A follow-up redraws it: the worker was asked for the picture again.
  await expect(page.locator('.msg.bot .meta')).toHaveCount(1);
  await page.locator('#input').fill('make the sun blue');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.bot .file img.thumb')).toHaveCount(2, { timeout: 30000 });
  // Named as the picture it redraws, not by the follow-up's words.
  await expect(page.locator('.msg.bot .file .fname').nth(1)).toHaveText('cat-wearing-a-hat.svg');
  await expect(page.locator('.msg.bot .meta')).toHaveCount(2);
  // A reply with no SVG in it stays text.
  await page.locator('#input').fill('draw nothing');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.bot .meta')).toHaveCount(3);
  await expect(page.locator('.msg.bot').last().locator('.md')).toHaveText("I can't draw that.");
  await expect(page.locator('.msg.bot').last().locator('.nopic')).toContainText('No picture came out of this reply');
  await expect(page.locator('.msg.bot .file')).toHaveCount(2);
});

test('a request the word lists miss is judged by the model ("make me a handout"): a file, kept as one; an ordinary request stays in the chat', async ({ page }) => {
  await openChat(page, '/');
  await page.locator('#input').fill('Make me a handout for my class on the water cycle');
  await page.locator('#input').press('Enter');
  if (await page.locator('#load').isVisible().catch(() => false)) await page.locator('#load').click().catch(() => {});
  await expect(page.locator('.msg.bot .file .kind')).toHaveText('DOCX', { timeout: 30000 });
  await expect(page.locator('.msg.bot .meta')).toHaveCount(1);
  await page.locator('#input').fill('write a haiku about autumn');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.bot .meta')).toHaveCount(2);
  await expect(page.locator('.msg.bot .file')).toHaveCount(1);
  // Reopened, the judged reply is a file again (the lists alone would say it isn't).
  await page.reload();
  await expect(page.locator('.msg.bot .file .kind')).toHaveText('DOCX');
  await expect(page.locator('.msg.bot .file')).toHaveCount(1);
});

test('a reply in the layout schema (schema.js) becomes its laid-out PDF and its own slides: tiles, a coloured table, inline styles, a link', async ({ page }) => {
  await openChat(page, '/');
  await page.locator('#input').fill('Make an operations review report as a PDF');
  await page.locator('#input').press('Enter');
  if (await page.locator('#load').isVisible().catch(() => false)) await page.locator('#load').click().catch(() => {});
  const card = page.locator('.msg.bot .file');
  await expect(card).toBeVisible({ timeout: 30000 });
  await expect(card.locator('.kind')).toHaveText('PDF');
  await expect(card.locator('.fname')).toHaveText('halcyon-q3-review.pdf');
  const pdf = await card.locator('a.save').evaluate(async (a) => new TextDecoder('latin1').decode(new Uint8Array(await (await fetch(a.href)).arrayBuffer())));
  expect(pdf).toContain('(A$4.56M) Tj');
  expect(pdf).toContain('/Subtype /Link');
  expect(pdf).toContain('/F2 ');
  // Text shows its words, not the schema's header and ::: lines.
  await card.locator('button.text').click();
  await expect(page.locator('.msg.bot .md').first()).toBeVisible();
  await expect(page.locator('.msg.bot .md').first()).toContainText('Revenue reached');
  await expect(page.locator('.msg.bot .md').first()).not.toContainText(':::');
  await expect(page.locator('.msg.bot .md').first()).not.toContainText('look: modern');
  await card.locator('button.text').click();
  await page.locator('#input').fill('Make the operations review as slides');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.bot .file')).toHaveCount(2, { timeout: 30000 });
  await expect(page.locator('.msg.bot .file .kind').nth(1)).toHaveText('PPTX');
  // A follow-up the lists don't take for one, answered in the schema all the same: the deck again as a file, not the
  // schema's text (the user's "its kind of light on information", 2026-11-07), and so when the chat is opened again.
  await page.locator('#input').fill('the operations review, once more please');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.bot .file')).toHaveCount(3, { timeout: 30000 });
  await expect(page.locator('.msg.bot .file .kind').nth(2)).toHaveText('PPTX');
  await page.reload();
  await expect(page.locator('.msg.bot .file')).toHaveCount(3, { timeout: 30000 });
});

test('documents are asked for in the layout schema by default (forms too), the page lays the reply out; ?schema=0 goes back to the forms, ?schema=1 on again', async ({ page }) => {
  const pdfOf = (card) => card.locator('a.save').evaluate(async (a) => new TextDecoder('latin1').decode(new Uint8Array(await (await fetch(a.href)).arrayBuffer())));
  await openChat(page, '/');
  await page.locator('#input').fill('Create me some wedding invitations for Jayden & Conchita');
  await page.locator('#input').press('Enter');
  if (await page.locator('#load').isVisible().catch(() => false)) await page.locator('#load').click().catch(() => {});
  const card = page.locator('.msg.bot .file').first();
  await expect(card).toBeVisible({ timeout: 30000 });
  // Written in the schema (the stand-in only does so when asked to), not as the invitation's form.
  await expect(card.locator('.fname')).toHaveText('halcyon-q3-review.pdf');
  const pdf = await pdfOf(card);
  expect(pdf).toContain('(A$4.56M) Tj');
  expect(pdf).toContain('/MediaBox [0 0 595.28 841.89]');
  // Kept for this browser until turned off.
  await page.goto('/?schema=0');
  await page.getByRole('button', { name: 'New chat' }).click().catch(() => {});
  await page.locator('#input').fill('Create me some wedding invitations for Jayden & Conchita');
  await page.locator('#input').press('Enter');
  const form = page.locator('.msg.bot .file').last();
  await expect(form.locator('.fname')).toHaveText('jayden-conchita-wedding-invitation.pdf', { timeout: 30000 });
  // Off until turned on again.
  await page.goto('/');
  await page.getByRole('button', { name: 'New chat' }).click().catch(() => {});
  await page.locator('#input').fill('Create me some wedding invitations for Jayden & Conchita');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.bot .file').last().locator('.fname')).toHaveText('jayden-conchita-wedding-invitation.pdf', { timeout: 30000 });
  await page.goto('/?schema=1');
  await page.getByRole('button', { name: 'New chat' }).click().catch(() => {});
  await page.locator('#input').fill('Create me some wedding invitations for Jayden & Conchita');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.bot .file').last().locator('.fname')).toHaveText('halcyon-q3-review.pdf', { timeout: 30000 });
});

test('the 0.8B with packages off asks for its documents as before the schema (without its documents package it writes the schema badly); a document the model chooses is asked for in the schema', async ({ page }) => {
  await page.addInitScript(() => {
    window.asks_ = [];
    const send = Worker.prototype.postMessage;
    Worker.prototype.postMessage = function (m, ...rest) { if (m?.type === 'ask') window.asks_.push({ schema: !!m.document?.schema, form: m.document?.form ?? null, decide: m.decide ?? null }); return send.call(this, m, ...rest); };
  });
  await openChat(page, '/');
  // A message the lists don't take for a document: should the model choose one, it is asked for in the schema, its
  // kind from the request's words (none here).
  await page.locator('#input').fill('How long should the second rise take?');
  await page.locator('#input').press('Enter');
  if (await page.locator('#load').isVisible().catch(() => false)) await page.locator('#load').click().catch(() => {});
  await expect(page.locator('.msg.bot .meta')).toHaveCount(1, { timeout: 30000 });
  let asks = await page.evaluate(() => window.asks_);
  expect(asks[0].decide).toMatchObject({ schema: true, kindWord: null });
  // Packages off on the 0.8B: the invitation's form, not the schema.
  await page.evaluate(() => { document.getElementById('packages').checked = false; });
  await page.getByRole('button', { name: 'New chat' }).click().catch(() => {});
  await page.locator('#input').fill('Create me some wedding invitations for Jayden & Conchita');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.bot .file').last().locator('.fname')).toHaveText('jayden-conchita-wedding-invitation.pdf', { timeout: 30000 });
  asks = await page.evaluate(() => window.asks_);
  expect(asks.at(-1)).toMatchObject({ schema: false, form: 'invitation' });
  // On again: the schema.
  await page.evaluate(() => { document.getElementById('packages').checked = true; });
  await page.getByRole('button', { name: 'New chat' }).click().catch(() => {});
  await page.locator('#input').fill('Create me some wedding invitations for Jayden & Conchita');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.bot .file').last().locator('.fname')).toHaveText('halcyon-q3-review.pdf', { timeout: 30000 });
  asks = await page.evaluate(() => window.asks_);
  expect(asks.at(-1)).toMatchObject({ schema: true, form: null });
});

test('a document in the schema is written by the documents package, and a change to its words is asked of it as a new request that keeps the look the page gave it', async ({ page }) => {
  await page.addInitScript(() => {
    window.asks_ = [];
    const send = Worker.prototype.postMessage;
    Worker.prototype.postMessage = function (m, ...rest) { if (m?.type === 'ask') window.asks_.push({ revise: !!m.document?.revise, asks: m.document?.asks ?? null }); return send.call(this, m, ...rest); };
  });
  await openChat(page, '/');
  await page.locator('#input').fill('Make an operations review report as a PDF');
  await page.locator('#input').press('Enter');
  if (await page.locator('#load').isVisible().catch(() => false)) await page.locator('#load').click().catch(() => {});
  await expect(page.locator('.msg.bot .file')).toHaveCount(1, { timeout: 30000 });
  await expect(page.locator('.route').first()).toContainText('documents package');
  // A look of its own: laid out again by the page, no model.
  await page.locator('#input').fill('make it elegant');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.bot .file')).toHaveCount(2, { timeout: 30000 });
  await expect(page.locator('.route').nth(1)).toContainText('no model needed');
  // A change to its words: a new request of what was asked, the reply (in the stand-in, "look: party") in the look it
  // had ("look: modern"; the page's own restyle stays the page's).
  await page.locator('#input').fill('add a section about staffing');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.bot .file')).toHaveCount(3, { timeout: 30000 });
  await expect(page.locator('.route').nth(2)).toContainText('documents package');
  const asks = await page.evaluate(() => window.asks_);
  expect(asks.at(-1)).toEqual({ revise: true, asks: ['Make an operations review report as a PDF', 'make it elegant', 'add a section about staffing'] });
  const kept = await page.evaluate(() => { const id = JSON.parse(localStorage.getItem('chat-open')); return JSON.parse(localStorage.getItem(`chat-${id}`)).chat; });
  expect(front(kept[5])).toMatch(/look: modern/);
  expect(front(kept[5])).not.toMatch(/look: party/);
});

test('a model alone whose base.json entry says "schema": false (the 2B, which copied the note\'s slots) asks for its documents as before the schema', async ({ page }) => {
  await page.addInitScript(() => {
    window.asks_ = [];
    const send = Worker.prototype.postMessage;
    Worker.prototype.postMessage = function (m, ...rest) { if (m?.type === 'ask') window.asks_.push({ schema: !!m.document?.schema, form: m.document?.form ?? null, decide: m.decide ?? null }); return send.call(this, m, ...rest); };
  });
  await openChat(page, '/', { base: { packages: false, schema: false } });
  await page.locator('#input').fill('Create me some wedding invitations for Jayden & Conchita');
  await page.locator('#input').press('Enter');
  if (await page.locator('#load').isVisible().catch(() => false)) await page.locator('#load').click().catch(() => {});
  await expect(page.locator('.msg.bot .file').last().locator('.fname')).toHaveText('jayden-conchita-wedding-invitation.pdf', { timeout: 30000 });
  const asks = await page.evaluate(() => window.asks_);
  expect(asks.at(-1)).toMatchObject({ schema: false, form: 'invitation' });
});

test('a model answering alone in the schema sends what was asked with a change to a document, for a documents package of its own (the 2B\'s)', async ({ page }) => {
  await page.addInitScript(() => {
    window.asks_ = [];
    const send = Worker.prototype.postMessage;
    Worker.prototype.postMessage = function (m, ...rest) { if (m?.type === 'ask') window.asks_.push({ schema: !!m.document?.schema, revise: !!m.document?.revise, asks: m.document?.asks ?? null }); return send.call(this, m, ...rest); };
  });
  await openChat(page, '/', { base: { packages: false } });
  await page.locator('#input').fill('Make an operations review report as a PDF');
  await page.locator('#input').press('Enter');
  if (await page.locator('#load').isVisible().catch(() => false)) await page.locator('#load').click().catch(() => {});
  await expect(page.locator('.msg.bot .file')).toHaveCount(1, { timeout: 30000 });
  await page.locator('#input').fill('add a section about staffing');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.bot .file')).toHaveCount(2, { timeout: 30000 });
  const asks = await page.evaluate(() => window.asks_);
  expect(asks.at(-1)).toEqual({ schema: true, revise: true, asks: ['Make an operations review report as a PDF', 'add a section about staffing'] });
});

test('a change to a document is written without thinking first, on a model answering alone too (the 4B thought 178 s to add a name)', async ({ page }) => {
  // What the page asks the worker, kept to look at.
  await page.addInitScript(() => {
    window.asks_ = [];
    const send = Worker.prototype.postMessage;
    Worker.prototype.postMessage = function (m, ...rest) { if (m?.type === 'ask') window.asks_.push({ thinking: m.thinking, revise: !!m.document?.revise, cap: m.thinkTokens }); return send.call(this, m, ...rest); };
  });
  // (Think is on by default on a desktop, Auto on a phone: both think first for a new document.)
  await openChat(page, '/?schema=1', { thinks: true, base: { packages: false } });
  await page.locator('#input').fill('Make an operations review report as a PDF');
  await page.locator('#input').press('Enter');
  if (await page.locator('#load').isVisible().catch(() => false)) await page.locator('#load').click().catch(() => {});
  await expect(page.locator('.msg.bot .file')).toHaveCount(1, { timeout: 30000 });
  await page.locator('#input').fill('add a line saying all figures are in Australian dollars');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.bot .file')).toHaveCount(2, { timeout: 30000 });
  // (The stand-in writes the same document again: the page says the change didn't come.)
  await expect(page.locator('.msg.bot').nth(1).locator('.nochange')).toHaveText(/came back unchanged/);
  await expect(page.locator('.msg.bot').first().locator('.nochange')).toHaveCount(0);
  const asks = await page.evaluate(() => window.asks_);
  expect(asks[0].thinking).not.toBe(false);
  // A document thinks 1,024 tokens at most (the 4B's ran to the 3,072 cap for every design).
  expect(asks[0].cap).toBeLessThanOrEqual(1024);
  expect(asks.at(-1)).toMatchObject({ thinking: false, revise: true });
});

test('"undo that" takes a document back to how it was before the last change, laid out by the page', async ({ page }) => {
  await openChat(page, '/?schema=1');
  const pdfOf = (k) => page.locator('.msg.bot .file a.save').nth(k).evaluate(async (a) => new TextDecoder('latin1').decode(new Uint8Array(await (await fetch(a.href)).arrayBuffer())));
  await page.locator('#input').fill('Make an operations review report as a PDF');
  await page.locator('#input').press('Enter');
  if (await page.locator('#load').isVisible().catch(() => false)) await page.locator('#load').click().catch(() => {});
  await expect(page.locator('.msg.bot .file')).toHaveCount(1, { timeout: 30000 });
  await page.locator('#input').fill('make it green');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.bot .file')).toHaveCount(2, { timeout: 30000 });
  await page.locator('#input').fill('undo that');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.bot .file')).toHaveCount(3, { timeout: 30000 });
  const [first, green, undone] = [await pdfOf(0), await pdfOf(1), await pdfOf(2)];
  expect(green).not.toBe(first);
  expect(undone).toBe(first);
  await expect(page.locator('.msg.bot').nth(2).locator('.meta')).toContainText('Laid out again');
});

test('a document with a form (forms.js): the page asks for the form, and the reply\'s header is laid out as one, named from its fields', async ({ page }) => {
  // The documents before the layout schema (Markdown and forms.js's forms): `?schema=0`, and the 0.8B with packages off.
  await openChat(page, '/?schema=0');
  await page.locator('#input').fill('Create me some wedding invitations for Jayden & Conchita');
  await page.locator('#input').press('Enter');
  if (await page.locator('#load').isVisible().catch(() => false)) await page.locator('#load').click().catch(() => {});
  const card = page.locator('.msg.bot .file');
  await expect(card).toBeVisible({ timeout: 30000 });
  await expect(card.locator('.kind')).toHaveText('PDF');
  await expect(card.locator('.fname')).toHaveText('jayden-conchita-wedding-invitation.pdf');
  // An A5 card: the invitation's own layout.
  const head = await card.locator('a.save').evaluate(async (a) => new TextDecoder('latin1').decode(new Uint8Array(await (await fetch(a.href)).arrayBuffer())));
  expect(head).toContain('/MediaBox [0 0 419.53 595.28]');
  expect(head).toContain('(Jayden & Conchita) Tj');
  // A change to its look only is laid out again from the reply before, without the model (the user's "move the heart
  // to the bottom" had the 0.8B think 43 s and write its text twice).
  await page.locator('#input').fill('Can you move the heart to the bottom');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.bot .file')).toHaveCount(2);
  await expect(page.locator('.route').last()).toContainText('no model needed');
  await expect(page.locator('.msg.bot .meta').last()).toContainText('Laid out again');
  const moved = await page.locator('.msg.bot .file a.save').last().evaluate(async (a) => new TextDecoder('latin1').decode(new Uint8Array(await (await fetch(a.href)).arrayBuffer())));
  expect(moved).toContain('(Jayden & Conchita) Tj');
  expect(moved).not.toEqual(head);
});

test('a model that can\'t think has no Think switch', async ({ page }) => {
  await openChat(page);
  await page.locator('#input').fill('Hello');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.bot .meta')).toBeVisible();
  await openSettings(page);
  await expect(page.locator('#think-l')).toBeHidden();
});

test('the context starts at 16K (8K on phones), can be changed once loaded, and is remembered', async ({ page }, info) => {
  await openChat(page);
  const ctx = page.locator('#context');
  const start = info.project.name === 'desktop' ? '16384' : '8192';
  await expect(ctx).toHaveValue(start);
  await page.locator('#input').fill('Hello');
  await page.locator('#input').press('Enter');
  await expect(page.locator('#model-text')).toContainText(`Context ${start} tokens`);
  await expect(page.locator('.msg.bot .meta')).toBeVisible();
  await openSettings(page);
  await ctx.selectOption('32768');
  await expect(page.locator('#model-text')).toContainText('Context 32768 tokens');
  await page.reload();
  await expect(ctx).toHaveValue('32768');
});

test('New chat clears the conversation', async ({ page }) => {
  await openChat(page);
  await page.locator('#input').fill('Hello');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.bot .meta')).toBeVisible();
  await page.getByRole('button', { name: 'New chat' }).click();
  await expect(page.locator('.msg')).toHaveCount(0);
  await expect(page.locator('.try button')).toHaveCount(3);
  await expect(page.locator('header .lede')).toBeVisible();
  await page.reload();
  await expect(page.locator('.msg')).toHaveCount(0);
});

test('the conversation is still there after a reload, and goes on from where it was', async ({ page }) => {
  await openChat(page);
  await page.locator('#input').fill('How do I stop my sourdough being so dense?');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.bot .meta')).toBeVisible();
  await page.reload();
  await expect(page.locator('.msg.user')).toHaveText('How do I stop my sourdough being so dense?');
  await expect(page.locator('.route')).toHaveText('cooking package');
  await expect(page.locator('.msg.bot strong')).toHaveText('underproofed');
  await expect(page.locator('.empty')).toHaveCount(0);
  await expect(page.locator('header .lede')).toBeHidden();
  await page.locator('#input').fill('Do you remember?');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.user')).toHaveCount(2);
  await expect(page.locator('.msg.bot').last().locator('.meta')).toBeVisible();
});

test('chats are kept: New chat starts another, and Chats opens or deletes them', async ({ page }) => {
  await openChat(page);
  const ask = async (q) => {
    const n = await page.locator('.msg.user').count();
    await page.locator('#input').fill(q);
    await page.locator('#input').press('Enter');
    await expect(page.locator('.msg.bot .meta')).toHaveCount(n + 1);
  };
  await ask('How do I stop my sourdough being so dense?');
  await page.locator('#new').click();
  await ask('Hello');
  await expect(page.locator('#chats-b')).toHaveText('Chats (2)');
  await page.locator('#chats-b').click();
  await expect(page.locator('#chats')).toBeVisible();
  const items = page.locator('#chats .item');
  await expect(items.locator('.open .t')).toHaveText(['Hello', 'How do I stop my sourdough being so dense?']);
  await expect(items.first()).toHaveClass(/current/);
  await items.nth(1).locator('.open').click();
  await expect(page.locator('.msg.user')).toHaveText('How do I stop my sourdough being so dense?');
  await expect(page.locator('.route')).toHaveText('cooking package');
  // It goes on from there, and stays the one open after a reload.
  await ask('Do you remember?');
  await expect(page.locator('.msg.user')).toHaveCount(2);
  await page.reload();
  await expect(page.locator('.msg.user')).toHaveCount(2);
  await page.locator('#chats-b').click();
  await expect(items.locator('.open .t')).toHaveText(['How do I stop my sourdough being so dense?', 'Hello']);
  await items.first().getByRole('button', { name: /Delete/ }).click();
  await expect(page.locator('.msg')).toHaveCount(0);
  await expect(page.locator('.try button')).toHaveCount(3);
  await expect(items.locator('.open .t')).toHaveText(['Hello']);
});

test('the chats list fits a phone: long titles wrap instead of scrolling sideways', async ({ page }) => {
  await openChat(page);
  await page.locator('#input').fill('Write a short thank-you note to my neighbour for watering my plants while I was away for the whole summer.');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.bot .meta')).toHaveCount(1);
  await page.locator('#chats-b').click();
  const wide = await page.evaluate(() => [...document.querySelectorAll('#chats, #chats *')].filter((e) => e.scrollWidth > e.clientWidth + 1).map((e) => e.className || e.tagName));
  expect(wide).toEqual([]);
  const box = await page.locator('#chats').boundingBox();
  expect(box.x).toBeGreaterThanOrEqual(0);
  expect(box.x + box.width).toBeLessThanOrEqual(page.viewportSize().width);
});

test('each reply says how full the context is', async ({ page }) => {
  await openChat(page);
  await page.locator('#input').fill('How do I stop my sourdough being so dense?');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.bot .meta')).toContainText(/context \d+% full/);
  await page.locator('#input').fill('Give me a long answer about sourdough.');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.bot .meta')).toHaveCount(2);
  const shown = (t) => Number(t.match(/context (\d+)% full/)[1]);
  const [first, second] = (await page.locator('.msg.bot .meta').allTextContents()).map(shown);
  expect(second).toBeGreaterThan(first);
  expect(second).toBeLessThanOrEqual(100);
});

test('the first question shows the model downloading in its reply', async ({ page }) => {
  await openChat(page);
  // Everything the reply's label and figures and the status row said, as they changed (the download takes 300 ms).
  await page.evaluate(() => {
    window.said_ = new Set();
    const note = () => {
      for (const el of document.querySelectorAll('.msg.bot .wait, .msg.bot .dl .n, #model-text')) window.said_.add(`${el.className || el.id}: ${el.textContent}`);
      if (document.querySelector('.msg.bot .dl .meter')) window.said_.add('meter');
    };
    new MutationObserver(note).observe(document.body, { childList: true, characterData: true, subtree: true });
  });
  await page.locator('#input').fill('Hello');
  await page.locator('#input').press('Enter');
  const reply = page.locator('.msg.bot');
  await expect(reply.locator('.meta')).toBeVisible();
  await expect(reply.locator('.meter')).toHaveCount(0);
  const said = await page.evaluate(() => [...window.said_]);
  expect(said).toContain('wait: Downloading the model first ');
  expect(said).toContain('meter');
  expect(said.some((s) => /^n num: \d+(\.\d)? of 226 MB/.test(s) && !s.startsWith('n num: 0 '))).toBe(true);
  expect(said.some((s) => /^model-text: Downloading: \d+(\.\d)? of 226 MB/.test(s))).toBe(true);
});

test('the download meters fill in whole blocks however the pieces come, and never back', async ({ page }) => {
  await openChat(page);
  // Each frame: how wide the status row's meter and the reply's are drawn, in px of the room inside the frame.
  await page.evaluate(() => {
    window.fills_ = [];
    const fill = (el) => (el && !el.closest('[hidden]') ? [el.firstElementChild.getBoundingClientRect().width, el.clientWidth - 2] : null);
    const f = () => {
      window.fills_.push([fill(document.getElementById('meter')), fill(document.querySelector('.msg.bot .dl .meter'))]);
      requestAnimationFrame(f);
    };
    requestAnimationFrame(f);
  });
  await page.locator('#input').fill('Hello');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.bot .meta')).toBeVisible();
  const frames = await page.evaluate(() => window.fills_);
  for (const k of [0, 1]) {
    const shown = frames.map((f) => f[k]).filter((x) => x !== null);
    // The first half comes in 40 pieces, then a pause, then the rest: from its first move until the model is ready,
    // the fill is drawn in whole blocks (5 px, 2 px apart: meter.js's BLOCK and GAP), a block at a time or more,
    // never a sliver and never back (a width transition restarted at every piece stood still until the pieces
    // stopped; gliding sub-pixel widths grew the last block from a sliver).
    const rising = shown.slice(shown.findIndex(([w]) => w > 0));
    expect(rising.length, `meter ${k}: frames it was shown`).toBeGreaterThan(5);
    expect(Math.max(...rising.map(([w, room]) => w / room)), `meter ${k}: how far it got`).toBeGreaterThan(0.3);
    const back = rising.filter(([w], i) => i > 0 && w < rising[i - 1][0]).length;
    expect(back, `meter ${k}: frames it went back`).toBe(0);
    const slivers = rising.filter(([w, room]) => w < room - 0.5 && Math.abs((w + 2) % 7) > 0.5 && Math.abs((w + 2) % 7 - 7) > 0.5).length;
    expect(slivers, `meter ${k}: frames drawn with a part of a block`).toBe(0);
    expect(new Set(rising.map(([w]) => Math.round(w))).size, `meter ${k}: block counts it showed`).toBeGreaterThan(3);
  }
});

test('a model kept by the browser loads from it, and says so', async ({ page }) => {
  await page.addInitScript(() => {
    window.texts_ = [];
    addEventListener('DOMContentLoaded', () => {
      const t = document.getElementById('model-text');
      new MutationObserver(() => window.texts_.push(t.textContent)).observe(t, { childList: true, characterData: true, subtree: true });
    });
  });
  await openChat(page, '/', { base: { cached: true } });
  await expect(page.locator('#model-text')).toContainText('ready on the CPU');
  const texts = await page.evaluate(() => window.texts_);
  expect(texts.some((t) => t.startsWith('Loading from this device: '))).toBe(true);
  expect(texts.some((t) => /download/i.test(t))).toBe(false);
});

test('a model the packages aren\'t for answers alone: no router line or packages row, and the page is drawn that way from the start next time', async ({ page }) => {
  await openChat(page, '/', { base: { packages: false } });
  await expect(page.locator('header .lede')).toContainText('every word of every reply is worked out here');
  await expect(page.locator('.status .packs .label')).toBeHidden();
  await expect(page.locator('#privacy')).toHaveText('Nothing you type leaves your device: the model answers here, on its own.');
  await page.locator('#input').fill('Hello');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.bot .meta')).toBeVisible();
  await expect(page.locator('.route')).toBeHidden();
  await page.getByRole('button', { name: 'New chat' }).click();
  // Opened again: drawn without packages before the worker says so, so nothing moves when it does.
  await page.addInitScript(() => {
    window.shifts_ = 0;
    new PerformanceObserver((l) => l.getEntries().forEach((e) => (window.shifts_ += e.value))).observe({ type: 'layout-shift', buffered: true });
  });
  await page.reload();
  await expect(page.locator('html')).toHaveAttribute('data-alone', '');
  // Once the worker has said what the model is (and the page has drawn it).
  await expect(page.locator('#model-text')).toContainText('226 MB to download once');
  await page.waitForTimeout(200);
  expect(await page.evaluate(() => window.shifts_)).toBeLessThan(0.01);
});

test('a model answering alone (the 2B, the 4B) chooses the kind of document and its form for a message the lists don\'t make a file', async ({ page }) => {
  await openChat(page, '/', { base: { packages: false } });
  // No verb the lists know, so the 0.8B's page wouldn't ask: the model says it is a card.
  await page.locator('#input').fill("card to say thanks to my kid's teacher");
  await page.locator('#input').press('Enter');
  if (await page.locator('#load').isVisible().catch(() => false)) await page.locator('#load').click().catch(() => {});
  const card = page.locator('.msg.bot .file');
  await expect(card).toBeVisible({ timeout: 30000 });
  await expect(card.locator('.kind')).toHaveText('PDF');
  // A card's layout: A5.
  const bytes = await card.locator('a.save').evaluate(async (a) => new TextDecoder('latin1').decode(new Uint8Array(await (await fetch(a.href)).arrayBuffer())));
  expect(bytes).toContain('/MediaBox [0 0 419.53 595.28]');
  // Reopened, the chosen form is kept.
  await page.reload();
  await expect(page.locator('.msg.bot .file .kind')).toHaveText('PDF');
});

test('another of the site\'s models can be chosen in the Model row, and the page starts again with it (a phone is warned, and can\'t choose the biggest)', async ({ page, isMobile }) => {
  // The 2B twice: its full file, and a smaller one for phones (`phones`), which a phone lists in its place.
  const others = [{ model: 'Qwen/Qwen3.5-2B', path: 'models/two.bin', bytes: 1068059336, packages: false }, { model: 'Qwen/Qwen3.5-2B', path: 'models/two-phone.bin', bytes: 970599332, packages: false, phones: true, note: 'English and code' }, { model: 'Qwen/Qwen3.5-4B', path: 'models/four.bin', bytes: 2378468152, packages: false }];
  const two = isMobile ? 'models/two-phone.bin' : 'models/two.bin', twoMb = isMobile ? '971' : '1068';
  await openChat(page, '/', { base: { others } });
  // The menu is in the Model row, in front of its text.
  const sel = page.locator('#model');
  await expect(sel).toBeVisible();
  if (isMobile) {
    // (No sizes on a phone: the menu is narrow, and its text 16 px.)
    await expect(sel.locator('option')).toHaveText(['SmolLM2-360M-Instruct', 'Qwen3.5-2B (no packages, English and code, may crash this phone)', 'Qwen3.5-4B (no packages, needs a desktop)']);
    await expect(sel.locator('option').nth(2)).toHaveJSProperty('disabled', true);
    // Declining the warning leaves the site's model; accepting it starts the page again with the choice.
    page.once('dialog', (d) => d.dismiss());
    await sel.selectOption(two);
    await expect(sel).toHaveValue('');
    page.once('dialog', (d) => d.accept());
  } else {
    await expect(sel.locator('option')).toHaveText(['SmolLM2-360M-Instruct (226 MB)', 'Qwen3.5-2B (1068 MB, no packages)', 'Qwen3.5-4B (2378 MB, no packages)']);
  }
  await expect(sel).toHaveValue('');
  // The row's text needn't repeat the name the menu shows.
  await expect(page.locator('#model-text')).toHaveText(/^226 MB to download/);
  await sel.selectOption(two);
  await page.waitForLoadState('load');
  await expect(page.locator('#model-text')).toHaveText(new RegExp(`^${twoMb} MB to download`));
  await expect(page.locator('#model')).toHaveValue(two);
  // Its packages aren't for it: it answers alone.
  await expect(page.locator('#packages-l')).toBeHidden();
  await expect(page.locator('.kicker')).toHaveText('2B parameters \u00b7 in your browser');
  await page.locator('#model').selectOption('');
  await page.waitForLoadState('load');
  await expect(page.locator('#model-text')).toHaveText(/^226 MB to download/);
});

test('the settings are in a dialog over the page: Settings opens it, and Close, Escape or a click outside closes it', async ({ page }) => {
  await openChat(page);
  await expect(page.getByLabel('Follow-ups')).toBeHidden();
  await expect(page.locator('#new')).toBeVisible();
  await page.locator('#settings').click();
  await expect(page.locator('#settings')).toHaveAttribute('aria-expanded', 'true');
  await expect(page.getByLabel('Follow-ups')).toBeVisible();
  await expect(page.locator('#settings-box h3')).toHaveText(['Answers', 'Abilities', 'Checking code', 'Speed and memory']);
  await page.locator('#settings-x').click();
  await expect(page.locator('#settings-box')).toBeHidden();
  await expect(page.locator('#settings')).toHaveAttribute('aria-expanded', 'false');
  await page.locator('#settings').click();
  await page.keyboard.press('Escape');
  await expect(page.locator('#settings-box')).toBeHidden();
  await page.locator('#settings').click();
  await page.mouse.click(4, 4);
  await expect(page.locator('#settings-box')).toBeHidden();
});

test('a question goes to the top of the window and nothing on screen moves while the reply is written', async ({ page }) => {
  await openChat(page);
  // Where the question and the question box are on every frame, from asking to the end of the reply (the model
  // downloading, the router's answer and the status rows changing all happen in that time).
  await page.evaluate(() => {
    window.frames_ = [];
    const f = () => {
      const q = document.querySelector('.msg.user');
      if (q) window.frames_.push([q.getBoundingClientRect().top, document.getElementById('form').getBoundingClientRect().top]);
      requestAnimationFrame(f);
    };
    requestAnimationFrame(f);
  });
  await page.locator('#input').fill('Give me a long answer about sourdough.');
  await page.locator('#input').press('Enter');
  const reply = page.locator('.msg.bot');
  await expect(reply.locator('.meta')).toContainText('31 tokens');
  const frames = await page.evaluate(() => window.frames_);
  const at = frames.findIndex(([q]) => Math.abs(q - 12) < 1);
  expect(at).toBeGreaterThanOrEqual(0);
  const still = frames.slice(at);
  expect(still.length).toBeGreaterThan(20);
  for (const [q, form] of still) {
    expect(Math.abs(q - still[0][0])).toBeLessThan(0.5);
    expect(Math.abs(form - still[0][1])).toBeLessThan(0.5);
  }
  // The reply ran on below the question box: its button goes down to the end.
  const jump = page.locator('#jump');
  await expect(jump).toBeVisible();
  await jump.click();
  await expect(jump).toBeHidden();
  await expect.poll(() => reply.locator('.meta').evaluate((m) => m.getBoundingClientRect().bottom < document.getElementById('form').getBoundingClientRect().top)).toBe(true);
});

test('a compacted conversation shows its summary above the question, and sends it with the next one', async ({ page }) => {
  await openChat(page);
  await openSettings(page);
  await page.getByLabel('Follow-ups').uncheck();
  await closeSettings(page);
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

test('a chat reopened after a reload starts cleanly and goes on', async ({ page }) => {
  const errors = [];
  // WebKit reports a ResizeObserver that couldn't deliver everything in one frame as an error; it is harmless.
  page.on('pageerror', (e) => /ResizeObserver loop/.test(e.message) || errors.push(e.message));
  await openChat(page);
  await page.locator('#input').fill('How do I stop my sourdough being so dense?');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.bot .meta')).toHaveCount(1);
  await page.reload();
  await expect(page.locator('.msg.user')).toHaveCount(1);
  await page.locator('#input').fill('Give me a long answer about sourdough.');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.bot .meta')).toHaveCount(2);
  await page.locator('#new').click();
  await page.locator('#more').click();
  expect(errors).toEqual([]);
});

test('slow replies on the CPU bring a suggestion to try the GPU, once', async ({ page }) => {
  await page.addInitScript(() => Object.defineProperty(navigator, 'gpu', { value: {}, configurable: true }));
  await openChat(page);
  await page.evaluate(() => localStorage.setItem('chat-gpu', 'off'));
  for (const [i, q] of ['Tell me slowly about sourdough.', 'And slowly about rye?'].entries()) {
    await page.locator('#input').fill(q);
    await page.locator('#input').press('Enter');
    await expect(page.locator('.msg.bot > .meta')).toHaveCount(i + 1, { timeout: 15000 });
    await expect(page.locator('#send')).toBeVisible();
  }
  const tip = page.locator('.meta .slow');
  await expect(tip).toHaveCount(1);
  await expect(tip).toContainText('Slow on the CPU');
  await tip.getByRole('button', { name: 'Use the GPU' }).click();
  await expect(tip).toHaveCount(0);
  await expect(page.locator('#gpu')).toBeChecked();
});

test('phones start at an 8K context, desktops at 16K', async ({ page }, info) => {
  await openChat(page);
  await expect(page.locator('#context')).toHaveValue(info.project.name === 'desktop' ? '16384' : '8192');
});

test.describe('voice mode', () => {
  // What the voice said, without any "Hmm," it said to cover a wait.
  const said = (page) => page.evaluate((f) => window.__spoken.filter((t) => !new RegExp(f).test(t)), FILLER.source);

  test('a spoken question is asked, and its reply said a sentence at a time', async ({ page }) => {
    await fakeVoice(page);
    await openChat(page);
    const state = page.locator('#voice-state');
    // It greets first, and the greeting isn't part of the conversation.
    expect(await startTalk(page)).toMatch(/\?|ears\.$/);
    await expect(page.locator('.msg')).toHaveCount(0);
    await expect(state).toHaveText('Listening');
    await expect(page.locator('#talk')).toHaveAttribute('aria-pressed', 'true');
    await willHear(page, 'How do I stop my sourdough being so dense?');
    await speak(page);
    await expect(page.locator('.msg.user')).toHaveText('How do I stop my sourdough being so dense?');
    await expect(page.locator('.msg.bot .meta')).toBeVisible();
    await expect(state).toHaveText('Listening');
    // Said without its Markdown, and no follow-up questions in voice mode.
    expect(await said(page)).toEqual(['Dense sourdough is usually underproofed.', 'Let it rise longer, somewhere warm.', 'Feed your starter the day before.']);
    await expect(page.locator('.followups')).toHaveCount(0);
    // The talk screen showed it all over the chat, without labelling whose turn it is, and End closes it.
    const screen = page.locator('#talk-screen');
    await expect(screen).toBeVisible();
    await expect(screen.locator('.talk-captions .you')).toHaveText('How do I stop my sourdough being so dense?');
    await expect(screen.locator('.talk-captions .bot')).toHaveText('Feed your starter the day before.');
    await expect(screen).toHaveAttribute('data-state', 'listening');
    await expect(screen.locator('#talk-state')).toHaveText('');
    await expect(screen.locator('#talk-sr')).toHaveText('Listening');
    await page.locator('#talk-end').click();
    await expect(screen).toBeHidden();
    await expect(state).toBeHidden();
    await expect(page.locator('#talk')).toHaveAttribute('aria-pressed', 'false');
  });

  test('a spoken reply ends after three sentences', async ({ page }) => {
    await fakeVoice(page, { speakMs: 100 });
    await openChat(page);
    await startTalk(page);
    await expect(page.locator('#voice-state')).toHaveText('Listening');
    await willHear(page, 'Give me a long answer about sourdough.');
    await speak(page);
    const reply = page.locator('.msg.bot');
    await expect(reply.locator('.meta')).toBeVisible();
    await expect(reply.locator('.md')).toHaveText(/^Paragraph 1: .*Paragraph 3: keep the dough warm and give it time to rise\.$/s);
    await expect.poll(async () => (await said(page)).length).toBe(3);
  });

  test('a pause after words that go on waits for the rest of the question', async ({ page }) => {
    await fakeVoice(page, { speakMs: 100 });
    await openChat(page);
    await startTalk(page);
    await willHear(page, 'So I was wondering about sourdough and');
    // 0.8 s of quiet in the middle: longer than a finished sentence waits, shorter than one left on "and" does.
    await page.evaluate(() => new BroadcastChannel('fake-voice').postMessage({ chances: [...Array(5).fill(0.01), ...Array(20).fill(0.95), ...Array(25).fill(0.01), ...Array(15).fill(0.95), ...Array(60).fill(0.01)] }));
    await expect(page.locator('.msg.bot .meta')).toBeVisible({ timeout: 10000 });
    await expect(page.locator('.msg.user')).toHaveCount(1);
  });

  test('carrying on just after asking asks the two parts as one question', async ({ page }) => {
    await fakeVoice(page, { speakMs: 1500 });
    await openChat(page);
    const state = page.locator('#voice-state');
    await startTalk(page);
    await willHear(page, 'How do I stop my sourdough being so dense?', 'It is made with rye flour.');
    await speak(page);
    await expect(state).toHaveText('Speaking · talk to interrupt');
    await speak(page);
    await expect(page.locator('.msg.user')).toHaveText('How do I stop my sourdough being so dense? It is made with rye flour.');
    await expect(page.locator('.msg.user')).toHaveCount(1);
    await expect(page.locator('.msg.bot .meta')).toBeVisible({ timeout: 15000 });
    await expect(page.locator('.msg.bot')).toHaveCount(1);
    await expect(page.locator('.msg.bot .meta')).not.toContainText('interrupted');
  });

  test('talking over a reply stops it, keeps only what was said, and asks the new question', async ({ page }) => {
    await fakeVoice(page, { speakMs: 1500 });
    await openChat(page);
    const state = page.locator('#voice-state');
    await startTalk(page);
    await expect(state).toHaveText('Listening');
    await willHear(page, 'Give me a long answer about sourdough.', 'What about rye bread?');
    await speak(page);
    await expect(state).toHaveText('Speaking · talk to interrupt');
    // Past the moment where talking would carry the question on.
    await page.waitForTimeout(1700);
    await speak(page);
    await expect(page.locator('.msg.user')).toHaveCount(2);
    await expect(page.locator('.msg.user').last()).toHaveText('What about rye bread?');
    const first = page.locator('.msg.bot').first();
    await expect(first.locator('.meta')).toContainText('interrupted');
    expect((await said(page))[0]).toBe('Paragraph 1: keep the dough warm and give it time to rise.');
    await expect(page.locator('.msg.bot').last().locator('.meta')).toBeVisible();
    // The conversation kept what was heard of the first reply, not all that was written.
    await page.locator('#talk-end').click();
    await page.reload();
    await expect(page.locator('.msg.bot').first()).toContainText('Paragraph 1: keep the dough warm and give it time to rise.');
    await expect(page.locator('.msg.bot').first()).not.toContainText('Paragraph 3');
  });

  test('a "yeah" over the reply lets it carry on, and "stop" stops it without asking anything', async ({ page }) => {
    await fakeVoice(page, { speakMs: 2500 });
    await openChat(page);
    const state = page.locator('#voice-state');
    await startTalk(page);
    await willHear(page, 'Give me a long answer about sourdough.', 'Yeah.', 'Stop.');
    await speak(page);
    await expect(state).toHaveText('Speaking · talk to interrupt');
    await page.waitForTimeout(1700);
    await speak(page, 9);
    // Still going: its next sentence is said, and nothing more was asked.
    await expect.poll(async () => (await said(page)).length, { timeout: 6000 }).toBeGreaterThanOrEqual(2);
    await expect(page.locator('.msg.user')).toHaveCount(1);
    await expect(state).toHaveText('Speaking · talk to interrupt');
    await speak(page, 9);
    await expect(state).toHaveText('Listening');
    await expect(page.locator('.msg.bot').first().locator('.meta')).toContainText('interrupted');
    await expect(page.locator('.msg.user')).toHaveCount(1);
  });

  test('a reply slow to come is covered by a thinking sound', async ({ page }) => {
    await fakeVoice(page, { speakMs: 300 });
    await openChat(page);
    await startTalk(page);
    await willHear(page, 'Can you answer slowly?');
    await speak(page);
    await expect.poll(() => page.evaluate(() => window.__spoken.length), { timeout: 5000 }).toBeGreaterThan(0);
    expect((await page.evaluate(() => window.__spoken))[0]).toMatch(FILLER);
    await expect(page.locator('.msg.bot .meta')).toBeVisible({ timeout: 15000 });
    // Not kept: the conversation has the reply alone.
    await expect(page.locator('.msg.bot .md')).not.toContainText('Hmm');
  });

  test('with a student voice on the server, replies are said by it', async ({ page }) => {
    await fakeVoice(page, { student: true, speakMs: 100 });
    await openChat(page);
    const state = page.locator('#voice-state');
    await startTalk(page);
    await expect(state).toHaveText('Listening');
    await willHear(page, 'How do I stop my sourdough being so dense?');
    await speak(page);
    await expect(page.locator('.msg.bot .meta')).toBeVisible();
    await expect.poll(() => said(page)).toEqual(['Dense sourdough is usually underproofed.', 'Let it rise longer, somewhere warm.', 'Feed your starter the day before.']);
    await expect(state).toHaveText('Listening');
  });

  test('tapping the duck on the talk screen stops the reply', async ({ page }) => {
    await fakeVoice(page, { student: true, speakMs: 1500 });
    await openChat(page);
    await startTalk(page);
    const screen = page.locator('#talk-screen');
    await expect(screen).toHaveAttribute('data-state', 'listening');
    await willHear(page, 'Give me a long answer about sourdough.');
    await speak(page);
    await expect(screen).toHaveAttribute('data-state', 'speaking');
    await expect(screen.locator('#talk-sr')).toHaveText('Speaking · tap the duck to stop');
    await expect(screen.locator('.talk-duck')).toContainText('(o )___');
    await screen.locator('.talk-stage').click();
    await expect(screen).toHaveAttribute('data-state', 'listening');
    await expect(page.locator('.msg.bot').first().locator('.meta')).toContainText('interrupted');
    await page.keyboard.press('Escape');
    await expect(screen).toBeHidden();
  });

  test('ending voice mode mid-reply stops the voice for good, and it starts afresh when reopened', async ({ page }) => {
    await fakeVoice(page, { student: true, speakMs: 800 });
    await openChat(page);
    await startTalk(page);
    const screen = page.locator('#talk-screen');
    await expect(screen).toHaveAttribute('data-state', 'listening');
    await willHear(page, 'Give me a long answer about sourdough.');
    await speak(page);
    await expect(screen).toHaveAttribute('data-state', 'speaking');
    // Let the next sentences be made and wait their turn, then end.
    await page.waitForTimeout(300);
    await page.locator('#talk-end').click();
    const played = await page.evaluate(() => window.__played.length);
    await page.waitForTimeout(2500);
    expect(await page.evaluate(() => window.__played.length)).toBe(played);
    // Back in: a greeting, then listening, with nothing left over to say, and the microphone not asked for again.
    await startTalk(page);
    await expect(screen).toHaveAttribute('data-state', 'listening');
    await page.waitForTimeout(1500);
    expect(await page.evaluate(() => window.__played.length)).toBe(0);
    expect(await page.evaluate(() => window.__askedMic)).toBe(1);
  });

  test('without the microphone, voice mode says why', async ({ page }) => {
    await fakeVoice(page, { mic: false });
    await openChat(page);
    await page.locator('#talk').click();
    await expect(page.locator('#voice-state')).toHaveText('Voice: the microphone was not allowed');
    await expect(page.locator('#talk')).toHaveAttribute('aria-pressed', 'false');
  });
});

test('a browser that offers less room than the model is told so before it downloads', async ({ page }) => {
  await openChat(page, '/', { base: { room: 1e8 } });
  await expect(page.locator('#model-text')).toContainText('This browser offers only 100 MB of room, so it may not keep it');
  await expect(page.locator('#load')).toBeVisible();
});

test.describe('the first visit', () => {
  test.use({ reducedMotion: 'no-preference' });

  // Each frame: how much of the title is typed (null when it isn't being typed), whether a cursor shows, and where
  // the title, the line under it and the question box are laid out.
  const record = (page) => page.addInitScript(() => {
    window.frames_ = [];
    const f = () => {
      const h1 = document.querySelector('h1'), lede = document.querySelector('.lede'), form = document.getElementById('form');
      if (h1 && form) {
        window.frames_.push({ typed: h1.querySelector('.intro-rest') ? h1.firstChild.data.length : null, cur: !!document.querySelector('.intro-noise:not(:empty)'),
          h1: h1.offsetTop, lede: lede.offsetHeight, form: form.offsetTop });
      }
      requestAnimationFrame(f);
    };
    requestAnimationFrame(f);
  });

  test('decodes the heading out of noise a little at a time, moving nothing, and only the once', async ({ page }) => {
    await record(page);
    await openChat(page);
    await expect(page.locator('html')).toHaveClass(/\bintro\b/);
    await expect(page.locator('html')).not.toHaveClass(/\bintro\b/, { timeout: 15000 });
    const frames = await page.evaluate(() => window.frames_);
    const typing = frames.filter((f) => f.typed !== null);
    expect(new Set(typing.map((f) => f.typed)).size).toBeGreaterThan(5);
    expect(frames.some((f) => f.cur)).toBe(true);
    const from = frames.findIndex((f) => f.cur);
    for (const k of ['h1', 'lede', 'form']) expect(new Set(frames.slice(from).map((f) => f[k])).size, k).toBe(1);
    await expect(page.locator('h1')).toHaveText('tiny-ai chat');
    await expect(page.locator('.intro-rest, .intro-noise')).toHaveCount(0);
    await expect(page.locator('#form')).toHaveCSS('opacity', '1');
    expect(await page.evaluate(() => localStorage.getItem('chat-intro'))).toBe('1');
    // Opened again: no intro.
    await page.reload();
    await expect(page.locator('#model-text')).toContainText('226 MB to download once');
    await page.waitForTimeout(300);
    expect((await page.evaluate(() => window.frames_)).every((f) => f.typed === null && !f.cur)).toBe(true);
  });

  test('a key shows it all at once', async ({ page }) => {
    // Played at four times the length, so there is time to press.
    await openChat(page, '/?intro=4');
    await expect(page.locator('.intro-noise:not(:empty)').first()).toBeAttached();
    await page.keyboard.press('Shift');
    await expect(page.locator('.intro-rest, .intro-noise')).toHaveCount(0);
    await expect(page.locator('html')).not.toHaveClass(/\bintro\b/);
    await expect(page.locator('h1')).toHaveText('tiny-ai chat');
    await expect(page.locator('#form')).toHaveCSS('opacity', '1');
  });
});

test('a screen reader is told the load in steps and each reply once written, not every figure or piece', async ({ page }) => {
  await openChat(page);
  await expect(page.locator('.status')).not.toHaveAttribute('aria-live', /.*/);
  await expect(page.locator('#log')).not.toHaveAttribute('aria-live', /.*/);
  await page.evaluate(() => {
    window.said_ = [];
    const a = document.getElementById('announce');
    new MutationObserver(() => a.textContent && window.said_.push(a.textContent)).observe(a, { childList: true, characterData: true, subtree: true });
  });
  await page.locator('#input').fill('How do I stop my sourdough being so dense?');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.bot .meta')).toBeVisible();
  await expect.poll(() => page.evaluate(() => window.said_.at(-1))).toMatch(/^tiny-ai: Dense sourdough is usually underproofed/);
  const said = await page.evaluate(() => window.said_);
  expect(said.slice(0, 2)).toEqual(['Downloading the model, 226 MB.', 'Downloaded 25%.']);
  expect(said).toContain('Starting the model.');
  expect(said).toContain('The model is ready.');
  expect(said.length).toBeLessThan(10);
  // The meter is a progress bar with its figure.
  await expect(page.locator('#meter')).toHaveAttribute('role', 'progressbar');
});

test('the first download says what it is under its meter, gone once the model is ready', async ({ page }) => {
  await openChat(page);
  await page.locator('#input').fill('Hello');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.bot .dl-note')).toContainText('The model comes to your device once');
  await expect(page.locator('.msg.bot .meta')).toBeVisible();
  await expect(page.locator('.dl-note')).toHaveCount(0);
});

test('on mobile data the download says so before it starts', async ({ page }) => {
  await page.addInitScript(() => Object.defineProperty(navigator, 'connection', { value: { type: 'cellular', saveData: false, effectiveType: '4g' } }));
  await openChat(page);
  await expect(page.locator('#model-text')).toContainText('You look to be on mobile data or saving it: Wi-Fi is better for this.');
});

test('Esc stops a reply being written, and / goes to the question box', async ({ page }) => {
  await openChat(page);
  await page.locator('#input').fill('Give me a long answer about sourdough.');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.bot')).toContainText('Paragraph 2');
  await page.keyboard.press('Escape');
  await expect(page.locator('.msg.bot .meta')).toBeVisible();
  expect(await page.locator('.msg.bot .md').textContent()).not.toContain('Paragraph 60');
  await page.locator('h1').click();
  await page.keyboard.press('/');
  await expect(page.locator('#input')).toBeFocused();
  await expect(page.locator('#input')).toHaveValue('');
});

test('the network light comes on when the router is asked, and says what it was', async ({ page }) => {
  await openChat(page);
  await page.evaluate(() => {
    window.lit_ = false;
    const n = document.getElementById('net');
    new MutationObserver(() => n.classList.contains('on') && (window.lit_ = true)).observe(n, { attributes: true });
  });
  await expect(page.locator('#net')).not.toHaveClass(/\bon\b/);
  await page.locator('#input').fill('How do I stop my sourdough being so dense?');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.bot .meta')).toBeVisible();
  expect(await page.evaluate(() => window.lit_)).toBe(true);
  await expect(page.locator('#net')).toHaveAttribute('title', /^Last talked to the server: the router/);
});

test("a reply's code block has its own Copy, which copies just the code", async ({ page }) => {
  await page.addInitScript(() => {
    window.copied_ = null;
    Object.defineProperty(navigator, 'clipboard', { value: { writeText: async (t) => (window.copied_ = t) } });
  });
  await openChat(page);
  await page.locator('#input').fill('Show me some code.');
  await page.locator('#input').press('Enter');
  const copy = page.locator('.msg.bot pre .copy-code');
  await expect(copy).toHaveCount(1);
  await copy.click();
  await expect(copy).toHaveText('Copied');
  expect(await page.evaluate(() => window.copied_)).toBe('print("hello")');
});

test("on a narrow screen Run opens a reply's HTML, CSS and JavaScript on the code page in a sheet over the chat: the page they make, its console, and edits; Back closes it", async ({ page, browserName }) => {
  // Too narrow for the code beside the chat, so it opens over it, in the same tab (a phone throws away a tab left in
  // the background, and the model in it).
  await page.setViewportSize({ width: Math.min(page.viewportSize().width, 1000), height: page.viewportSize().height });
  await openChat(page);
  const chat = page.url();
  await page.locator('#input').fill('Make me a web page');
  await page.locator('#input').press('Enter');
  // One page (HTML, then its CSS and JS), so one Run, under the last block.
  const run = page.locator('.msg.bot .run-code');
  await expect(run).toHaveCount(1);
  await expect(page.locator('.msg.bot pre').nth(2).locator('.run-code')).toHaveCount(1);
  await run.click();
  const sheet = page.locator('aside.side.sheet.open');
  await expect(sheet).toBeVisible();
  const tab = page.frameLocator('aside.side iframe');
  // The page: the HTML with the CSS and JS standing in for the style.css and script.js it names.
  const frame = tab.frameLocator('.cv-frame iframe');
  await expect(frame.locator('h1')).toHaveText('Hello!');
  await expect(frame.locator('h1')).toHaveCSS('color', 'rgb(200, 0, 0)');
  // Over the whole window, the chat still under it in this tab.
  const view = page.viewportSize(), box = await sheet.boundingBox();
  expect([Math.round(box.x), Math.round(box.y), Math.round(box.width), Math.round(box.height)]).toEqual([0, 0, view.width, view.height]);
  // What it logs, and where it failed, in the JS's own lines; an error opens the console. Safari says it its own way,
  // but says it (the page's scripts run from data: addresses, whose errors it doesn't hide).
  await expect(tab.locator('.cv-line')).toHaveCount(2);
  await expect(tab.locator('.cv-line').first()).toContainText('ready {"n":1}');
  await expect(tab.locator('.cv-line.error')).toContainText(browserName === 'webkit' ? "Can't find variable: missing" : 'missing is not defined');
  await expect(tab.locator('.cv-line.error .at')).toHaveText('JS line 3');
  // An edit makes the page again, and is still there when it is opened again; Reset goes back to the reply's code.
  await tab.getByRole('tab', { name: 'CSS' }).click();
  await tab.getByRole('textbox', { name: 'CSS' }).fill('h1 { color: rgb(0, 0, 200); }');
  await expect(frame.locator('h1')).toHaveCSS('color', 'rgb(0, 0, 200)');
  // Back closes the sheet, and leaves the chat as it was.
  await page.goBack();
  await expect(page.locator('aside.side')).toBeHidden();
  expect(page.url()).toBe(chat);
  await expect(page.locator('.msg.bot .run-code')).toHaveCount(1);
  await run.click();
  await expect(frame.locator('h1')).toHaveCSS('color', 'rgb(0, 0, 200)');
  await tab.getByRole('button', { name: 'Reset' }).click();
  await expect(frame.locator('h1')).toHaveCSS('color', 'rgb(200, 0, 0)');
  // Escape leaves the editor, for the tabs.
  await tab.getByRole('tab', { name: 'CSS' }).click();
  await tab.getByRole('textbox', { name: 'CSS' }).focus();
  await tab.getByRole('textbox', { name: 'CSS' }).press('Escape');
  await expect(tab.getByRole('tab', { name: 'CSS' })).toBeFocused();
  // Fix closes the sheet and asks the chat, with what the console said (on a phone, the console is on the Page tab).
  if (await tab.getByRole('tab', { name: 'Page' }).isVisible()) await tab.getByRole('tab', { name: 'Page' }).click();
  await tab.getByRole('button', { name: 'Fix with tiny-ai' }).click();
  await expect(page.locator('aside.side')).toBeHidden();
  await expect(page.locator('.msg.user').last()).toContainText(browserName === 'webkit' ? "Can't find variable: missing (JS line 3)" : 'missing is not defined (JS line 3)');
  expect(page.url()).toBe(chat);
});

test("on a narrow screen the code sheet's Close button closes it, in every browser (Safari named the chat, not the code page, as Close's sender, and the chat ignored it)", async ({ page }) => {
  await page.setViewportSize({ width: Math.min(page.viewportSize().width, 1000), height: page.viewportSize().height });
  await openChat(page);
  const chat = page.url();
  await page.locator('#input').fill('Make me a web page');
  await page.locator('#input').press('Enter');
  const run = page.locator('.msg.bot .run-code');
  const tab = page.frameLocator('aside.side iframe');
  for (const time of ['first', 'second']) {
    await run.click();
    await expect(page.locator('aside.side.sheet.open')).toBeVisible();
    await expect(tab.frameLocator('.cv-frame iframe').locator('h1')).toHaveText('Hello!');
    await tab.getByRole('button', { name: 'Close' }).click();
    await expect(page.locator('aside.side'), `closed the ${time} time`).toBeHidden();
    // Its step back taken: the chat as it was, and no sheet left for Back to close.
    expect(page.url()).toBe(chat);
    expect(await page.evaluate(() => history.state?.codeSheet ?? false)).toBe(false);
  }
});

test('on a wide screen Run opens the code in a panel on the right, the chat making room and the bar staying still; its edge sizes it', async ({ page, context, isMobile }) => {
  test.skip(isMobile, 'a phone has no room beside the chat');
  await openChat(page);
  const bar = async () => (await page.locator('.topnav .brand').boundingBox()).x;
  const x = await bar();
  await page.locator('#input').fill('Make me a web page');
  await page.locator('#input').press('Enter');
  // The reply's code is coloured as the code page colours it; a reply with a page opens the panel on its own.
  await expect(page.locator('.msg.bot pre[data-lang=html] .t-k').first()).toHaveText('<!DOCTYPE html>');
  const side = page.locator('aside.side');
  await expect(side).toBeVisible();
  await page.locator('.msg.bot .run-code').click();
  const code = page.frameLocator('aside.side iframe');
  await expect(code.frameLocator('.cv-frame iframe').locator('h1')).toHaveText('Hello!');
  // Drawn without the site's bar; against the right edge, the whole height; the chat to its left; the bar still.
  await expect(code.locator('.topnav')).toBeHidden();
  const view = page.viewportSize();
  let panel = await side.boundingBox();
  expect(Math.round(panel.x + panel.width)).toBeGreaterThan(view.width - 20);
  expect(panel.y + panel.height).toBe(view.height);
  expect((await page.locator('main').boundingBox()).x + (await page.locator('main').boundingBox()).width).toBeLessThanOrEqual(panel.x + 1);
  expect(await bar()).toBe(x);
  // The line between them, dragged left, makes the panel wider, and the chat narrower; the width is kept.
  const edge = await page.locator('.side-edge').boundingBox();
  await page.mouse.move(edge.x + edge.width / 2, 300);
  await page.mouse.down();
  await page.mouse.move(edge.x - 100, 300, { steps: 5 });
  await page.mouse.up();
  const wider = await side.boundingBox();
  expect(Math.round(wider.width - panel.width)).toBeGreaterThan(90);
  expect((await page.locator('main').boundingBox()).x + (await page.locator('main').boundingBox()).width).toBeLessThanOrEqual(wider.x + 1);
  expect(await bar()).toBe(x);
  // Its arrow keys too.
  await page.locator('.side-edge').focus();
  await page.keyboard.press('ArrowRight');
  expect(Math.round((await side.boundingBox()).width)).toBe(Math.round(wider.width) - 40);
  // Another reply's pages go to the same panel, the last of them shown, with the conversation's pages to step through.
  await page.locator('#input').fill('Give me some options for a page');
  await page.locator('#input').press('Enter');
  await expect(code.frameLocator('.cv-frame iframe').locator('#v')).toHaveText('Version 3');
  await expect(code.locator('.cv-vers .n')).toHaveText('4 / 4');
  await code.getByRole('button', { name: 'Previous page in the chat' }).click();
  await expect(code.frameLocator('.cv-frame iframe').locator('#v')).toHaveText('Version 2');
  await expect(code.locator('.cv-vers .n')).toHaveText('3 / 4');
  await page.locator('.msg.bot').last().locator('.run-code').nth(2).click();
  await expect(code.frameLocator('.cv-frame iframe').locator('#v')).toHaveText('Version 3');
  const [tab] = await Promise.all([context.waitForEvent('page'), code.getByRole('button', { name: 'New tab' }).click()]);
  await expect(tab.frameLocator('.cv-frame iframe').locator('#v')).toHaveText('Version 3');
  await expect(side).toBeHidden();
  expect(await bar()).toBe(x);
  // The foot's Code opens your own, at the width it was left; Close shuts it.
  await page.getByRole('button', { name: 'Code', exact: true }).click();
  await expect(code.getByRole('textbox', { name: 'HTML' })).toBeVisible();
  expect(Math.round((await side.boundingBox()).width)).toBe(Math.round(wider.width) - 40);
  await code.getByRole('button', { name: 'Close' }).click();
  await expect(side).toBeHidden();
});

test('a reply writing a page opens the panel on its own and its code comes in as it is written; closed, it stays closed for that reply', async ({ page, isMobile }) => {
  test.skip(isMobile, 'a phone has no room beside the chat');
  await openChat(page);
  await page.locator('#input').fill('Make me a web page live');
  await page.locator('#input').press('Enter');
  const side = page.locator('aside.side'), code = page.frameLocator('aside.side iframe');
  await expect(side).toBeVisible();
  // While the reply is still being written: its code so far, and no page yet.
  await expect(code.locator('.cv-none')).toHaveText('Writing the page…');
  await expect(code.locator('#cv-html textarea')).toHaveValue(/<html>/);
  await expect(page.locator('.msg.bot .meta')).toHaveCount(0);
  // Once it is done, the page.
  await expect(page.locator('.msg.bot .meta')).toHaveCount(1);
  await expect(code.frameLocator('.cv-frame iframe').locator('h1')).toHaveText('Hello!');
  // Closed while the next one is written, it stays closed.
  await code.getByRole('button', { name: 'Close' }).click();
  await page.locator('#input').fill('Make me a web page live, again');
  await page.locator('#input').press('Enter');
  await expect(side).toBeVisible();
  await code.getByRole('button', { name: 'Close' }).click();
  await expect(page.locator('.msg.bot .meta')).toHaveCount(2);
  await page.waitForTimeout(300);
  await expect(side).toBeHidden();
});

test('Fix with tiny-ai sends the page\'s code and its errors back to the chat as the next question', async ({ page, isMobile }) => {
  test.skip(isMobile, 'the panel is the wide window\'s');
  await openChat(page);
  await page.locator('#input').fill('Make me a web page');
  await page.locator('#input').press('Enter');
  const code = page.frameLocator('aside.side iframe');
  // The page throws (missing() isn't defined): the console offers the fix.
  const fix = code.getByRole('button', { name: 'Fix with tiny-ai' });
  await expect(fix).toBeVisible();
  await fix.click();
  const asked = page.locator('.msg.user').last();
  await expect(asked).toContainText('This code gives an error. Please fix it');
  await expect(asked).toContainText('```html\n<!DOCTYPE html>');
  await expect(asked).toContainText('```js\nconsole.log("ready", { n: 1 });');
  // Chromium says "Uncaught ReferenceError: ...", Firefox "ReferenceError: ...".
  await expect(asked).toContainText(/- (Uncaught )?ReferenceError: missing is not defined \(JS line 3\)/);
  await expect(page.locator('.msg.bot .meta')).toHaveCount(2);
});

test('three versions of a page in a reply are three pages, each with its own Run', async ({ page }) => {
  await page.setViewportSize({ width: Math.min(page.viewportSize().width, 1000), height: page.viewportSize().height });
  await openChat(page);
  await page.locator('#input').fill('Give me some options for a page');
  await page.locator('#input').press('Enter');
  const runs = page.locator('.msg.bot .run-code');
  await expect(runs).toHaveCount(3);
  await runs.nth(1).click();
  const tab = page.frameLocator('aside.side iframe');
  await expect(tab.frameLocator('.cv-frame iframe').locator('#v')).toHaveText('Version 2');
  await expect(tab.locator('#cv-html textarea')).toHaveValue('<p id="v">Version 2</p>');
});

test("an error in an inline handler (onclick) or a page's own script says what it is, in every browser", async ({ page, browserName }) => {
  // Safari hides both from a sandboxed page unless the page says them itself (web-code.js's pageOf).
  await page.goto('/code/');
  await page.getByRole('textbox', { name: 'HTML' }).fill('<button onclick="nope()">Go</button>\n<script>\n  let n = 1;\n  n.push(2);\n</script>');
  const frame = page.frameLocator('.cv-frame iframe');
  // On a phone the page is a tab of its own.
  if (await page.getByRole('tab', { name: 'Page' }).isVisible()) await page.getByRole('tab', { name: 'Page' }).click();
  await expect(page.locator('.cv-line.error')).toHaveCount(1);
  await expect(page.locator('.cv-line.error')).toContainText('n.push is not a function');
  await expect(page.locator('.cv-line.error .at')).toHaveText('HTML line 4');
  await frame.getByRole('button', { name: 'Go' }).click();
  await expect(page.locator('.cv-line.error')).toHaveCount(2);
  await expect(page.locator('.cv-line.error').last()).toContainText(browserName === 'webkit' ? "Can't find variable: nope" : 'nope is not defined');
  await expect(page.locator('.cv-line.error').last()).not.toContainText('Script error');
});

test("a handler that doesn't compile, or one the page sets as it runs, says its error when its event comes, once, in every browser", async ({ page }) => {
  // Safari compiled a broken handler (onclick="-", as a calculator the JavaScript package wrote had) itself when it was
  // tapped and said only "Script error.", and didn't see a handler given by setAttribute.
  await page.goto('/code/');
  await page.getByRole('textbox', { name: 'HTML' }).fill('<button onclick="-">Bad</button>\n<button id="later">Later</button>\n<script>\n  document.getElementById("later").setAttribute("onclick", "gone()");\n</script>');
  const frame = page.frameLocator('.cv-frame iframe');
  if (await page.getByRole('tab', { name: 'Page' }).isVisible()) await page.getByRole('tab', { name: 'Page' }).click();
  await expect(frame.getByRole('button', { name: 'Later' })).toBeVisible();
  await page.waitForTimeout(300);
  await expect(page.locator('.cv-line.error')).toHaveCount(0);
  await frame.getByRole('button', { name: 'Bad' }).click();
  await frame.getByRole('button', { name: 'Bad' }).click();
  await expect(page.locator('.cv-line.error')).toHaveCount(1);
  await expect(page.locator('.cv-line.error')).toContainText('SyntaxError');
  await frame.getByRole('button', { name: 'Later' }).click();
  await expect(page.locator('.cv-line.error')).toHaveCount(2);
  await expect(page.locator('.cv-line.error').last()).toContainText(/Can't find variable: gone|gone is not defined/);
  await expect(page.locator('.cv-line.error')).not.toContainText(['Script error', 'Script error']);
});

test("the code page's page is walled off from the site, your own code is kept, and a link can't bring code", async ({ page, context }) => {
  await page.setViewportSize({ width: Math.min(page.viewportSize().width, 1000), height: page.viewportSize().height });
  await openChat(page);
  // The Code button opens your own code, over the chat; the rest of this is the code page in a tab of its own.
  await page.getByRole('button', { name: 'Code', exact: true }).click();
  await expect(page.frameLocator('aside.side iframe').locator('.cv-none')).toHaveText('The page your code makes shows here.');
  const tab = await context.newPage();
  await tab.goto('/code/');
  await expect(tab.locator('.cv-none')).toHaveText('The page your code makes shows here.');
  // Your own code has nothing to go back to.
  await expect(tab.getByRole('button', { name: 'Reset' })).toBeHidden();
  await tab.getByRole('textbox', { name: 'HTML' }).fill('<p id="out">waiting</p>');
  await tab.getByRole('tab', { name: 'JS' }).click();
  // What the site keeps (a cookie, localStorage) isn't seen by the page: its storage is its own, in memory.
  await page.evaluate(() => {
    document.cookie = 'secret=1; path=/';
    localStorage.setItem('site-secret', '1');
  });
  await tab.getByRole('textbox', { name: 'JS' }).fill([
    // The cookie: Chromium throws, WebKit reads it as empty; either way the site's isn't seen. localStorage is the
    // page's own (in memory), without the site's.
    'const tries = [() => parent.document.title, () => { if (localStorage.getItem("site-secret") === null) throw 0; }, () => { if (!document.cookie.includes("secret")) throw 0; }];',
    'document.getElementById("out").textContent = tries.map((t) => { try { t(); return "reached"; } catch { return "blocked"; } }).join(" ");',
  ].join('\n'));
  await expect(tab.frameLocator('.cv-frame iframe').locator('#out')).toHaveText('blocked blocked blocked');
  // The page's own localStorage is kept in memory instead (a to-do list that saves works), not the site's.
  await tab.getByRole('textbox', { name: 'JS' }).fill([
    'localStorage.setItem("todo", JSON.stringify(["milk"]));',
    'sessionStorage.setItem("s", "1");',
    'document.getElementById("out").textContent = JSON.parse(localStorage.getItem("todo"))[0] + " " + localStorage.length + " " + sessionStorage.getItem("s");',
  ].join('\n'));
  await expect(tab.frameLocator('.cv-frame iframe').locator('#out')).toHaveText('milk 1 1');
  await expect(tab.locator('.cv-line.error')).toHaveCount(0);
  expect(await page.evaluate(() => localStorage.getItem('todo'))).toBeNull();
  await tab.getByRole('textbox', { name: 'JS' }).fill([
    'const tries = [() => parent.document.title, () => { if (localStorage.getItem("site-secret") === null) throw 0; }, () => { if (!document.cookie.includes("secret")) throw 0; }];',
    'document.getElementById("out").textContent = tries.map((t) => { try { t(); return "reached"; } catch { return "blocked"; } }).join(" ");',
  ].join('\n'));
  await tab.reload();
  await expect(tab.getByRole('textbox', { name: 'HTML' })).toHaveValue('<p id="out">waiting</p>');
  await expect(tab.frameLocator('.cv-frame iframe').locator('#out')).toHaveText('blocked blocked blocked');
  // An id this browser never handed over opens your own code, not something from the address.
  await tab.goto('/code/#notkept');
  await expect(tab.getByRole('textbox', { name: 'HTML' })).toHaveValue('<p id="out">waiting</p>');
});

test('a change to one part of a long document asks for that part alone and puts it back (the 4B wrote a whole essay again, unchanged, for "make the introduction state the argument more clearly")', async ({ page }) => {
  await page.addInitScript(() => {
    window.parts_ = [];
    const send = Worker.prototype.postMessage;
    Worker.prototype.postMessage = function (m, ...rest) { if (m?.type === 'ask') window.parts_.push(m.document?.part ?? null); return send.call(this, m, ...rest); };
  });
  await openChat(page, '/?schema=1', { base: { packages: false } });
  await page.locator('#input').fill('Write an essay on the causes of the First World War');
  await page.locator('#input').press('Enter');
  if (await page.locator('#load').isVisible().catch(() => false)) await page.locator('#load').click().catch(() => {});
  await expect(page.locator('.msg.bot .file')).toHaveCount(1, { timeout: 30000 });
  await page.locator('#input').fill('make the introduction state the argument more clearly');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.bot .file')).toHaveCount(2, { timeout: 30000 });
  const parts = await page.evaluate(() => window.parts_);
  expect(parts[0]).toBeNull();
  expect(parts.at(-1)).toMatch(/^The alliance system bound/);
  // The new introduction in the document, the rest as it was.
  await page.locator('.msg.bot').nth(1).locator('button.text').click();
  const words = await page.locator('.msg.bot').nth(1).locator('.md').innerText();
  expect(words).toContain('This essay argues that the alliances turned a local crisis into a general war.');
  expect(words).toContain('Militarism');
  expect(words).toContain('Conclusion');
  await expect(page.locator('.msg.bot').nth(1).locator('.nochange')).toHaveCount(0);
});

test('asked in the schema, a reply written without its header is laid out as the kind asked for (the 2B\'s seating plan was plain Markdown, its "Guest 1" seats printed)', async ({ page }) => {
  await openChat(page, '/?schema=1', { base: { packages: false } });
  await page.locator('#input').fill('Make a seating plan for a dinner party with 3 tables of 6');
  await page.locator('#input').press('Enter');
  if (await page.locator('#load').isVisible().catch(() => false)) await page.locator('#load').click().catch(() => {});
  await expect(page.locator('.msg.bot .file')).toHaveCount(1, { timeout: 30000 });
  await page.locator('.msg.bot').first().locator('button.text').click();
  const words = await page.locator('.msg.bot').first().locator('.md').innerText();
  expect(words).toContain('Table 1');
  expect(words).not.toContain('Guest 1');
  expect(words).toContain('——————');
});

test('a document that cites sources says to check them, once, not on each change of look (the 4B made up a report\'s references, 2026-11-07)', async ({ page }) => {
  await openChat(page, '/?schema=1', { base: { packages: false } });
  await page.locator('#input').fill('Write an essay on the causes of the First World War');
  await page.locator('#input').press('Enter');
  if (await page.locator('#load').isVisible().catch(() => false)) await page.locator('#load').click().catch(() => {});
  await expect(page.locator('.msg.bot .file')).toHaveCount(1, { timeout: 30000 });
  await expect(page.locator('.msg.bot .nochange').filter({ hasText: 'Check its reference before you rely on it' })).toHaveCount(1);
  await page.locator('#input').fill('make it dark');
  await page.locator('#input').press('Enter');
  await expect(page.locator('.msg.bot .file')).toHaveCount(2, { timeout: 30000 });
  await expect(page.locator('.msg.bot .nochange').filter({ hasText: 'Check its reference' })).toHaveCount(1);
});

test('a model that answers alone (the 2B, the 4B) starts with Packages off, remembered apart from the 0.8B\'s switch', async ({ page }) => {
  await openChat(page, '/', { base: { packages: false } });
  await expect(page.locator('#packages')).not.toBeChecked();
  expect(await page.evaluate(() => localStorage.getItem('chat-packages'))).toBeNull();
});
