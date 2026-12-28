// Tests that the site finds and names the birds in all photos that somebody adds, in the browsers named in BROWSERS.
// They are more than beaker takes at a time. Needs the models: scripts/pages.py models target/site

import assert from 'node:assert/strict';
import { mkdtempSync, readdirSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import playwright from 'playwright';
import { SITE } from './orders.mjs';
import { serve } from './serve.mjs';

const PHOTOS = join(import.meta.dirname, '../examples');
const photos = readdirSync(PHOTOS).filter(name => name.endsWith('.webp')).map(name => join(PHOTOS, name));

async function add(page, photos) {
  const clicks = setInterval(() => page.mouse.click(320, 25), 2000); // "Add photos", once it is there
  const chooser = await page.waitForEvent('filechooser', { timeout: 60_000 });
  clearInterval(clicks);
  await chooser.setFiles(photos);
}
const download = page => page.mouse.click(285, 790); // In the question that comes up

// What the site has stored about each photo; the last line about a photo counts
const records = page => page.evaluate(async () => {
  try {
    let folder = await navigator.storage.getDirectory();
    for (const name of ['beaker', 'gui']) folder = await folder.getDirectoryHandle(name);
    const text = await (await (await folder.getFileHandle('records.jsonl')).getFile()).text();
    const lines = text.split('\n').filter(Boolean).map(line => JSON.parse(line));
    return [...new Map(lines.map(line => [line.id, line])).values()];
  } catch {
    return []; // Nothing is stored yet
  }
});

for (const name of (process.env.BROWSERS ?? 'chromium,webkit').split(',')) {
  test(`${name} names the birds in all photos`, async () => {
    // Without a profile, WebKit is in private mode and stores no files
    const profile = mkdtempSync(join(tmpdir(), 'profile-'));
    const browser = await playwright[name].launchPersistentContext(profile, { viewport: { width: 390, height: 844 } });
    const server = await serve(() => SITE);
    const [page] = browser.pages();
    await page.goto(`${server.address}#photos`);
    await page.waitForFunction(() => crossOriginIsolated && window.started);
    await add(page, photos);
    let found = [];
    const isDone = ({ record, named_by }) => record.birds?.length === 0 || (record.birds && named_by);
    const end = Date.now() + 240_000;
    while (Date.now() < end && found.filter(isDone).length < photos.length) {
      if (!found.length) await download(page);
      await page.waitForTimeout(3000);
      found = await records(page);
    }
    const undone = photos.length - found.filter(isDone).length;
    if (undone) await page.screenshot({ path: join(SITE, `../photos-${name}.png`) });
    await browser.close();
    server.close();
    rmSync(profile, { recursive: true });
    assert.equal(undone, 0, `${undone} of ${photos.length} photos without an answer`);
  });
}

// In a private window, WebKit stores neither photos nor models.
test('a private window finds the birds in photos that are added later, too', async () => {
  const browser = await playwright.webkit.launch();
  const page = await browser.newPage({ viewport: { width: 390, height: 844 } });
  await page.addInitScript(() => {
    window.analyzed = new Set();
    const Real = Worker;
    window.Worker = class extends Real {
      constructor(...details) {
        super(...details);
        this.addEventListener('message', ({ data }) => {
          const record = data.text && JSON.parse(data.text)[1].Analyzed?.[1].Ok;
          if (record?.birds) analyzed.add(record.photo);
        });
      }
    };
  });
  const server = await serve(() => SITE);
  await page.goto(`${server.address}#photos`);
  await page.waitForFunction(() => crossOriginIsolated && window.started);
  const counts = [];
  for (const some of [photos.slice(0, 2), photos.slice(2, 4)]) {
    await page.evaluate(() => { location.hash = '#photos'; });
    await add(page, some);
    const wanted = counts.length * 2 + 2;
    let count = 0;
    for (let wait = 0; wait < 90 && count < wanted; wait += 3) {
      await download(page);
      await page.waitForTimeout(3000);
      count = await page.evaluate(() => analyzed.size);
    }
    counts.push(count);
  }
  if (counts[1] < 4) await page.screenshot({ path: join(SITE, '../photos-private.png') });
  await browser.close();
  server.close();
  assert.deepEqual(counts, [2, 4]);
});
