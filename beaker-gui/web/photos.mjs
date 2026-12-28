// Tests that the site finds and names the birds in all photos that somebody adds, in the browsers named in BROWSERS.
// They are more than beaker takes at a time. Needs the models: scripts/pages.py models target/site

import assert from 'node:assert/strict';
import { mkdtempSync, readdirSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import playwright from 'playwright';
import { serve } from './serve.mjs';

const SITE = join(import.meta.dirname, '../../target/site');
const PHOTOS = join(import.meta.dirname, '../examples');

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
    const photos = readdirSync(PHOTOS).filter(name => name.endsWith('.webp')).map(name => join(PHOTOS, name));
    // Without a profile, WebKit is in private mode and stores no files
    const profile = mkdtempSync(join(tmpdir(), 'profile-'));
    const browser = await playwright[name].launchPersistentContext(profile, { viewport: { width: 390, height: 844 } });
    const server = await serve(() => SITE);
    const [page] = browser.pages();
    await page.goto(`${server.address}#photos`);
    await page.waitForFunction(() => crossOriginIsolated && window.started);
    const clicks = setInterval(() => page.mouse.click(320, 25), 2000); // "Add photos", once it is there
    const chooser = await page.waitForEvent('filechooser', { timeout: 60_000 });
    clearInterval(clicks);
    await chooser.setFiles(photos);
    let found = [];
    const isDone = ({ record, named_by }) => record.birds?.length === 0 || (record.birds && named_by);
    const end = Date.now() + 240_000;
    while (Date.now() < end && found.filter(isDone).length < photos.length) {
      if (!found.length) await page.mouse.click(285, 790); // "Download", in the question that comes up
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
