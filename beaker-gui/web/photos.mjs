// Tests that the site finds and names the birds in all photos that somebody adds, in the browsers named in BROWSERS. Needs the
// models: scripts/pages.py models target/site

import assert from 'node:assert/strict';
import { mkdtempSync, readdirSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import playwright from 'playwright';
import { answer, calm, choose, empty, fill, littleMemory, message, open, order, sample, SITE } from './orders.mjs';
import { serve } from './serve.mjs';

const PHOTOS = join(import.meta.dirname, '../examples');
// More than beaker takes at a time
const photos = readdirSync(PHOTOS).filter(name => name.endsWith('.webp')).slice(0, 12).map(name => join(PHOTOS, name));

// Also after a test that failed: node does not end while a browser is open.
const closeAfter = (context, browser, server, profile) => context.after(async () => {
  await browser.close();
  server.close();
  if (profile) rmSync(profile, { recursive: true });
});

// What the site has stored about each photo; the last line about a photo counts
const records = page => page.evaluate(async () => {
  let folder = await navigator.storage.getDirectory();
  for (const name of ['beaker', 'gui']) folder = await folder.getDirectoryHandle(name);
  const text = await (await (await folder.getFileHandle('records.jsonl')).getFile()).text();
  const lines = text.split('\n').filter(Boolean).map(line => JSON.parse(line));
  return [...new Map(lines.map(line => [line.id, line])).values()];
});

for (const name of (process.env.BROWSERS ?? 'chromium,webkit').split(',')) {
  test(`${name} finds the birds in photos and names them`, async context => {
    // Without a profile, WebKit is in private mode and stores no files
    const profile = mkdtempSync(join(tmpdir(), 'profile-'));
    const browser = await playwright[name].launchPersistentContext(profile, { viewport: { width: 390, height: 844 } });
    const server = await serve(() => SITE);
    closeAfter(context, browser, server, profile);
    const [page] = browser.pages();
    await page.goto(`${server.address}#photos`);
    await (await choose(page))(photos);
    await calm(page);
    const isDone = ({ record, named_by }) => record.birds?.length === 0 || (record.birds && named_by);
    const undone = photos.length - (await records(page)).filter(isDone).length;
    if (undone) await page.screenshot({ path: join(SITE, `../photos-${name}.png`) });
    assert.equal(undone, 0, `${undone} of ${photos.length} photos without an answer`);
  });
}

// The memory of a phone has room for one large photo at a time.
for (const what of ['Save', 'Cut']) {
  test(`a photo that waits for memory is shown after the order ${what}`, { timeout: 300_000 }, async context => {
    const browser = await playwright.chromium.launch();
    const server = await serve(() => SITE);
    closeAfter(context, browser, server);
    const page = await empty(await browser.newContext(), server.address, littleMemory);
    const paths = await page.evaluate(async () => {
      const names = ['first.jpg', 'second.jpg', 'third.jpg'];
      return beaker.add(await Promise.all(names.map(name => photo(name, 'red', { size: [6000, 4000] }))));
    });
    await open(page, 1, paths);
    await answer(page, 1, 'Ended');
    const [first, second, third] = paths;
    const bird = { bbox: { x1: 1000, y1: 1000, x2: 5000, y2: 3000 } };
    const [oneShot] = sample('Save').shots, [oneCut] = sample('Cut').wants.cuts;
    const birds = [fill(oneShot.record.birds[0], bird)];
    const shot = path => fill(oneShot, { path, relative: path, record: { photo: path, width: 6000, height: 4000, birds } });
    const cut = (path, number) => fill(oneCut, { number, path, width: 6000, bird });
    await order(page, 1, what, {
      Save: { plan: { what: 'Cutouts' }, shots: [first, third].map(shot) },
      Cut: { wants: { cuts: [first, third].map(cut), surveys: [] } },
    }[what]);
    await answer(page, 1, { Save: 'Saving', Cut: 'Cut' }[what]);
    // The second photo is asked for again and again while the model looks at the others. A bird comes first as a round piece of its
    // photo.
    const results = await page.evaluate(async ([what, order]) => {
      const all = kind => told.filter(one => one.kind === kind).map(({ value }) => value);
      const ends = () => (what === 'Save' ? all('Saved') : all('Cut').map(([, result]) => result).filter(({ Ok }) => !Ok?.[2]));
      const count = what === 'Save' ? 1 : 2;
      for (let asked = 1; ; asked++) {
        beaker.order(order);
        while (all('Full').length < asked) await new Promise(requestAnimationFrame);
        if (ends().length >= count) return ends();
      }
    }, [what, message(1, 'Full', [1, second, 300])]);
    assert.ok(results.every(result => 'Ok' in result), JSON.stringify(results));
  });
}
