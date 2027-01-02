// Tests that the site finds and names the birds in all photos that somebody adds, in the browsers named in BROWSERS.
// They are more than beaker takes at a time. Needs the models: scripts/pages.py models target/site

import assert from 'node:assert/strict';
import { mkdtempSync, readdirSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import playwright from 'playwright';
import { answer, begin, empty, open, order, SITE, started } from './orders.mjs';
import { serve } from './serve.mjs';

const PHOTOS = join(import.meta.dirname, '../examples');
const photos = readdirSync(PHOTOS).filter(name => name.endsWith('.webp')).map(name => join(PHOTOS, name));

async function add(page, photos) {
  const clicks = setInterval(() => page.mouse.click(320, 25), 2000); // "Add photos", once it is there
  const chooser = await page.waitForEvent('filechooser', { timeout: 60_000 });
  clearInterval(clicks);
  await chooser.setFiles(photos);
}

// Also after a test that failed: node does not end while a browser is open.
const closeAfter = (context, browser, server, profile) => context.after(async () => {
  await browser.close();
  server.close();
  if (profile) rmSync(profile, { recursive: true });
});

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
  test(`${name} names the birds in all photos`, async context => {
    // Without a profile, WebKit is in private mode and stores no files
    const profile = mkdtempSync(join(tmpdir(), 'profile-'));
    const browser = await playwright[name].launchPersistentContext(profile, { viewport: { width: 390, height: 844 } });
    const server = await serve(() => SITE);
    closeAfter(context, browser, server, profile);
    const [page] = browser.pages();
    await page.goto(`${server.address}#photos`);
    await started(page);
    await add(page, photos);
    let found = [];
    const isDone = ({ record, named_by }) => record.birds?.length === 0 || (record.birds && named_by);
    const end = Date.now() + 240_000;
    while (Date.now() < end && found.filter(isDone).length < photos.length) {
      await page.waitForTimeout(3000);
      found = await records(page);
    }
    const undone = photos.length - found.filter(isDone).length;
    if (undone) await page.screenshot({ path: join(SITE, `../photos-${name}.png`) });
    assert.equal(undone, 0, `${undone} of ${photos.length} photos without an answer`);
  });
}

// What somebody sees on a phone who opens the page Collages right after adding photos, and whose last piece was a scene
test('one line fills once until the scene is complete, and then the GIF is ready', async context => {
  const profile = mkdtempSync(join(tmpdir(), 'profile-'));
  const browser = await playwright.webkit.launchPersistentContext(profile, { viewport: { width: 390, height: 844 } });
  const server = await serve(() => SITE);
  closeAfter(context, browser, server, profile);
  const [page] = browser.pages();
  await page.addInitScript(() => { localStorage['beaker settings'] = '{"collage":{"kind":"Scene"}}'; });
  await page.goto(`${server.address}#photos`);
  await started(page);
  await add(page, photos.slice(0, 6));
  const seen = [];
  const isReady = () => seen.length > 0 && seen.at(-1)[1];
  for (let quiet = 0, end = Date.now() + 180_000; quiet < 20 && Date.now() < end; quiet = isReady() ? quiet + 1 : 0) {
    const shot = await page.screenshot({ clip: { x: 0, y: 760, width: 390, height: 40 } });
    seen.push(await page.evaluate(async shot => {
      if (!location.hash.startsWith('#collages')) location.hash = '#collages'; // New photos open the page Photos
      const picture = await createImageBitmap(await (await fetch(`data:image/png;base64,${shot}`)).blob());
      const canvas = new OffscreenCanvas(390, 40).getContext('2d');
      canvas.drawImage(picture, 0, 0);
      const isDark = (x, y) => canvas.getImageData(x, y, 1, 1).data[1] < 90;
      let length = 0;
      while (length < 390 && isDark(length, 33)) length++;
      return [length, isDark(320, 5)]; // The line above the tabs, and whether "Save" can be touched
    }, shot.toString('base64')));
    await page.waitForTimeout(50);
  }
  const lengths = seen.map(([length]) => length);
  // What moves along the line can cover a pixel or two at its end
  const falls = lengths.filter((length, k) => length < lengths[k - 1] - 3).length;
  const changes = seen.filter(([, ready], k) => k > 0 && ready !== seen[k - 1][1]).length;
  if (falls !== 1 || changes !== 1) await page.screenshot({ path: join(SITE, '../photos-line.png') });
  assert.ok(Math.max(...lengths) > 250, `${lengths}`);
  assert.deepEqual([falls, changes], [1, 1], JSON.stringify(seen));
});

// In a private window, WebKit stores neither photos nor models.
test('a private window finds the birds in photos that are added later, too', async context => {
  const browser = await playwright.webkit.launch();
  const server = await serve(() => SITE);
  closeAfter(context, browser, server);
  const page = await browser.newPage({ viewport: { width: 390, height: 844 } });
  const crashes = [];
  page.on('console', message => {
    if (message.text().includes('starting the worker again')) crashes.push(message.text());
  });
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
  await page.goto(`${server.address}#photos`);
  await started(page);
  const counts = [];
  // More than the ten crashes after which beaker gives up
  for (const some of [photos.slice(0, 6), photos.slice(6, 12)]) {
    await page.evaluate(() => { location.hash = '#photos'; });
    await add(page, some);
    const wanted = counts.length * 6 + 6;
    let count = 0;
    for (let wait = 0; wait < 180 && count < wanted; wait += 3) {
      await page.waitForTimeout(3000);
      count = await page.evaluate(() => analyzed.size);
    }
    counts.push(count);
  }
  if (counts[1] < 12) await page.screenshot({ path: join(SITE, '../photos-private.png') });
  assert.deepEqual(crashes, []);
  assert.deepEqual(counts, [6, 12]);
});

// The memory of a phone has room for one large photo at a time.
for (const what of ['Save', 'Cut']) {
  test(`a photo that waits for memory is shown after the order ${what}`, async context => {
    const browser = await playwright.chromium.launch();
    const server = await serve(() => SITE);
    closeAfter(context, browser, server);
    const page = await empty(await browser.newContext(), server.address, { hasLittleMemory: true });
    await begin(page);
    await page.evaluate(async () => {
      const size = [6000, 4000];
      const names = ['first.jpg', 'second.jpg', 'third.jpg'];
      const files = await Promise.all(names.map(async name => [name, await photo(name, 'red', { size })]));
      worker.postMessage(['files', files]);
    });
    await open(page, 1, ['first.jpg', 'second.jpg', 'third.jpg']);
    await answer(page, 1, 'Ended');
    const bird = { bbox: { x1: 1000, y1: 1000, x2: 5000, y2: 3000 }, confidence: 0.9 };
    const shot = path => ({
      photo: 0, path, relative: path, record: { photo: path, width: 6000, height: 4000, birds: [bird] }, birds: [0],
      stars: null, is_decided: false, species: null,
    });
    const cut = (path, number) => ({ number, path, width: 6000, index: 0, bird, has_round: false, has_cutout: false, with_joints: false, is_rest: false });
    const paths = ['first.jpg', 'third.jpg'];
    const orders = {
      Save: { plan: { what: 'Cutouts' }, shots: paths.map(shot), options: {} },
      Cut: { wants: { cuts: paths.map(cut), surveys: [] }, options: {} },
    };
    await order(page, 1, { [what]: orders[what] });
    await answer(page, 1, { Save: 'Saving', Cut: 'Cut' }[what]);
    // The second photo is asked for while the model looks at the others.
    const all = kind => page.evaluate(kind => told.map(({ answer }) => answer?.[kind]).filter(Boolean), kind);
    // A bird comes first as a round piece of its photo.
    const ends = {
      Save: () => all('Saved'),
      Cut: async () => (await all('Cut')).map(([, result]) => result).filter(({ Ok }) => !Ok?.[2]),
    }[what];
    const count = { Save: 1, Cut: paths.length }[what];
    let results = [];
    for (let asked = 0, wait = 0; results.length < count || (await all('Full')).length < asked; wait += 100) {
      assert.ok(wait < 40_000, `${what}: ${JSON.stringify(results)}, ${asked} photos were asked for`);
      if ((await all('Full')).length === asked && results.length < count) {
        await order(page, 1, { Full: [1, 'second.jpg', 300] });
        asked++;
      }
      await page.waitForTimeout(100);
      results = await ends();
    }
    assert.ok(results.every(result => 'Ok' in result), JSON.stringify(results));
  });
}
