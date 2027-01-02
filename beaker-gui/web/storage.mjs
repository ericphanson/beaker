// Tests that the site does not mix up photos or lose what somebody has decided, in the browsers named in BROWSERS. This
// needs no models.

import assert from 'node:assert/strict';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { after, afterEach, before, beforeEach, describe, test } from 'node:test';
import playwright from 'playwright';
import { again, answer, calm, choose, empty, fill, littleMemory, open, order, sample, SITE } from './orders.mjs';
import { serve } from './serve.mjs';

const [SHOT] = sample('Save').shots;

// Waits until this photo is in the list of those that are stored.
const isStored = (page, path) => page.waitForFunction(async path => {
  try {
    let folder = await navigator.storage.getDirectory();
    for (const name of ['beaker', 'gui']) folder = await folder.getDirectoryHandle(name);
    return (await (await (await folder.getFileHandle('photos.jsonl')).getFile()).text()).includes(JSON.stringify(path));
  } catch {
    return false; // Nothing is stored yet
  }
}, path);

// Adds photos of one color, each with this many bytes at the end, and returns the paths that beaker gives them.
const add = (page, names, color, more = 0) => page.evaluate(async ([names, color, more]) => {
  window.added = await Promise.all(names.map(name => photo(name, color, { more })));
  return beaker.add(added);
}, [names, color, more]);

// Waits until the worker says that all photos are stored, or that this many are not. A file has its full size some time before that.
const isCopied = (page, others = 0) => page.waitForFunction(others => {
  const own = told.findLast(({ own }) => own)?.own;
  const { paths, without_original } = JSON.parse(own ?? '{"paths":[]}');
  return paths.length > 0 && without_original === others;
}, others);

for (const name of (process.env.BROWSERS ?? 'chromium,webkit').split(',')) {
  describe(name, { timeout: 600_000 }, () => {
    let folder, context, server;
    before(async () => { server = await serve(() => SITE); });
    after(() => server.close());
    beforeEach(async () => {
      // Without a profile, WebKit stores no files
      folder = mkdtempSync(join(tmpdir(), 'profile-'));
      context = await playwright[name].launchPersistentContext(folder);
      // Chromium says that the connection is good, and then the page downloads models.
      await context.addInitScript(() => Object.defineProperty(navigator, 'connection', { value: undefined }));
    });
    afterEach(async () => {
      await context.close();
      rmSync(folder, { recursive: true });
    });

    test('to start anew deletes all but the settings, and downloads the site again', async t => {
      const log = [], own = await serve(() => SITE, 0, { log });
      t.after(() => own.close());
      const page = await context.newPage();
      const programs = () => log.splice(0).filter(({ path }) => path.endsWith('.wasm.zst')).map(({ status }) => status);
      const isKept = () => page.evaluate(async () => {
        const beaker = await (await navigator.storage.getDirectory()).getDirectoryHandle('beaker', { create: true });
        return beaker.getDirectoryHandle('old').then(() => true, () => false);
      });
      await page.goto(`${own.address}#species!settings`);
      await calm(page);
      assert.deepEqual(programs(), [200, 200]);
      await page.evaluate(async () => {
        localStorage.setItem('beaker settings', '{"size":"Large"}');
        const beaker = await (await navigator.storage.getDirectory()).getDirectoryHandle('beaker', { create: true });
        await beaker.getDirectoryHandle('old', { create: true });
      });
      assert(await isKept());
      const loaded = page.waitForEvent('load');
      await page.evaluate(() => { beaker.startAnew(); });
      await loaded;
      await calm(page);
      assert(!await isKept());
      assert.deepEqual(programs(), [200, 200]);
      assert.equal(await page.evaluate(() => location.hash + localStorage.getItem('beaker settings')), '{"size":"Large"}');
    });

    test('photos of the same name from two tabs are two photos', async () => {
      const tabs = await Promise.all([1, 2].map(() => context.newPage()));
      for (const page of tabs) {
        await page.goto(server.address);
        await calm(page);
      }
      const file = join(folder, 'image.jpg');
      for (const [k, path] of ['photos/image.jpg', 'photos/image (2).jpg'].entries()) {
        await tabs[k].bringToFront();
        writeFileSync(file, Buffer.alloc(100 + k));
        await (await choose(tabs[k]))([file]);
        await isStored(tabs[k], path);
      }
    });

    test('photos that are added before the program of the workers wait for it', async t => {
      let isBroken = true;
      const server = await serve(path => (isBroken && path.includes('beaker-work') ? null : SITE));
      t.after(() => server.close());
      const page = await context.newPage();
      // As on a slow phone, the first attempt to load that program fails before the GUI has started.
      await page.addInitScript(() => {
        const { instantiate } = WebAssembly;
        WebAssembly.instantiate = async (...details) => {
          const hasFailed = () => window.beaker && JSON.parse(beaker.program()).problem;
          while (!hasFailed()) await new Promise(resolve => requestAnimationFrame(resolve));
          return instantiate.apply(WebAssembly, details);
        };
      });
      await page.goto(server.address);
      // Until then, the page makes the tiles of the examples.
      await calm(page, ['program']);
      const tile = await page.evaluate(async () => {
        const pixels = await beaker.tile('examples/small/killdeer-197056501.webp', [100, 50, 400, 300], 40, 30);
        return [pixels.length, pixels[3], new Set(pixels).size];
      });
      assert.deepEqual(tile.slice(0, 2), [40 * 30 * 4, 255]);
      assert.ok(tile[2] > 50, `${tile[2]} values`);
      const file = join(folder, 'early.jpg');
      writeFileSync(file, Buffer.alloc(100));
      await (await choose(page, ['program']))([file]);
      isBroken = false;
      await isStored(page, 'photos/early.jpg');
    });

    test('a photo with the name of a removed one is another photo', async () => {
      const page = await empty(context, server.address);
      const colors = [];
      const photos = await page.evaluateHandle(() => Promise.all(['red', 'blue'].map((color, k) => photo('image.jpg', color, { more: k }))));
      for (const k of [0, 1]) {
        // The second photo comes while the worker still has the first one
        const [path] = await photos.evaluate(async (photos, k) => {
          const late = [];
          worker.postMessage = message => late.push(message);
          beaker.removeOwn([]);
          const paths = await beaker.add([photos[k]]);
          delete worker.postMessage;
          late.forEach(message => worker.postMessage(message));
          return paths;
        }, k);
        await open(page, k, [path]);
        await order(page, k, 'Full', [0, path, 300]);
        const [, [red, , blue]] = await answer(page, k, 'Full');
        colors.push([path, red > blue ? 'red' : 'blue']);
      }
      assert.deepEqual(colors, [['image.jpg', 'red'], ['image.jpg', 'blue']]);
    });

    test('half a copy of a photo is made whole when the photo is added again', async () => {
      const page = await empty(context, server.address);
      const keep = async () => {
        await open(page, 1, await add(page, ['image.jpg'], 'red', 3e6));
        await isCopied(page);
      };
      await keep();
      // As if the tab was closed while it was copied
      await page.evaluate(async () => {
        worker.terminate();
        const code = `onmessage = async () => {
          let folder = await navigator.storage.getDirectory();
          for (const name of ['beaker', 'gui', 'originals']) folder = await folder.getDirectoryHandle(name);
          for await (const file of folder.values()) {
            const access = await file.createSyncAccessHandle();
            access.truncate(1e6);
            access.close();
          }
          postMessage(0);
        }`;
        const cutter = new Worker(URL.createObjectURL(new Blob([code])));
        cutter.postMessage(0);
        await new Promise(resolve => { cutter.onmessage = resolve; });
      });
      await again(page);
      await open(page, 1, ['image.jpg']);
      await isCopied(page, 1);
      await keep();
      assert.deepEqual(await page.evaluate(() => originals()), [await page.evaluate(() => added[0].size)]);
    });

    test('photos that are stored can be opened after their card is gone', async () => {
      const page = await empty(context, server.address);
      const file = join(folder, 'image.jpg');
      const bytes = await page.evaluate(async () => [...await (await photo('image.jpg', 'red')).bytes()]);
      writeFileSync(file, Buffer.from(bytes));
      await page.setInputFiles('input', file);
      const [path] = await page.evaluate(() => {
        window.added = document.querySelector('input').files;
        return beaker.add(added);
      });
      await open(page, 1, [path]);
      await isCopied(page);
      rmSync(file);
      await order(page, 2, 'Full', [0, path, 300]);
      const [[, result]] = await answer(page, 2, 'Full');
      assert.ok(result.Ok, JSON.stringify(result));
    });

    test('photos appear before all of them are copied', async () => {
      const page = await empty(context, server.address);
      const paths = Array.from({ length: 8 }, (_, k) => `${k}.jpg`);
      await add(page, paths, 'red', 40e6);
      // How many are copied when the first one appears
      await page.evaluate(() => {
        window.copied = new Promise(resolve => {
          worker.addEventListener('message', () => {
            if (told.some(({ kind }) => kind === 'Read')) resolve(originals().then(sizes => sizes.filter(size => size > 40e6).length));
          });
        });
      });
      await open(page, 1, paths);
      const copied = await page.evaluate(() => copied);
      assert.ok(copied < paths.length, `${copied} are copied`);
    });

    test('files of a save that was stopped do not get into the next one', async () => {
      const page = await empty(context, server.address);
      const paths = Array.from({ length: 20 }, (_, k) => `${k}.jpg`);
      await add(page, paths, 'red', 20e6);
      const shot = path => fill(SHOT, { path, relative: path, record: { photo: path } });
      const save = paths => order(page, 1, 'Save', { shots: paths.map(shot) });
      await save(paths.slice(0, 5));
      await page.waitForFunction(() => told.some(({ kind, value }) => kind === 'Saving' && value.Saving?.done));
      await save(paths.slice(5, 10));
      await save(paths.slice(10));
      const made = await page.waitForFunction(() => told.find(({ made }) => made)?.made.files.map(({ name }) => name));
      assert.deepEqual(await made.jsonValue(), paths.slice(10));
    });

    test('a browser without storage still knows the decisions', async () => {
      const none = "{ value: () => Promise.reject(new Error('no storage')) }";
      const page = await empty(context, server.address, {
        'worker.js': text => `${text}\nObject.defineProperty(navigator.storage, 'getDirectory', ${none});`,
      });
      await open(page, 1, await add(page, ['image.jpg'], 'red'));
      await answer(page, 1, 'Known');
      await page.evaluate(() => beaker.append('decisions.jsonl', '{"photo":"image.jpg","stars":4}'));
      await open(page, 2, ['image.jpg']);
      const [[, entries]] = await answer(page, 2, 'Known');
      assert.equal(entries['image.jpg']?.stars, 4);
    });

    test('birds are cut out after the analysis was stopped', async t => {
      const line = { bits: 1e9, trip: 1 };
      const server = await serve(() => SITE, 0, { line });
      t.after(() => server.close());
      const areAsked = count => server.seen(log => log.filter(({ path }) => path.endsWith('.model')).length === count);
      const page = await empty(context, server.address, littleMemory);
      const [path] = await add(page, ['image.jpg'], 'red');
      await page.evaluate(() => beaker.programIsHere);
      line.bits = 1e6;
      await open(page, 1, [path], { may_download: true });
      await areAsked(1); // The detector
      const { wants: { cuts: [cut] } } = sample('Cut');
      await order(page, 1, 'Cut', { wants: { cuts: [fill(cut, { path })], surveys: [] } });
      await answer(page, 1, 'Cut');
      await order(page, 1, 'Stop', 1);
      await areAsked(2); // The model for cutouts
    });

    test('a page that nobody looks at may be closed by the phone', async () => {
      const page = await empty(context, server.address);
      // A photo is large from about 20 megapixels on, and one is noted while the worker has it.
      await page.evaluate(() => {
        window.noted = new Promise(resolve => {
          worker.addEventListener('message', ({ data }) => {
            if (!data.holds) return;
            const show = is => {
              Object.defineProperty(document, 'hidden', { value: !is, configurable: true });
              document.dispatchEvent(new Event('visibilitychange'));
              return JSON.parse(localStorage.getItem('beaker large photo')).path ?? null;
            };
            resolve([show(true), show(false), show(true)]);
          });
        });
      });
      const [path] = await page.evaluate(async () => beaker.add([await photo('large.jpg', 'red', { size: [6000, 4000] })]));
      await order(page, 1, 'Full', [0, path, 300]);
      assert.deepEqual(await page.evaluate(() => noted), [path, null, path]);
    });
  });
}
