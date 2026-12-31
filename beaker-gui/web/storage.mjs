// Tests that the site does not mix up photos or lose what somebody has decided, in the browsers named in BROWSERS. This
// needs no models.

import assert from 'node:assert/strict';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { after, afterEach, before, beforeEach, describe, test } from 'node:test';
import playwright from 'playwright';
import { answer, begin, empty, open, order, SITE, started } from './orders.mjs';
import { serve } from './serve.mjs';

const shot = path => ({
  photo: 0, path, relative: path, record: { photo: path }, birds: [], stars: null, is_decided: false, species: null,
});

for (const name of (process.env.BROWSERS ?? 'chromium,webkit').split(',')) {
  describe(name, { timeout: 300_000 }, () => {
    let folder, context, server;
    before(async () => { server = await serve(() => SITE); });
    after(() => server.close());
    beforeEach(async () => {
      // Without a profile, WebKit stores no files
      folder = mkdtempSync(join(tmpdir(), 'profile-'));
      context = await playwright[name].launchPersistentContext(folder);
    });
    afterEach(async () => {
      await context.close();
      rmSync(folder, { recursive: true });
    });

    test('to start anew deletes all but the settings, and downloads the site again', async t => {
      const log = [], own = await serve(() => SITE, 0, { log });
      t.after(() => own.close());
      const page = await context.newPage();
      const ready = () => page.waitForFunction(() => crossOriginIsolated && window.started && !beaker.program());
      const programs = () => log.splice(0).filter(({ path }) => path.endsWith('.wasm.zst')).map(({ status }) => status);
      const isKept = () => page.evaluate(async () => {
        const beaker = await (await navigator.storage.getDirectory()).getDirectoryHandle('beaker');
        return beaker.getDirectoryHandle('old').then(() => true, () => false);
      });
      await page.goto(`${own.address}#species!settings`);
      await ready();
      assert.deepEqual(programs(), [200, 200]);
      await page.evaluate(async () => {
        localStorage.setItem('beaker settings', '{"size":"Large"}');
        const beaker = await (await navigator.storage.getDirectory()).getDirectoryHandle('beaker');
        await beaker.getDirectoryHandle('old', { create: true });
      });
      assert(await isKept());
      const loaded = page.waitForEvent('load');
      await page.evaluate(() => { beaker.startAnew(); });
      await loaded;
      await ready();
      assert(!await isKept());
      assert.deepEqual(programs(), [200, 200]);
      assert.equal(await page.evaluate(() => location.hash + localStorage.getItem('beaker settings')), '{"size":"Large"}');
    });

    test('photos of the same name from two tabs are two photos', async () => {
      const tabs = [];
      for (let k = 0; k < 2; k++) {
        const page = await context.newPage();
        await page.goto(server.address);
        await started(page);
        tabs.push(page);
      }
      const paths = [];
      for (const [k, page] of tabs.entries()) {
        const chooser = page.waitForEvent('filechooser');
        await page.evaluate(() => { window.picked = beaker.pick(false); });
        const buffer = Buffer.alloc(100 + k);
        await (await chooser).setFiles({ name: 'image.jpg', mimeType: 'image/jpeg', buffer });
        paths.push(...await page.evaluate(() => picked));
        await page.evaluate(path => beaker.order(JSON.stringify([99, {
          Open: { paths: [path], options: {}, failed: [], may_download: false, is_first: true, run: 1 },
        }])), paths.at(-1));
        await page.waitForTimeout(1000); // Until it is stored
      }
      assert.deepEqual(paths, ['image.jpg', 'image (2).jpg']);
    });

    test('photos that are added before the program of the workers wait for it', async () => {
      let isBroken = true;
      const server = await serve(path => (isBroken && path.includes('beaker-work') ? null : SITE));
      const page = await context.newPage();
      await page.goto(server.address);
      await page.waitForFunction(() => crossOriginIsolated && window.started && JSON.parse(beaker.program()).problem);
      // Until then, the page makes the tiles of the examples.
      const tile = await page.evaluate(async () => {
        const pixels = await beaker.tile('examples/small/killdeer-197056501.webp', [100, 50, 400, 300], 40, 30);
        return [pixels.length, pixels[3], new Set(pixels).size];
      });
      assert.deepEqual(tile.slice(0, 2), [40 * 30 * 4, 255]);
      assert.ok(tile[2] > 50, `${tile[2]} values`);
      const chooser = page.waitForEvent('filechooser');
      await page.evaluate(() => { window.picked = beaker.pick(false); });
      await (await chooser).setFiles({ name: 'early.jpg', mimeType: 'image/jpeg', buffer: Buffer.alloc(100) });
      await page.evaluate(async () => beaker.order(JSON.stringify([99, {
        Open: { paths: await picked, options: {}, failed: [], may_download: false, is_first: true, run: 1 },
      }])));
      isBroken = false;
      await page.waitForFunction(() => !beaker.program());
      await page.waitForFunction(async () => {
        try {
          let folder = await navigator.storage.getDirectory();
          for (const name of ['beaker', 'gui']) folder = await folder.getDirectoryHandle(name);
          return (await (await (await folder.getFileHandle('photos.jsonl')).getFile()).text()).includes('early.jpg');
        } catch {
          return false; // Nothing is stored yet
        }
      });
      server.close();
    });

    test('a photo with the name of a removed one is another photo', async () => {
      const page = await empty(context, server.address);
      await begin(page);
      const colors = [];
      for (const [k, color] of ['red', 'blue'].entries()) {
        await page.evaluate(async ([k, color]) => {
          worker.postMessage(['files', [['image.jpg', await photo('image.jpg', color, { more: k })]]]);
        }, [k, color]);
        await open(page, k, ['image.jpg']);
        await order(page, k, { Full: [0, 'image.jpg', 300] });
        const [, [red, , blue]] = await answer(page, k, 'Full');
        colors.push(red > blue ? 'red' : 'blue');
        await page.evaluate(() => worker.postMessage(['removeOwn']));
      }
      assert.deepEqual(colors, ['red', 'blue']);
    });

    test('half a copy of a photo is made whole when the photo is added again', async () => {
      const page = await empty(context, server.address);
      const add = async () => {
        await begin(page);
        await page.evaluate(async () => {
          window.image ??= await photo('image.jpg', 'red', { more: 3e6 });
          worker.postMessage(['files', [['image.jpg', image]]]);
        });
        await open(page, 1, ['image.jpg']);
        await answer(page, 1, 'Ended');
        await page.waitForFunction(async () => (await originals())[0] === image.size, null, { timeout: 10_000 });
      };
      await add();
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
      await begin(page);
      await open(page, 1, ['image.jpg']);
      await page.waitForFunction(() => told.some(({ own }) => own && JSON.parse(own).without_original === 1), null, { timeout: 10_000 });
      await add();
    });

    test('photos that are stored can be opened after their card is gone', async () => {
      const page = await empty(context, server.address);
      const path = join(folder, 'image.jpg');
      const bytes = await page.evaluate(async () => [...await (await photo('image.jpg', 'red')).bytes()]);
      writeFileSync(path, Buffer.from(bytes));
      await page.setInputFiles('input', path);
      await begin(page);
      await page.evaluate(() => {
        window.image = document.querySelector('input').files[0];
        worker.postMessage(['files', [['image.jpg', image]]]);
      });
      await open(page, 1, ['image.jpg']);
      await answer(page, 1, 'Ended');
      await page.waitForFunction(async () => (await originals())[0] === image.size);
      rmSync(path);
      await order(page, 2, { Full: [0, 'image.jpg', 300] });
      const [[, result]] = await answer(page, 2, 'Full');
      assert.ok(result.Ok, JSON.stringify(result));
    });

    test('photos appear before all of them are copied', async () => {
      const page = await empty(context, server.address);
      await begin(page);
      const paths = Array.from({ length: 8 }, (_, k) => `${k}.jpg`);
      await page.evaluate(async paths => {
        const all = await Promise.all(paths.map(path => photo(path, 'red', { more: 40e6 })));
        // How many are copied when the first one appears
        window.copied = new Promise(resolve => {
          window.hears = answer => {
            if (answer?.Read) resolve(originals().then(sizes => sizes.filter(size => size > 40e6).length));
          };
        });
        worker.postMessage(['files', all.map(file => [file.name, file])]);
      }, paths);
      await open(page, 1, paths);
      const copied = await page.evaluate(() => copied);
      assert.ok(copied < paths.length, `${copied} are copied`);
    });

    test('files of a save that was stopped do not get into the next one', async () => {
      const page = await empty(context, server.address);
      await begin(page);
      const paths = Array.from({ length: 20 }, (_, k) => `${k}.jpg`);
      await page.evaluate(async paths => {
        const all = await Promise.all(paths.map(path => photo(path, 'red', { more: 20e6 })));
        worker.postMessage(['files', all.map(file => [file.name, file])]);
      }, paths);
      const save = paths => order(page, 1, { Save: { plan: {}, shots: paths.map(shot), options: {} } });
      await save(paths.slice(0, 5));
      await page.waitForFunction(() => told.some(({ answer }) => answer?.Saving?.Saving?.done));
      await save(paths.slice(5, 10));
      await save(paths.slice(10));
      await page.waitForFunction(() => told.some(({ made }) => made));
      const names = await page.evaluate(() => told.find(({ made }) => made).made.files.map(file => file.name));
      assert.deepEqual(names, paths.slice(10));
    });

    test('a browser without storage still knows the decisions', async () => {
      const none = "{ value: () => Promise.reject(new Error('no storage')) }";
      const before = `Object.defineProperty(navigator.storage, 'getDirectory', ${none});`;
      const page = await empty(context, server.address, { before });
      await begin(page);
      await page.evaluate(async () => {
        worker.postMessage(['files', [['image.jpg', await photo('image.jpg', 'red')]]]);
      });
      await open(page, 1, ['image.jpg']);
      await answer(page, 1, 'Known');
      await page.evaluate(() => worker.postMessage(['append', 'decisions.jsonl', '{"photo":"image.jpg","stars":4}']));
      await open(page, 2, ['image.jpg']);
      const [[, entries]] = await answer(page, 2, 'Known');
      assert.equal(entries['image.jpg']?.stars, 4);
    });

    test('birds are cut out after the analysis was stopped', async t => {
      // A slow server for the models
      const asked = [];
      const models = createServer((request, response) => {
        asked.push(request.url);
        response.writeHead(200, { 'Access-Control-Allow-Origin': '*', 'Access-Control-Allow-Headers': '*' });
        const drip = setInterval(() => response.write(Buffer.alloc(10_000)), 50);
        response.on('close', () => clearInterval(drip));
      });
      await new Promise(resolve => models.listen(0, '127.0.0.1', resolve));
      t.after(() => {
        models.closeAllConnections();
        models.close();
      });
      const page = await empty(context, server.address, { hasLittleMemory: true });
      await begin(page, { models: `http://localhost:${models.address().port}/` });
      await page.evaluate(async () => {
        worker.postMessage(['files', [['image.jpg', await photo('image.jpg', 'red')]]]);
      });
      await open(page, 1, ['image.jpg'], { may_download: true });
      const until = async (is, what) => {
        for (let wait = 0; !is(); wait += 100) {
          assert.ok(wait < 10_000, what);
          await page.waitForTimeout(100);
        }
      };
      await until(() => asked.length === 1, `the detector is downloaded: ${asked}`);
      const bird = { bbox: { x1: 50, y1: 50, x2: 250, y2: 150 }, confidence: 0.9 };
      const cut = { number: 0, path: 'image.jpg', width: 300, index: 0, bird, has_round: false };
      await order(page, 1, { Cut: { cuts: [cut], options: {} } });
      await answer(page, 1, 'Cut');
      await order(page, 1, { Stop: 1 });
      await until(() => asked.length === 2, 'the model for cutouts is downloaded');
    });

    test('a page that nobody looks at may be closed by the phone', async () => {
      await context.addInitScript(() => {
        const Real = Worker;
        window.workers = [];
        window.Worker = class extends Real {
          constructor(...details) {
            super(...details);
            workers.push(this);
          }
        };
      });
      const page = await context.newPage();
      await page.goto(server.address);
      await started(page);
      const noted = await page.evaluate(() => {
        const show = is => {
          Object.defineProperty(document, 'hidden', { value: !is, configurable: true });
          document.dispatchEvent(new Event('visibilitychange'));
          return JSON.parse(localStorage.getItem('beaker large photo')).path;
        };
        workers[0].onmessage({ data: { holds: 'large.jpg' } });
        return [show(true), show(false), show(true)];
      });
      assert.deepEqual(noted, ['large.jpg', null, 'large.jpg'].map(path => path ?? undefined));
    });
  });
}
