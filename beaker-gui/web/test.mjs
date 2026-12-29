// Tests how the built site loads on GitHub Pages, in the browsers named in BROWSERS (default: all three of Playwright).

import assert from 'node:assert/strict';
import { cpSync, mkdtempSync, readdirSync, readFileSync, renameSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { after, before, describe, test } from 'node:test';
import playwright from 'playwright';
import { serve } from './serve.mjs';

const BUILT = join(import.meta.dirname, '../../target/site');
const temporary = mkdtempSync(join(tmpdir(), 'site-'));
after(() => rmSync(temporary, { recursive: true }));

// The site with a preview, as scripts/pages.py assembles it. `title` marks a version, whose files have a new directory.
function assemble(title) {
  const site = join(temporary, title);
  for (const [folder, name] of [[site, title], [join(site, 'pr/12'), `${title} preview`]]) {
    cpSync(BUILT, folder, { recursive: true, filter: path => !path.endsWith('/models') });
    const old = readdirSync(folder).find(name => name.startsWith('app-'));
    const app = `app-${name.replace(' ', '')}`;
    renameSync(join(folder, old), join(folder, app));
    const page = readFileSync(join(folder, 'index.html'), 'utf8').replaceAll(old, app);
    writeFileSync(join(folder, 'index.html'), page.replace('<title>Beaker', `<title>${name}`));
  }
  return site;
}
const versions = ['one', 'two', 'three'].map(assemble);

for (const name of (process.env.BROWSERS ?? 'chromium,firefox,webkit').split(',')) {
  describe(name, () => {
    let browser, context, page, server, site;
    const log = [];
    before(async () => {
      browser = await playwright[name].launch();
      context = await browser.newContext();
      site = () => versions[0];
      server = await serve(path => site(path), 0, { log });
      page = await context.newPage();
    });
    after(async () => {
      await browser.close();
      server.close();
    });
    // Returns the title
    const open = async path => {
      await page.goto(server.address + path);
      await page.waitForFunction(() => crossOriginIsolated);
      return page.title();
    };
    const directories = () => page.evaluate(async () => {
      const names = [];
      for (const cache of await caches.keys()) {
        for (const { url } of await (await caches.open(cache)).keys()) names.push(url.match(/(app|ort)-[^/]+/)?.[0]);
      }
      return [...new Set(names)].filter(Boolean).sort();
    });

    test('the first visit gets threads', async () => {
      assert.equal(await open(''), 'one');
      assert.equal(await page.evaluate(() => new SharedArrayBuffer(8).byteLength), 8);
    });

    test('the program is downloaded once, in the smaller file', async () => {
      await page.waitForFunction(() => window.started);
      const programs = log.map(({ path }) => path).filter(path => path.includes('.wasm'));
      assert.deepEqual(programs, ['app-one/beaker-gui_bg.wasm.zst']);
    });

    test('the program is found without the smaller file, too', async () => {
      const server = await serve(path => (path.endsWith('.zst') ? temporary : versions[0]));
      const page = await (await browser.newContext()).newPage();
      await page.goto(server.address);
      await page.waitForFunction(() => crossOriginIsolated && window.started);
      await page.context().close();
      server.close();
    });

    test('a preview has its own service worker', async () => {
      assert.equal(await open('pr/12/'), 'one preview');
      const worker = await page.evaluate(() => navigator.serviceWorker.controller.scriptURL);
      assert.equal(worker, `${server.address}pr/12/sw.js`);
      assert.equal(await open('pr/12'), 'one preview');
      await page.waitForFunction(() => window.started); // Else its files are not kept
    });

    // The page tells the service worker that it has started, and that takes a moment.
    const keeps = async expected => {
      let kept;
      for (let wait = 0; wait < 5000; wait += 100) {
        kept = (await directories()).filter(name => name.startsWith('app-'));
        if (kept.join() === expected.join()) return;
        await page.waitForTimeout(100);
      }
      assert.deepEqual(kept, expected);
    };

    test('a version that does not arrive is not used without a network', async () => {
      assert.equal(await open(''), 'one');
      await page.waitForFunction(() => window.started);
      await keeps(['app-one', 'app-onepreview']);
      // The connection breaks after index.html.
      site = path => (path.includes('app-two') ? null : versions[1]);
      await page.waitForTimeout(5000); // See `fresh` in sw.js
      assert.equal(await open(''), 'two');
      await page.waitForFunction(() => document.getElementById('loading')?.textContent.includes('cannot start'));
      site = () => null;
      assert.equal(await open(''), 'one');
      await page.waitForFunction(() => window.started);
      site = () => versions[0];
      await page.waitForTimeout(5000);
    });

    test('a new version is there on the next visit, and the old one stays for other tabs', async () => {
      const other = await context.newPage();
      await other.goto(server.address);
      // The first request for each file reaches a server that does not have the new version yet
      const asked = new Set();
      site = path => versions[path.includes('app-two') && asked.size < asked.add(path).size ? 0 : 1];
      await page.waitForTimeout(5000); // See `fresh` in sw.js
      const loads = [];
      page.on('domcontentloaded', () => loads.push(page.url()));
      assert.equal(await open(''), 'two');
      await page.waitForFunction(() => window.started);
      assert.equal(loads.length, 1);
      assert.equal(await open('pr/12/'), 'two preview');
      await page.waitForFunction(() => window.started);
      const both = ['app-one', 'app-onepreview', 'app-two', 'app-twopreview'];
      await keeps(both);
      await open('');
      await page.waitForFunction(() => window.started);
      await keeps(both);
      site = () => versions[2];
      await page.waitForTimeout(5000);
      for (const [path, title] of [['', 'three'], ['pr/12/', 'three preview']]) {
        assert.equal(await open(path), title);
        await page.waitForFunction(() => window.started);
      }
      await keeps(['app-three', 'app-threepreview', 'app-two', 'app-twopreview']);
      await other.close();
    });

    test('without a network the site still starts', async () => {
      server.close();
      assert.equal(await open(''), 'three');
      await page.waitForFunction(() => window.started);
      assert.equal(await open('pr/12/'), 'three preview');
    });
  });

  // Counts do not depend on the machine, and the time has room for slow ones: it is about 1 ms. Firefox has no WebGL without
  // a screen.
  test(`${name} does little for each frame of a scroll`, { skip: name === 'firefox' }, async () => {
    const browser = await playwright[name].launch();
    const server = await serve(() => versions[0]);
    const page = await (await browser.newContext({ viewport: { width: 390, height: 844 } })).newPage();
    // As in Safari and Firefox. Chromium says that the connection is good, and then the download of the models begins.
    await page.addInitScript(() => Object.defineProperty(navigator, 'connection', { value: undefined }));
    await page.goto(`${server.address}?frames#photos`);
    await page.waitForFunction(() => crossOriginIsolated && window.started);
    await page.waitForTimeout(3000); // The first tiles
    await page.mouse.move(200, 400);
    // Down and up again, which is about 60 tiles
    for (let k = 0; k < 160; k++) {
      await page.mouse.wheel(0, k < 80 ? 30 : -30);
      await page.waitForTimeout(16);
    }
    await page.waitForFunction(() => beaker.report().frames, null, { timeout: 10000 });
    const { frames, draws, bytes, pixels, work } = await page.evaluate(() => beaker.report());
    console.log(name, JSON.stringify({ frames, draws, bytes, pixels, work }));
    assert.ok(draws.worst < 60, `${draws.worst} draw calls in a frame`);
    assert.ok(bytes.worst < 150_000, `${bytes.worst} bytes of triangles in a frame`);
    assert.ok(pixels.worst < 200_000, `${pixels.worst} pixels uploaded in a frame`);
    assert.ok(work.median < 10, `${work.median} ms for a frame`);
    const { antialias } = await page.evaluate(() => document.getElementById('beaker').getContext('webgl2').getContextAttributes());
    assert.equal(antialias, false);
    await page.waitForTimeout(1000);
    const rested = await page.evaluate(() => beaker.report().drawn);
    await page.waitForTimeout(1000);
    assert.equal(await page.evaluate(() => beaker.report().drawn), rested, 'draws while nothing changes');
    await browser.close();
    server.close();
  });

  test(`${name} starts without service workers, too`, async () => {
    const browser = await playwright[name].launch();
    const server = await serve(() => versions[0]);
    const page = await (await browser.newContext({ serviceWorkers: 'block' })).newPage();
    await page.goto(server.address);
    await page.waitForFunction(() => window.started);
    assert.equal(await page.evaluate(() => crossOriginIsolated), false);
    await browser.close();
    server.close();
  });
}
