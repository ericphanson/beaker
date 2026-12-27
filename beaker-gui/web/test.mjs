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
const versions = [assemble('one'), assemble('two')];

for (const name of (process.env.BROWSERS ?? 'chromium,firefox,webkit').split(',')) {
  describe(name, () => {
    let browser, context, page, server, site;
    before(async () => {
      browser = await playwright[name].launch();
      context = await browser.newContext();
      site = () => versions[0];
      server = await serve(path => site(path));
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

    test('a preview has its own service worker', async () => {
      assert.equal(await open('pr/12/'), 'one preview');
      const worker = await page.evaluate(() => navigator.serviceWorker.controller.scriptURL);
      assert.equal(worker, `${server.address}pr/12/sw.js`);
      assert.equal(await open('pr/12'), 'one preview');
    });

    test('a new version is there on the next visit, and the old files are gone', async () => {
      assert.equal(await open(''), 'one');
      await page.waitForFunction(() => window.started);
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
      const kept = (await directories()).filter(name => name.startsWith('app-'));
      assert.deepEqual(kept, ['app-two', 'app-twopreview']);
    });

    test('without a network the site still starts', async () => {
      server.close();
      assert.equal(await open(''), 'two');
      await page.waitForFunction(() => window.started);
      assert.equal(await open('pr/12/'), 'two preview');
    });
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
