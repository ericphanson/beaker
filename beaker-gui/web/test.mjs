// Tests how the built site loads on GitHub Pages, in the browsers named in BROWSERS (default: all three of Playwright).

import assert from 'node:assert/strict';
import { appendFileSync, cpSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, renameSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { after, before, describe, test } from 'node:test';
import { pathToFileURL } from 'node:url';
import playwright from 'playwright';
import { calm, CLOCK, frames, later, SITE } from './orders.mjs';
import { press } from './controls.mjs';
import { serve } from './serve.mjs';

const temporary = mkdtempSync(join(tmpdir(), 'site-'));
after(() => rmSync(temporary, { recursive: true }));

// The site with a preview, as scripts/pages.py assembles it. `title` marks a version, whose files have a new directory.
function assemble(title) {
  const site = join(temporary, title);
  for (const [folder, name] of [[site, title], [join(site, 'pr/12'), `${title} preview`]]) {
    cpSync(SITE, folder, { recursive: true, filter: path => !path.endsWith('/models') });
    const old = readdirSync(folder).find(name => name.startsWith('app-'));
    const app = `app-${name.replace(' ', '')}`;
    renameSync(join(folder, old), join(folder, app));
    let page = readFileSync(join(folder, 'index.html'), 'utf8').replaceAll(old, app).replace('<title>Beaker', `<title>${name}`);
    if (title === 'one') { // Up to beaker 0.8, what runs the models was in a directory with this name
      mkdirSync(join(folder, 'ort-one'));
      writeFileSync(join(folder, 'ort-one/helper.js'), '');
      page += '<!-- ort-one -->';
    }
    writeFileSync(join(folder, 'index.html'), page);
    appendFileSync(join(folder, 'sw.js'), CLOCK);
  }
  return site;
}
const versions = ['one', 'two', 'three'].map(assemble);

// The colors of a part of the page.
async function look(page, clip) {
  const shot = await page.screenshot({ clip });
  return page.evaluate(async shot => {
    const picture = await createImageBitmap(await (await fetch(`data:image/png;base64,${shot}`)).blob());
    const canvas = new OffscreenCanvas(64, 8).getContext('2d');
    canvas.imageSmoothingQuality = 'high';
    canvas.drawImage(picture, 0, 0, 64, 8);
    return [...canvas.getImageData(0, 0, 64, 8).data];
  }, shot.toString('base64'));
}
const differs = (one, other) => Math.max(...one.map((value, k) => Math.abs(value - other[k])));

// As in Safari and Firefox. Chromium says that the connection is good, and then beaker downloads models, which are not here.
const saysNothing = () => Object.defineProperty(navigator, 'connection', { value: undefined });

for (const name of (process.env.BROWSERS ?? 'chromium,firefox,webkit').split(',')) {
  describe(name, { timeout: 600_000 }, () => {
    let browser, context, page, server, site;
    const log = [];
    const newContext = async options => {
      const context = await browser.newContext(options);
      await context.addInitScript(saysNothing);
      return context;
    };
    before(async () => {
      browser = await playwright[name].launch();
      context = await newContext();
      site = () => versions[0];
      server = await serve(path => site(path), 0, { log });
      page = await context.newPage();
    });
    after(async () => {
      await browser.close();
      server.close();
    });
    // For a test that needs a site or a browser of its own. `settings` are those of the last visit.
    const visit = async (t, { find = () => versions[0], settings, path = '', clock, ...options } = {}) => {
      const log = [], server = await serve(find, 0, { log, hold: options.hold });
      const page = await (await newContext(options)).newPage();
      t.after(async () => {
        await page.context().close();
        server.close();
      });
      if (settings) await page.addInitScript(settings => { localStorage['beaker settings'] = settings; }, JSON.stringify(settings));
      if (clock) await page.clock.install();
      await page.goto(server.address + path);
      return { page, log, server };
    };

    // Returns the title
    const open = async path => {
      await page.goto(server.address + path);
      await page.waitForFunction(() => crossOriginIsolated);
      return page.title();
    };
    // Waits until the service worker keeps the files of these versions. The page tells it that it has started, and that takes a moment.
    const keeps = async expected => {
      const kept = () => page.evaluate(async () => {
        const names = [];
        for (const cache of await caches.keys()) {
          for (const { url } of await (await caches.open(cache)).keys()) names.push(url.match(/app-[^/]+/)?.[0]);
        }
        return [...new Set(names)].filter(Boolean).sort();
      });
      for (let k = 0; k < 600 && String(await kept()) !== String(expected); k++) await frames(page, 1);
      assert.deepEqual(await kept(), expected);
    };

    test('the first visit gets threads, and each program once, in the smaller file, that of the workers last', async () => {
      assert.equal(await open(''), 'one');
      assert.equal(await page.evaluate(() => new SharedArrayBuffer(8).byteLength), 8);
      await calm(page);
      const programs = log.filter(({ path }) => path.includes('.wasm'));
      const names = ['app-one/beaker-gui_bg.wasm.zst', 'app-one/beaker-work_bg.wasm.zst'];
      assert.deepEqual(programs.map(({ path }) => path), names);
      assert.ok(programs[1].start >= programs[0].end, 'they share the connection');
    });

    test('a sheet closes when its file is downloaded', async () => {
      await page.evaluate(() => { location.hash = '#collages!about'; });
      const [file] = await Promise.all([page.waitForEvent('download'), page.evaluate(() => {
        beaker.back();
        beaker.download('birds.txt', 'text/plain', new Uint8Array(3));
      })]);
      assert.equal(file.suggestedFilename(), 'birds.txt');
      await page.waitForFunction(() => !location.hash.includes('!'));
    });

    // Playwright's Firefox cannot draw without a screen.
    test('more letters and the list of species arrive when they are needed', { skip: name === 'firefox' }, async () => {
      const more = () => log.map(({ path }) => path.split('/').pop()).filter(path => /ttf|txt/.test(path)).sort();
      await page.evaluate(() => { location.hash = '#species!find'; });
      await calm(page);
      await page.keyboard.type('Café');
      await calm(page);
      const lists = ['families.txt.zst', 'species.txt.zst', 'traits.txt.zst'];
      assert.deepEqual(more(), lists);
      await page.keyboard.type(' Ωμέγα');
      await calm(page);
      assert.deepEqual(more(), ['Literata-Italic.ttf.zst', 'Literata.ttf.zst', 'SourceSans3.ttf.zst', ...lists]);
    });

    test('"Drop to open" disappears when something is dropped', { skip: name === 'firefox' }, async t => {
      const { page } = await visit(t, { path: '#photos' });
      const top = async but => {
        await calm(page, but);
        return (await page.screenshot({ clip: { x: 0, y: 0, width: 600, height: 50 } })).toString('base64');
      };
      const before = await top();
      const dataTransfer = await page.evaluateHandle(() => new DataTransfer());
      for (const type of ['dragenter', 'dragover']) await page.dispatchEvent('canvas', type, { dataTransfer });
      assert.notEqual(await top(['frame']), before); // While somebody holds a file, egui always wants another frame
      await page.dispatchEvent('canvas', 'drop', { dataTransfer });
      assert.equal(await top(), before);
    });

    test('species are in the same order when the list of families arrives late', { skip: name === 'firefox' }, async t => {
      const viewport = { width: 1280, height: 800 };
      const isList = path => path.includes('families');
      // The photos, because the birds at the top move
      const photos = page => look(page, { x: 0, y: 560, width: 1280, height: 180 });
      const first = await visit(t, { viewport });
      await calm(first.page);
      const usual = await photos(first.page);
      assert.ok(new Set(usual).size > 30, 'there are no birds');

      // The page is drawn before the list is here.
      let arrive;
      const arrives = new Promise(resolve => { arrive = resolve; });
      const soon = await visit(t, { viewport, hold: path => isList(path) && arrives });
      await calm(soon.page, ['families.txt', 'program']);
      arrive();
      await calm(soon.page);
      // Either the page or a worker makes the small pictures, which are slightly different.
      assert.ok(differs(usual, await photos(soon.page)) < 30, 'another order if the list comes soon');

      // The connection breaks, so birds don't wait for the list any more.
      let isBroken = true;
      const late = await visit(t, { viewport, clock: true, find: path => (isBroken && isList(path) ? null : versions[0]) });
      await calm(late.page, ['program']);
      const without = await photos(late.page);
      assert.ok(new Set(without).size > 30, 'the birds still wait');
      // Nothing moves while somebody is further down.
      await late.page.mouse.move(219, 600); // Between two birds, because the one below the pointer looks different
      await late.page.mouse.wheel(0, 300);
      await calm(late.page, ['program']);
      const before = await photos(late.page);
      isBroken = false;
      await late.page.clock.fastForward(5000);
      await calm(late.page);
      assert.ok(differs(before, await photos(late.page)) < 4, 'birds change their places while somebody looks at them');
      await late.page.mouse.click(246, 53); // "Species" leads to the top
      await calm(late.page);
      const now = await photos(late.page);
      assert.ok(differs(without, now) > 30, 'the order is the same without the list, so this tests nothing');
      assert.ok(differs(usual, now) < 30, 'another order if the list comes late');
    });

    test('a collage downloads its background and its font, which stay without a network', { skip: name === 'firefox' }, async t => {
      const collage = { paper: { Picture: 'night' }, title: 'Herons', lettering: { font: 'script' } };
      const { page, log, server } = await visit(t, { settings: { collage } });
      const files = pattern => log.map(({ path }) => path).filter(path => pattern.test(path)).map(path => path.split('/').pop()).sort();
      const pictures = /^backgrounds.*(?<!\/previews\.webp)$/; // The tile of the design Scene needs the file with all small pictures
      const fonts = /^fonts/;
      await calm(page);
      assert.deepEqual([files(pictures), files(fonts)], [[], []]);
      await page.evaluate(() => { location.hash = '#collages'; });
      await calm(page);
      assert.deepEqual([files(pictures), files(fonts)], [['night.webp'], ['script.ttf.zst']]);
      // The list of all backgrounds has small pictures, and those further down wait until somebody scrolls there.
      const small = /^backgrounds.*\/small\//;
      assert.deepEqual(files(small), []);
      await page.evaluate(() => { location.hash = '#collages/backgrounds'; });
      await calm(page);
      const count = files(small).length, all = readdirSync(join(versions[0], readdirSync(versions[0]).find(name => name.startsWith('backgrounds')), 'small')).length;
      assert.ok(count > 0 && count < all, `${count} of ${all} small pictures`);
      server.close();
      await page.goto(`${server.address}#collages`);
      await page.reload();
      await calm(page);
      assert.deepEqual(await page.evaluate(() => [beaker.background('night'), beaker.font('script')].map(Boolean)), [true, true]);
    });

    test('an animation that is saved as a web page fits a phone, and asks for nothing', { skip: name === 'firefox' }, async t => {
      const options = { viewport: { width: 390, height: 760 }, hasTouch: true };
      const settings = { collage: { kind: 'Scene' } };
      const { page } = await visit(t, { ...options, path: '#collages', settings, reducedMotion: 'reduce' });
      await calm(page);
      page.hasTouch = true;
      await press(page, 'Button', 'Save');
      await press(page, 'RadioButton', 'Web page');
      await press(page, 'Button', 'Make the page');
      await calm(page);
      const [download] = await Promise.all([page.waitForEvent('download'), press(page, 'Button', 'Download')]);
      assert.match(download.suggestedFilename(), /\.html$/);
      const file = join(temporary, `${name}.html`);
      await download.saveAs(file);

      const saved = await (await browser.newContext(options)).newPage();
      t.after(() => saved.context().close());
      const asked = [], errors = [];
      saved.on('request', request => asked.push(request.url().slice(0, 100)));
      saved.on('pageerror', error => errors.push(String(error)));
      await saved.goto(pathToFileURL(file).href);
      const its = await saved.evaluate(async () => {
        const canvas = document.querySelector('canvas');
        await canvas.beaker.ready;
        return { page: document.documentElement.scrollWidth, canvas: canvas.clientWidth, text: canvas.getAttribute('aria-label') };
      });
      assert.deepEqual([its.page, its.canvas], [390, 390]);
      assert.match(its.text, /^Animation of \d+ birds: /);
      const shown = new Set(await look(saved, { x: 50, y: 50, width: 290, height: 290 }));
      assert.ok(shown.size > 30, `it only has ${shown.size} colors`);
      assert.equal(asked.filter(url => !/^(data|blob):/.test(url)).length, 1, asked.join('\n'));
      assert.deepEqual(errors, []);
    });

    // Firefox has no WebGL without a screen.
    test('a scroll needs little work for each frame, and nothing is drawn while nothing changes', { skip: name === 'firefox' }, async t => {
      const { page } = await visit(t, { viewport: { width: 390, height: 844 }, path: '?frames#photos' });
      await calm(page);
      await page.mouse.move(200, 400);
      // Down and up again, which is about 60 tiles
      for (let k = 0; k < 80; k++) {
        await page.mouse.wheel(0, k < 40 ? 60 : -60);
        await frames(page, 1);
      }
      await page.waitForFunction(() => beaker.report().frames);
      await calm(page);
      const { draws, bytes, pixels, drawn } = await page.evaluate(() => beaker.report());
      assert.ok(draws.worst < 60, `${draws.worst} draw calls in a frame`);
      assert.ok(bytes.worst < 150_000, `${bytes.worst} bytes of triangles in a frame`);
      assert.ok(pixels.worst < 200_000, `${pixels.worst} pixels uploaded in a frame`);
      const { antialias } = await page.evaluate(() => document.getElementById('beaker').getContext('webgl2').getContextAttributes());
      assert.equal(antialias, false);
      await frames(page, 30);
      assert.equal(await page.evaluate(() => beaker.report().drawn), drawn, 'draws while nothing changes');
    });

    test('the program is found without the smaller file, too', async t => {
      const { page } = await visit(t, { find: path => (path.endsWith('.zst') ? temporary : versions[0]) });
      await calm(page);
      assert.ok(await page.evaluate(() => crossOriginIsolated));
    });

    test('the site starts without service workers, too', async t => {
      const { page } = await visit(t, { serviceWorkers: 'block' });
      await calm(page);
      assert.ok(!await page.evaluate(() => crossOriginIsolated));
    });

    // WebKit sometimes does this by itself (see index.html).
    test('the site starts, also if the browser drops the second load of the first visit', { skip: name !== 'webkit' }, async t => {
      const server = await serve(() => versions[0]);
      const page = await (await newContext()).newPage();
      t.after(async () => {
        await page.context().close();
        server.close();
      });
      await page.addInitScript(() => addEventListener('beforeunload', () => {
        if (!history.state?.wasReloaded || localStorage.wasDropped) return;
        localStorage.wasDropped = true;
        setTimeout(() => stop());
      }));
      await page.goto(server.address);
      await calm(page);
      assert.ok(await page.evaluate(() => crossOriginIsolated && localStorage.wasDropped), 'nothing was dropped, so this tests nothing');
    });

    test('a preview has its own service worker', async () => {
      assert.equal(await open('pr/12/'), 'one preview');
      const worker = await page.evaluate(() => navigator.serviceWorker.controller.scriptURL);
      assert.equal(worker, `${server.address}pr/12/sw.js`);
      assert.equal(await open('pr/12'), 'one preview');
      await calm(page); // Else its files are not kept
    });

    test('a version that does not arrive is not used without a network', async () => {
      assert.equal(await open(''), 'one');
      await calm(page);
      await keeps(['app-one', 'app-onepreview']);
      // The connection breaks after index.html.
      site = path => (path.includes('app-two') ? null : versions[1]);
      await later(page);
      assert.equal(await open(''), 'two');
      await page.waitForFunction(() => document.getElementById('loading')?.textContent.includes('cannot start'));
      site = () => null;
      assert.equal(await open(''), 'one');
      await calm(page);
      // Everything arrives but one of the tables.
      site = path => (path.includes('app-two/traits') ? null : versions[1]);
      await later(page);
      assert.equal(await open(''), 'two');
      await calm(page);
      site = () => null;
      assert.equal(await open(''), 'one');
      await calm(page);
      site = () => versions[0];
      await later(page);
    });

    test('a new version is there on the next visit, and the old one stays for other tabs', async () => {
      const other = await context.newPage();
      await other.goto(server.address);
      // Another thread for the models may start late, and then needs this header
      const runtime = () => other.evaluate(() => fetch('ort-one/helper.js').then(({ headers }) => headers.get('Cross-Origin-Embedder-Policy')));
      assert.equal(await runtime(), 'require-corp');
      // The first request for each file reaches a server that does not have the new version yet
      const asked = new Set();
      site = path => versions[path.includes('app-two') && asked.size < asked.add(path).size ? 0 : 1];
      await later(page);
      const loads = [];
      page.on('domcontentloaded', () => loads.push(page.url()));
      assert.equal(await open(''), 'two');
      await calm(page);
      assert.equal(loads.length, 1);
      assert.equal(await open('pr/12/'), 'two preview');
      await calm(page);
      const both = ['app-one', 'app-onepreview', 'app-two', 'app-twopreview'];
      await keeps(both);
      assert.equal(await runtime(), 'require-corp');
      await open('');
      await calm(page);
      await keeps(both);
      site = () => versions[2];
      await later(page);
      for (const [path, title] of [['', 'three'], ['pr/12/', 'three preview']]) {
        assert.equal(await open(path), title);
        await calm(page);
      }
      await keeps(['app-three', 'app-threepreview', 'app-two', 'app-twopreview']);
      await other.close();
    });

    test('without a network the site still starts', async () => {
      server.close();
      assert.equal(await open(''), 'three');
      await calm(page);
      assert.equal(await open('pr/12/'), 'three preview');
    });
  });
}

test('a browser that cannot draw says so', async t => {
  const args = ['--disable-gpu', '--disable-software-rasterizer', '--disable-3d-apis'];
  const browser = await playwright.chromium.launch({ args });
  const server = await serve(() => versions[0]);
  t.after(async () => {
    await browser.close();
    server.close();
  });
  const page = await browser.newPage();
  await page.goto(server.address);
  await page.waitForFunction(() => /cannot start in this browser/.test(document.body.innerText));
});
