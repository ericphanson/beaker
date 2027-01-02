// Tests how the built site loads on GitHub Pages, in the browsers named in BROWSERS (default: all three of Playwright).

import assert from 'node:assert/strict';
import { cpSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, renameSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { after, before, describe, test } from 'node:test';
import { pathToFileURL } from 'node:url';
import playwright from 'playwright';
import { started } from './orders.mjs';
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
    let page = readFileSync(join(folder, 'index.html'), 'utf8').replaceAll(old, app).replace('<title>Beaker', `<title>${name}`);
    if (title === 'one') { // Up to beaker 0.8, what runs the models was in a directory with this name
      mkdirSync(join(folder, 'ort-one'));
      writeFileSync(join(folder, 'ort-one/helper.js'), '');
      page += '<!-- ort-one -->';
    }
    writeFileSync(join(folder, 'index.html'), page);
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

// The same, as soon as they stay the same.
async function colors(page, clip) {
  let last, now = await look(page, clip);
  while (String(now) !== String(last)) {
    await page.waitForTimeout(2000);
    [last, now] = [now, await look(page, clip)];
  }
  return now;
}
const differs = (one, other) => Math.max(...one.map((value, k) => Math.abs(value - other[k])));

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
      await page.addInitScript(() => {
        window.told = []; // What the service worker says about the downloads
        navigator.serviceWorker.addEventListener('message', ({ data }) => told.push(data));
      });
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

    // WebKit sometimes does this by itself (see index.html).
    test('the site starts, also if the browser drops the second load of the first visit', async () => {
      const server = await serve(() => versions[0]);
      const page = await (await browser.newContext()).newPage();
      await page.addInitScript(() => addEventListener('beforeunload', () => {
        if (!history.state?.wasReloaded || localStorage.wasDropped) return;
        localStorage.wasDropped = true;
        setTimeout(() => stop());
      }));
      await page.goto(server.address);
      await started(page);
      assert.ok(await page.evaluate(() => localStorage.wasDropped), 'nothing was dropped, so this tests nothing');
      await page.context().close();
      server.close();
    });

    // The program of the page has started, and that of its workers and the tables are here. Only then is a version used
    // without a network.
    const hasPrograms = page => page.waitForFunction(() => window.started && !beaker.program());
    const complete = async page => {
      await hasPrograms(page);
      await page.evaluate(() => beaker.tablesAreHere);
    };

    test('each program is downloaded once, in the smaller file, and that of the workers comes last', async () => {
      await complete(page);
      const programs = log.filter(({ path }) => path.includes('.wasm'));
      const names = ['app-one/beaker-gui_bg.wasm.zst', 'app-one/beaker-work_bg.wasm.zst'];
      assert.deepEqual(programs.map(({ path }) => path), names);
      assert.ok(programs[1].start >= programs[0].end, 'they share the connection');
      // The last message can come after the program.
      const hasEnded = () => {
        const { loaded, size } = told.findLast(({ url }) => url.includes('beaker-work')) ?? {};
        return size && loaded === size;
      };
      await page.waitForFunction(hasEnded, null, { timeout: 5000 });
    });

    test('a sheet closes when its file is downloaded', async () => {
      await page.evaluate(() => { location.hash = '#collages!about'; });
      const [file] = await Promise.all([page.waitForEvent('download'), page.evaluate(() => {
        beaker.back();
        beaker.download('birds.txt', 'text/plain', new Uint8Array(3));
      })]);
      assert.equal(file.suggestedFilename(), 'birds.txt');
      await page.waitForFunction(() => !location.hash.includes('!'), null, { timeout: 5000 });
    });

    // Playwright's Firefox cannot draw without a screen.
    test('"Drop to open" disappears when something is dropped', { skip: name === 'firefox' }, async () => {
      const server = await serve(() => versions[0]); // The other one notes for the next test what is downloaded
      const page = await (await browser.newContext()).newPage();
      await page.goto(`${server.address}#photos`);
      await started(page);
      const top = async () => (await page.screenshot({ clip: { x: 0, y: 0, width: 600, height: 50 } })).toString('base64');
      const send = type => page.dispatchEvent('canvas', type, { dataTransfer });
      // Until the picture has been the same for a while, or is the given one
      const settled = async (wanted, end = Date.now() + 15_000) => {
        for (let last; ; last = await top()) {
          await page.waitForTimeout(500);
          const now = await top();
          if (wanted ? now === wanted : now === last) return now;
          assert.ok(Date.now() < end, 'the page still looks different');
        }
      };
      const before = await settled();
      const dataTransfer = await page.evaluateHandle(() => new DataTransfer());
      for (const type of ['dragenter', 'dragover']) await send(type);
      assert.notEqual(await settled(), before);
      await send('drop');
      await settled(before);
      await page.context().close();
      server.close();
    });

    test('more letters and the list of species arrive when they are needed', { skip: name === 'firefox', timeout: 30_000 }, async () => {
      const more = () => log.map(({ path }) => path.split('/').pop()).filter(path => /ttf|txt/.test(path)).sort();
      await page.evaluate(() => { location.hash = '#species!find'; });
      await page.waitForTimeout(500);
      await page.keyboard.type('Café');
      await page.waitForTimeout(500);
      const lists = ['families.txt.zst', 'species.txt.zst', 'traits.txt.zst'];
      while (more().length < 3) await page.waitForTimeout(50);
      assert.deepEqual(more(), lists);
      await page.keyboard.type(' Ωμέγα');
      while (more().length < 6) await page.waitForTimeout(50);
      assert.deepEqual(more(), ['Literata-Italic.ttf.zst', 'Literata.ttf.zst', 'SourceSans3.ttf.zst', ...lists]);
    });

    test('species are in the same order when the list of families arrives late', { skip: name === 'firefox', timeout: 90_000 }, async () => {
      const app = join(versions[0], 'app-one');
      const texts = Object.fromEntries(['families', 'traits'].map(name => [name, readFileSync(join(app, `${name}.txt`), 'utf8')]));
      // The list is there in the first frame, or soon after that, or later than birds wait for it.
      const look = async when => {
        let isBroken = when !== 'at once';
        const server = await serve(path => isBroken && path.includes('families') ? null : versions[0]);
        const page = await (await browser.newContext({ viewport: { width: 1280, height: 800 } })).newPage();
        if (when === 'at once') {
          await page.addInitScript(texts => {
            const replace = () => {
              if (!window.beaker?.list) return setTimeout(replace, 1);
              const { list } = beaker;
              beaker.list = name => texts[name] ? new TextEncoder().encode(texts[name]) : list(name);
            };
            replace();
          }, texts);
        }
        await page.goto(server.address);
        await hasPrograms(page);
        // The photos, because the birds at the top move
        const settled = () => colors(page, { x: 0, y: 560, width: 1280, height: 180 });
        if (when === 'soon') {
          await page.waitForTimeout(2000);
          isBroken = false;
        }
        if (when === 'late') {
          // Nothing moves while somebody is further down.
          await page.waitForFunction(() => beaker.isMissing('families'), null, { timeout: 20_000 });
          const first = await settled();
          await page.mouse.move(219, 600); // Between two birds, because the one below the pointer looks different
          await page.mouse.wheel(0, 300);
          const before = await settled();
          isBroken = false;
          await page.waitForFunction(() => beaker.list('families'), null, { timeout: 20_000 });
          assert.ok(differs(before, await settled()) < 4, 'birds change their places while somebody looks at them');
          await page.mouse.click(246, 53); // "Species" leads to the top
          await page.waitForTimeout(1000);
          assert.ok(differs(first, await settled()) > 30, 'the order is the same without the list, so this tests nothing');
        }
        await page.waitForFunction(() => beaker.list('families'), null, { timeout: 20_000 });
        const now = await settled();
        await page.context().close();
        server.close();
        return now;
      };
      const usual = await look('at once');
      for (const when of ['soon', 'late']) {
        // Either the page or a worker makes the small pictures, which are slightly different.
        const most = differs(usual, await look(when));
        assert.ok(most < 30, `if the list comes ${when}, colors differ by ${most}`);
      }
    });

    test('birds are shown soon if the tables of the species do not arrive', { skip: name === 'firefox', timeout: 60_000 }, async () => {
      const asked = [];
      const server = await serve(path => {
        asked.push(path);
        return /families|traits/.test(path) ? null : versions[0];
      });
      const page = await (await browser.newContext()).newPage();
      await page.goto(`${server.address}#collages`);
      await hasPrograms(page);
      // Beaker only cuts out birds that it knows.
      for (let wait = 0; !asked.some(path => path.includes('cutouts/')); wait += 100) {
        assert.ok(wait < 15_000, 'the birds still wait');
        await page.waitForTimeout(100);
      }
      assert.equal(await page.evaluate(() => beaker.list('families')), undefined);
      await page.context().close();
      server.close();
    });

    test('birds have their true sizes in a collage while the page has no tables of the species', { skip: name === 'firefox', timeout: 60_000 }, async () => {
      const server = await serve(path => (/families|traits/.test(path) ? null : versions[0]));
      const look = async dials => {
        const page = await (await browser.newContext({ viewport: { width: 1280, height: 800 } })).newPage();
        const settings = { collage: { kind: 'Circle', tuned: { Circle: { dials } } } };
        await page.addInitScript(settings => { localStorage['beaker settings'] = settings; }, JSON.stringify(settings));
        await page.goto(`${server.address}#collages`);
        await hasPrograms(page);
        await page.waitForFunction(() => beaker.isMissing('families'), null, { timeout: 20_000 });
        const now = await colors(page, { x: 160, y: 140, width: 700, height: 470 });
        assert.equal(await page.evaluate(() => beaker.list('families')), undefined);
        await page.context().close();
        return now;
      };
      assert.ok(differs(await look(''), await look('sizes=yes')) > 60, 'the sizes are the same');
      server.close();
    });

    test('a finger moves a slider only to the side', { skip: name === 'firefox' }, async () => {
      const server = await serve(() => versions[0]);
      const page = await (await browser.newContext({ viewport: { width: 390, height: 660 }, hasTouch: true })).newPage();
      await page.goto(`${server.address}#photos`);
      await hasPrograms(page);
      const near = () => page.evaluate(() => JSON.parse(localStorage['beaker settings'] ?? '{}').near ?? null);
      await page.touchscreen.tap(213, 581); // View
      await page.waitForTimeout(1000);
      await page.touchscreen.tap(300, 302);
      await page.waitForTimeout(1500);
      assert.equal(await near(), null, 'a tap moves it');
      // Playwright only has taps.
      if (name === 'chromium') {
        const session = await page.context().newCDPSession(page);
        const touch = (type, ...touchPoints) => session.send('Input.dispatchTouchEvent', { type, touchPoints });
        const swipe = async (x, y) => {
          await touch('touchStart', { x: 200, y: 302 });
          for (let k = 1; k <= 8; k++) await touch('touchMove', { x: 200 + x * k / 8, y: 302 + y * k / 8 });
          await touch('touchEnd');
          await page.waitForTimeout(1500);
        };
        await swipe(10, -80);
        assert.equal(await near(), null, 'scrolling moves it');
        await swipe(90, 10);
        const now = await near();
        assert.ok(now > 0.3 && now < 0.8, `it is at ${now}`);
      }
      await page.context().close();
      server.close();
    });

    test('a background is downloaded when a collage needs it, and stays without a network', { skip: name === 'firefox' }, async () => {
      const log = [];
      const server = await serve(() => versions[0], 0, { log });
      const page = await (await browser.newContext()).newPage();
      await page.addInitScript(() => { localStorage['beaker settings'] = '{"collage":{"paper":{"Picture":"night"}}}'; });
      await page.goto(server.address);
      await complete(page);
      // The tile of the design Scene needs the file with the small pictures of all backgrounds
      const isBackground = path => path.startsWith('backgrounds') && !path.endsWith('/previews.webp');
      const backgrounds = () => log.map(({ path }) => path).filter(isBackground).map(path => path.split('/').pop());
      assert.deepEqual(backgrounds(), []);
      await page.evaluate(() => { location.hash = '#collages'; });
      const isThere = () => page.waitForFunction(() => beaker.background('night'), null, { timeout: 30_000 });
      while (!backgrounds().length) await page.waitForTimeout(50);
      await isThere();
      assert.deepEqual(backgrounds(), ['night.webp']);
      // Decorations are in a folder of their own.
      await page.waitForFunction(() => beaker.background('decorations/reeds'), null, { timeout: 30_000 });
      assert.deepEqual(backgrounds(), ['night.webp', 'reeds.webp']);
      server.close();
      await page.reload();
      await complete(page);
      await isThere();
      await page.waitForFunction(() => beaker.background('decorations/reeds'));
      await page.waitForFunction(() => beaker.background('sea') || beaker.isMissing('sea'));
      assert.ok(await page.evaluate(() => beaker.isMissing('sea') && !beaker.isMissing('night')));
      await page.context().close();
    });

    test('an animation that is saved as a web page fits a phone, and asks for nothing', { skip: name === 'firefox', timeout: 240_000 }, async () => {
      const server = await serve(() => versions[0]);
      const options = { viewport: { width: 390, height: 760 }, hasTouch: true };
      const page = await (await browser.newContext({ ...options, acceptDownloads: true })).newPage();
      await page.addInitScript(() => { localStorage['beaker settings'] = '{"collage":{"kind":"Scene"}}'; });
      await page.goto(`${server.address}#collages`);
      await hasPrograms(page);
      // The button at the bottom right, "Save" and later "Download", is black when something is ready.
      const isReady = async () => {
        const start = Date.now();
        while ((await look(page, { x: 325, y: 664, width: 32, height: 4 }))[0] > 60) {
          assert.ok(Date.now() - start < 150_000, 'it is never ready');
          await page.waitForTimeout(500);
        }
      };
      await isReady();
      for (const [x, y] of [[345, 681], [313, 477], [195, 729]]) { // Save, Web page, Make the page
        await page.touchscreen.tap(x, y);
        await page.waitForTimeout(1000);
      }
      await isReady();
      const [download] = await Promise.all([page.waitForEvent('download'), page.touchscreen.tap(330, 681)]);
      assert.match(download.suggestedFilename(), /\.html$/);
      const file = join(temporary, `${name}.html`);
      await download.saveAs(file);
      await page.context().close();
      server.close();

      const saved = await (await browser.newContext(options)).newPage();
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
      await saved.context().close();
    });

    test('the small pictures of the backgrounds are downloaded on the page that shows them', { skip: name === 'firefox' }, async () => {
      const log = [];
      const server = await serve(() => versions[0], 0, { log });
      const page = await (await browser.newContext({ viewport: { width: 390, height: 844 } })).newPage();
      await page.goto(`${server.address}#collages`);
      await complete(page);
      await page.waitForTimeout(2000);
      const small = () => log.map(({ path }) => path).filter(path => /^backgrounds.*\/small\//.test(path));
      assert.deepEqual(small(), []);
      await page.evaluate(() => { location.hash = '#collages/backgrounds'; });
      const isThere = name => page.waitForFunction(name => beaker.background(name), `small/${name}`, { timeout: 30_000 });
      await isThere('sky');
      // Those further down wait until somebody scrolls there.
      await page.waitForTimeout(1000);
      assert.ok(small().length < 12 && small().every(path => !path.includes('decorations/')), small().join());
      await page.evaluate(() => { location.hash = '#collages/decorations'; });
      while (!small().some(path => path.includes('decorations/small/'))) await page.waitForTimeout(50);
      await page.context().close();
      server.close();
    });

    test('the font of a title is downloaded when a collage needs it, and stays without a network', { skip: name === 'firefox' }, async () => {
      const log = [];
      const server = await serve(() => versions[0], 0, { log });
      const page = await (await browser.newContext()).newPage();
      await page.addInitScript(() => {
        localStorage['beaker settings'] = '{"collage":{"title":"Herons","lettering":{"font":"script"}}}';
      });
      await page.goto(server.address);
      await complete(page);
      const fonts = () => log.map(({ path }) => path).filter(path => path.startsWith('fonts')).map(path => path.split('/').pop());
      assert.deepEqual(fonts(), []);
      await page.evaluate(() => { location.hash = '#collages'; });
      while (!fonts().length) await page.waitForTimeout(50);
      const isThere = () => page.waitForFunction(() => beaker.font('script'), null, { timeout: 30_000 });
      await isThere();
      assert.deepEqual(fonts(), ['script.ttf.zst']);
      server.close();
      await page.reload();
      await complete(page);
      await isThere();
      await page.context().close();
    });

    test('the program is found without the smaller file, too', async () => {
      const server = await serve(path => (path.endsWith('.zst') ? temporary : versions[0]));
      const page = await (await browser.newContext()).newPage();
      await page.goto(server.address);
      await page.waitForFunction(() => crossOriginIsolated && window.started && !beaker.program());
      await page.context().close();
      server.close();
    });

    test('the program of the workers comes later if the connection was broken', async () => {
      let isBroken = true;
      const server = await serve(path => (isBroken && path.includes('beaker-work') ? null : versions[0]));
      const page = await (await browser.newContext()).newPage();
      // As on a slow phone, the first attempt fails before the GUI has started.
      await page.addInitScript(() => {
        const { instantiate } = WebAssembly;
        WebAssembly.instantiate = (...details) => new Promise(resolve => {
          setTimeout(() => resolve(instantiate.apply(WebAssembly, details)), 1000);
        });
      });
      await page.goto(server.address);
      await page.waitForFunction(() => crossOriginIsolated && window.started && JSON.parse(beaker.program()).problem);
      isBroken = false;
      await complete(page);
      await page.context().close();
      server.close();
    });

    test('a preview has its own service worker', async () => {
      assert.equal(await open('pr/12/'), 'one preview');
      const worker = await page.evaluate(() => navigator.serviceWorker.controller.scriptURL);
      assert.equal(worker, `${server.address}pr/12/sw.js`);
      assert.equal(await open('pr/12'), 'one preview');
      await complete(page); // Else its files are not kept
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
      await complete(page);
      await keeps(['app-one', 'app-onepreview']);
      // The connection breaks after index.html.
      site = path => (path.includes('app-two') ? null : versions[1]);
      await page.waitForTimeout(5000); // See `fresh` in sw.js
      assert.equal(await open(''), 'two');
      await page.waitForFunction(() => document.getElementById('loading')?.textContent.includes('cannot start'));
      site = () => null;
      assert.equal(await open(''), 'one');
      await complete(page);
      // Everything arrives but one of the tables.
      site = path => (path.includes('app-two/traits') ? null : versions[1]);
      await page.waitForTimeout(5000);
      assert.equal(await open(''), 'two');
      await hasPrograms(page);
      await page.waitForTimeout(1000);
      site = () => null;
      assert.equal(await open(''), 'one');
      await complete(page);
      site = () => versions[0];
      await page.waitForTimeout(5000);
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
      await page.waitForTimeout(5000); // See `fresh` in sw.js
      const loads = [];
      page.on('domcontentloaded', () => loads.push(page.url()));
      assert.equal(await open(''), 'two');
      await complete(page);
      assert.equal(loads.length, 1);
      assert.equal(await open('pr/12/'), 'two preview');
      await complete(page);
      const both = ['app-one', 'app-onepreview', 'app-two', 'app-twopreview'];
      await keeps(both);
      assert.equal(await runtime(), 'require-corp');
      await open('');
      await complete(page);
      await keeps(both);
      site = () => versions[2];
      await page.waitForTimeout(5000);
      for (const [path, title] of [['', 'three'], ['pr/12/', 'three preview']]) {
        assert.equal(await open(path), title);
        await complete(page);
      }
      await keeps(['app-three', 'app-threepreview', 'app-two', 'app-twopreview']);
      await other.close();
    });

    test('without a network the site still starts', async () => {
      server.close();
      assert.equal(await open(''), 'three');
      await complete(page);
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
    await started(page);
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

test('a browser that cannot draw says so', async () => {
  const args = ['--disable-gpu', '--disable-software-rasterizer', '--disable-3d-apis'];
  const browser = await playwright.chromium.launch({ args });
  const server = await serve(() => versions[0]);
  const page = await browser.newPage();
  await page.goto(server.address);
  await page.waitForFunction(() => window.started);
  await page.waitForFunction(() => /cannot start in this browser/.test(document.body.innerText));
  await browser.close();
  server.close();
});
