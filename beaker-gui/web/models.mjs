// Tests when the site downloads its models and when it does not. Needs the models, as photos.mjs does.

import assert from 'node:assert/strict';
import { cpSync, existsSync, globSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, symlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { after, test } from 'node:test';
import playwright from 'playwright';
import { answer, begin, empty, open, order, SITE, started } from './orders.mjs';
import { serve } from './serve.mjs';

const PHOTOS = join(import.meta.dirname, '../examples');
const folder = mkdtempSync(join(tmpdir(), 'photos-'));
readdirSync(PHOTOS).filter(name => name.endsWith('.webp')).slice(0, 2).forEach(name => cpSync(join(PHOTOS, name), join(folder, name)));
after(() => rmSync(folder, { recursive: true }));
// Parts of the names of the models, in the order in which their results are wanted
const ALL = ['detector', 'species', 'cutout', 'quality', 'joints', 'surfaces'];
const DETECTOR = ['detector', 'joints', 'surfaces'];
const isModel = ({ path }) => /^models\/|\.model$/.test(path);

// Opens the site in a browser that says this about its connection. Safari and Firefox say nothing. `find` returns the directory
// for a path.
async function visit(context, { connection, line, name = 'chromium', isPrivate = false, find = () => SITE, settings } = {}) {
  const profile = mkdtempSync(join(tmpdir(), 'profile-'));
  const size = { viewport: { width: 390, height: 844 } };
  const browser = await (isPrivate ? playwright[name].launch() : playwright[name].launchPersistentContext(profile, size));
  const log = [], state = { isOffline: false };
  const server = await serve(path => (state.isOffline && isModel({ path }) ? null : find(path)), 0, { line, log });
  context.after(async () => {
    await browser.close();
    server.close();
    rmSync(profile, { recursive: true });
  });
  const page = isPrivate ? await browser.newPage(size) : browser.pages()[0];
  await page.addInitScript(([connection, settings]) => {
    Object.defineProperty(navigator, 'connection', { value: connection });
    if (settings) localStorage['beaker settings'] ??= JSON.stringify(settings);
    window.heard = [];
    const Real = Worker;
    window.Worker = class extends Real {
      constructor(...details) {
        super(...details);
        this.addEventListener('message', ({ data: { text } }) => {
          for (const [kind, value] of Object.entries(text ? JSON.parse(text)[1] : {})) heard.push([kind, value]);
        });
      }
    };
  }, [connection, settings]);
  await page.goto(`${server.address}#photos`);
  await started(page);
  await page.evaluate(() => document.querySelector('canvas').focus());
  // The models that were asked for, in this order
  const asked = () => log.filter(isModel).map(({ path }) => ALL.find(name => path.includes(name)));
  const heard = (kind, timeout = 60_000) => page.waitForFunction(
    kind => heard.find(([other]) => other === kind)?.[1], kind, { timeout },
  ).then(answer => answer.jsonValue());
  // Opens the dialog, and returns what adds the photos
  const choose = async () => {
    let chooser;
    const wait = page.waitForEvent('filechooser').then(found => { chooser = found; });
    while (!chooser) {
      await page.keyboard.press('Control+o'); // Not heard until the page has the focus and beaker is ready
      await Promise.race([wait, page.waitForTimeout(1000)]);
    }
    const isFolder = await chooser.element().evaluate(input => input.webkitdirectory);
    return () => chooser.setFiles(isFolder ? folder : readdirSync(folder).map(name => join(folder, name)));
  };
  return { page, log, state, asked, heard, choose, wait: ms => page.waitForTimeout(ms) };
}

const FAST = { effectiveType: '4g', downlink: 10, saveData: false };
const SLOW = { bits: 10e6, trip: 50 };
// Elements on a canvas cannot be found by their names: "Add photos" or "Find birds", and the buttons of the sheets
const ADD = [320, 25], LEFT = [100, 811], RIGHT = [290, 811];

test('the models are downloaded while somebody still chooses photos, in the order in which they are needed', async context => {
  const { page, log, asked, heard, choose, wait } = await visit(context);
  await wait(5000);
  assert.deepEqual(asked(), [], 'this browser says nothing about the connection');
  const add = await choose();
  await heard('Fetched');
  assert.deepEqual(asked(), ALL);
  const first = pattern => log.findIndex(({ path }) => pattern.test(path));
  assert.ok(first(/^runtime.*\.wasm/) < first(/species-model/), 'what runs the models comes with the first one');
  assert.equal(first(/ort|onnx/), -1, 'only a GPU needs ONNX Runtime and its files');
  await add();
  await heard('Ended');
  assert.deepEqual(asked(), ALL, 'nothing is downloaded twice');
  assert.equal(await page.evaluate(() => location.hash), '#photos', 'there is no question');
  const cached = await page.evaluate(async () => {
    const caches = await Promise.all((await window.caches.keys()).map(name => window.caches.open(name)));
    return (await Promise.all(caches.map(cache => cache.keys()))).flat().map(({ url }) => url);
  });
  assert.ok(cached.some(url => url.endsWith('models.json')) && !cached.some(url => url.endsWith('.model')), 'beaker stores the models itself');
});

test('on a good connection the detector comes after the examples, and the others when somebody adds photos', async context => {
  const { page, log, asked, heard, choose, wait } = await visit(context, { connection: FAST });
  await heard('Fetched');
  await wait(4000);
  assert.deepEqual(asked(), DETECTOR);
  const small = readdirSync(join(PHOTOS, 'small')).filter(name => log.some(({ path }) => path.endsWith(`small/${name}`)));
  assert.deepEqual(small, readdirSync(join(PHOTOS, 'small')), 'so that no tile waits beside the models');
  const examples = log.filter(({ path }) => path.startsWith('examples'));
  assert.ok(Math.max(...examples.map(({ end }) => end)) < log.find(isModel).start);
  await page.evaluate(() => { heard.length = 0; });
  await choose();
  await heard('Fetched');
  assert.deepEqual(asked(), [...DETECTOR, 'species', 'cutout', 'quality']);
});

for (const connection of [{ ...FAST, saveData: true }, { ...FAST, type: 'cellular' }]) {
  test(`beaker asks first with ${JSON.stringify(connection)}`, async context => {
    const { page, asked, heard, choose, wait } = await visit(context, { connection });
    await (await choose())();
    await page.waitForFunction(() => location.hash.endsWith('!models'));
    await wait(1000);
    assert.deepEqual(asked(), []);
    await page.mouse.click(...LEFT); // "Not now"
    await page.waitForFunction(() => !location.hash.includes('!'));
    await (await choose())();
    await wait(4000);
    assert.equal(await page.evaluate(() => location.hash), '#photos', 'it asks only once');
    assert.deepEqual(asked(), []);
    await page.mouse.click(...ADD);
    await page.waitForFunction(() => location.hash.endsWith('!models'));
    await wait(1000);
    await page.mouse.click(...RIGHT); // "Download"
    await heard('Fetched');
    assert.deepEqual(asked(), ALL);
  });
}

test('a download that somebody stops goes on only when they want it, where it was', async context => {
  const { page, log, asked, heard, choose, wait } = await visit(context, { line: SLOW });
  await choose();
  await page.waitForFunction(() => heard.some(([kind, { Downloading }]) => kind === 'Fetching' && Downloading.done > 1e6));
  await page.evaluate(() => { location.hash = '#photos!work'; });
  await wait(1000);
  await page.mouse.click(...LEFT); // "Stop"
  await wait(1000);
  const [{ bytes }] = log.filter(({ path }) => path.includes('detector'));
  await wait(2000);
  assert.deepEqual([asked().length, log.find(({ path }) => path.includes('detector')).bytes], [1, bytes], 'nothing is downloaded after a stop');
  await page.reload();
  await page.waitForFunction(() => window.started);
  await (await choose())();
  await wait(3000);
  assert.deepEqual(asked(), ['detector'], 'nor on the next visit');
  await page.mouse.click(...ADD);
  await heard('Fetched');
  assert.deepEqual(asked(), ['detector', ...ALL]);
  const [, { status }] = log.filter(({ path }) => path.includes('detector'));
  assert.equal(status, 206, 'the rest of the file');
});

test('a download that breaks is tried again', async context => {
  const { page, state, asked, heard, choose, wait } = await visit(context);
  state.isOffline = true;
  const add = await choose();
  await heard('Fetched', 120_000);
  await add();
  await page.waitForFunction(() => heard.some(([kind, value]) => kind === 'Ended' && value.Err), null, { timeout: 120_000 });
  assert.deepEqual(asked(), []);
  state.isOffline = false;
  await page.evaluate(() => { heard.length = 0; location.hash = '#photos!work'; });
  await wait(1000);
  await page.mouse.click(...RIGHT); // "Try again"
  await heard('Ended');
  assert.deepEqual(asked().slice(0, 2), ALL.slice(0, 2));
});

test('after a break, the other models follow as soon as there is a connection', async context => {
  const { state, asked, heard, choose, wait } = await visit(context);
  state.isOffline = true;
  const add = await choose();
  await heard('Fetched', 120_000);
  await add();
  await wait(2000);
  state.isOffline = false;
  assert.ok((await heard('Ended')).Ok === null);
  await wait(3000);
  assert.deepEqual(asked(), ALL);
});

test('after a GPU has failed, the downloads for the CPU are shown, and the next visit downloads nothing', async context => {
  // A GPU that ONNX Runtime cannot use
  const broken = mkdtempSync(join(tmpdir(), 'broken-'));
  context.after(() => rmSync(broken, { recursive: true }));
  const replace = (pattern, change) => globSync(pattern, { cwd: SITE }).forEach(path => {
    mkdirSync(dirname(join(broken, path)), { recursive: true });
    writeFileSync(join(broken, path), change(readFileSync(join(SITE, path), 'utf8')));
  });
  replace('app-*/snippets/*/src/session_web.js', text => (
    `Object.defineProperty(navigator, 'gpu', { value: { requestAdapter: async () => ({ info: {} }) } });\n${text}`
  ));
  replace('runtime-*/ort.*.mjs', () => `export const env = { wasm: {}, webgpu: {} };
    export const InferenceSession = { create() { throw new Error('This GPU does not work'); } };`);
  const [listed] = globSync('runtime-*/models.json', { cwd: SITE });
  const sizes = Object.values(JSON.parse(readFileSync(join(SITE, listed)))).map(({ bytes }) => bytes);
  const { page, log, heard, choose } = await visit(context, {
    line: { bits: 100e6, trip: 20 },
    find: path => (existsSync(join(broken, path.replace('/beaker/', ''))) ? broken : SITE),
  });
  await (await choose())();
  assert.ok((await heard('Ended')).Ok === null);
  const shown = await page.evaluate(() => heard.filter(([kind]) => kind === 'Doing').map(([, { Downloading }]) => Downloading?.total));
  assert.ok(sizes.filter(size => shown.includes(size)).length >= 2, `${shown} are not ${sizes}`);
  const files = () => log.filter(isModel).map(({ path }) => path);
  const once = files();
  assert.equal(new Set(once).size, once.length);
  await page.reload();
  await page.waitForFunction(() => window.started);
  await (await choose())();
  assert.ok((await heard('Ended')).Ok === null);
  assert.deepEqual(files(), once);
});

test('while a new version lacks what runs the models, the page says so, and Stop works', async context => {
  const next = mkdtempSync(join(tmpdir(), 'next-'));
  context.after(() => rmSync(next, { recursive: true }));
  const [app, runtime] = ['app-', 'runtime-'].map(start => readdirSync(SITE).find(name => name.startsWith(start)));
  const changed = text => text.replaceAll(app, 'app-next').replaceAll(runtime, 'runtime-next');
  for (const name of readdirSync(SITE).filter(name => ![app, 'index.html'].includes(name))) symlinkSync(resolve(SITE, name), join(next, changed(name)));
  cpSync(join(SITE, app), join(next, 'app-next'), { recursive: true });
  for (const name of ['index.html', `${app}/page.js`]) writeFileSync(join(next, changed(name)), changed(readFileSync(join(SITE, name), 'utf8')));

  let find = () => SITE;
  const { page, log, heard, choose, wait } = await visit(context, { find: path => find(path) });
  const forget = () => page.evaluate(() => { heard.length = 0; });
  await (await choose())();
  assert.ok((await heard('Ended')).Ok === null);
  find = path => (path.includes('runtime-next') ? folder : next);
  await wait(5000); // See `fresh` in sw.js
  await page.reload();
  await page.waitForFunction(() => window.started);
  const isAhead = () => log.some(({ path }) => path === 'runtime-next/engine.js');
  for (let k = 0; k < 20 && !isAhead(); k++) await wait(250); // The page waits a second for the list of files, not for each model
  assert.ok(isAhead(), 'it is downloaded ahead, although the models are here');

  find = () => null;
  await page.context().setOffline(true);
  const photo = join(folder, 'another.webp');
  context.after(() => rmSync(photo));
  cpSync(join(PHOTOS, readdirSync(PHOTOS).filter(name => name.endsWith('.webp'))[2]), photo);
  await forget();
  await (await choose())();
  const failed = (kind, timeout) => page.waitForFunction(
    kind => heard.some(([other, { Err }]) => other === kind && Err?.includes('there is no network connection')), kind, { timeout },
  );
  await failed('Fetched', 10_000);
  await failed('Ended', 2000); // It does not wait for the same once more

  find = path => (/runtime-next.(?!models.json)/.test(path) ? folder : next); // Now only the program is missing
  await page.context().setOffline(false);
  await forget();
  // Presses a button of the sheet, again if the page had not drawn it yet. A click too many would press the next button.
  const press = async (place, told) => {
    for (let k = 0; k < 3; k++) {
      await page.evaluate(() => { location.hash = '#photos!work'; });
      await wait(1000);
      await page.mouse.click(...place);
      if (await page.waitForFunction(told, null, { timeout: 5000 }).catch(() => {})) return;
    }
    assert.fail(`nothing happens: ${told}`);
  };
  await press(RIGHT, () => heard.some(([kind]) => ['Fetching', 'Doing'].includes(kind))); // "Try again"
  await wait(3000); // It waits for the program now
  await press(LEFT, () => heard.some(([kind]) => kind === 'Ended')); // "Stop"
});

test('a private window that stores nothing downloads only what its photos need', async context => {
  const { asked, heard, choose, wait } = await visit(context, { name: 'webkit', isPrivate: true });
  const add = await choose();
  await wait(3000);
  assert.deepEqual(asked(), []);
  await add();
  await heard('Ended');
  assert.ok(!asked().includes('cutout'));
});

test('the analysis goes on after it was stopped at any time', async context => {
  const browser = await playwright.chromium.launch();
  const server = await serve(() => SITE);
  context.after(() => (browser.close(), server.close()));
  const page = await empty(await browser.newContext(), server.address);
  await begin(page);
  const paths = Array.from({ length: 10 }, (_, k) => `${k}.jpg`);
  await page.evaluate(async paths => {
    const photos = paths.map(async path => [path, await photo(path, 'gray', { size: [4000, 3000] })]); // Decoding takes long
    worker.postMessage(['files', await Promise.all(photos)]);
  }, paths);
  const options = { names: false, quality: false, device: 'cpu' };
  const start = (run, more) => open(page, 1, paths, { may_download: true, options, run, ...more });
  const has = count => page.waitForFunction(
    count => told.filter(({ answer }) => answer && 'Analyzed' in answer).length >= count, count, { timeout: 60_000 },
  );
  await start(1);
  for (const [k, pause] of [0, 150, 300, 450].entries()) {
    await has(2 * k + 1);
    await page.waitForTimeout(pause);
    await order(page, 1, { Stop: k + 1 });
    await start(k + 2, { is_first: false });
  }
  await has(paths.length);
  await order(page, 1, { Tiles: { wants: [[{ photo: 0, part: null, width: 100, height: 100 }, paths[0]]], seen: [] } });
  await answer(page, 1, 'Tile');
});

test('a second detector changes nothing but the time, also if it fails', async context => {
  const browser = await playwright.chromium.launch();
  const server = await serve(() => SITE);
  context.after(() => (browser.close(), server.close()));
  const paths = readdirSync(PHOTOS).filter(name => name.endsWith('.webp')).slice(0, 6).map(name => `examples/${name}`);
  // Returns how many detectors were used, and what was found in each photo.
  const analyze = async (cores, fails) => {
    const page = await empty(await browser.newContext(), server.address);
    await page.route('**/session_web.js', async route => {
      const response = await route.fetch();
      const body = `Object.defineProperty(navigator, 'hardwareConcurrency', { value: ${cores} });
        ${await response.text()}
        const detectors = [], { run } = WebModel.prototype;
        WebModel.prototype.run = async function (inputs) {
          if (this.onnx.role === 'detect' && !detectors.includes(this)) detectors.push(this);
          postMessage({ detectors: detectors.length });
          if (${fails} && this === detectors[1]) throw new Error('out of memory');
          return run.call(this, inputs);
        };`;
      await route.fulfill({ response, body });
    });
    await begin(page);
    await open(page, 1, paths, { may_download: true, options: { device: 'cpu' } });
    assert.deepEqual((await answer(page, 1, 'Ended', 120_000))[0], { Ok: null });
    const result = await page.evaluate(() => {
      const last = {};
      for (const { answer } of told) if (answer?.Analyzed) last[answer.Analyzed[0]] = answer.Analyzed[1];
      return [Math.max(...told.map(({ detectors }) => detectors ?? 0)), last];
    });
    await page.close();
    return result;
  };
  const [one, results] = await analyze(2, false);
  assert.equal(one, 1);
  assert.equal(Object.keys(results).length, paths.length);
  assert.ok(Object.values(results).every(({ Ok }) => Ok?.quality && Ok.birds.every(bird => bird.species)));
  assert.deepEqual(await analyze(4, false), [2, results]);
  assert.deepEqual(await analyze(4, true), [2, results]);
});

test('the examples are analyzed and cut out here if somebody wants that', async context => {
  const { page, heard } = await visit(context, { settings: { options: { fresh_examples: true } } });
  const { length } = readdirSync(PHOTOS).filter(name => name.endsWith('.webp'));
  assert.deepEqual(await heard('Ended', 120_000), { Ok: null });
  const all = kind => page.evaluate(kind => heard.filter(([other]) => other === kind).map(([, value]) => value), kind);
  assert.equal(new Set((await all('Analyzed')).map(([photo]) => photo)).size, length);
  assert.deepEqual(await all('Cutting'), []);
  await page.evaluate(() => { location.hash = '#collages'; });
  // First, each bird comes as a round piece of its photo
  const cutout = await page.waitForFunction(() => heard.find(([kind, value]) => kind === 'Cut' && !value[1].Ok?.[2]), null, { timeout: 60_000 });
  const [, [, { Err }]] = await cutout.jsonValue();
  assert.equal(Err, undefined);
  assert.notDeepEqual(await all('Cutting'), [], 'the model for cutouts has worked');
});
