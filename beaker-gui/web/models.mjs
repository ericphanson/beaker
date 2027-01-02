// Tests when the site downloads its models and when it does not. Needs the models, as photos.mjs does.

import assert from 'node:assert/strict';
import {
  cpSync, globSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, statSync, symlinkSync, writeFileSync,
} from 'node:fs';
import { tmpdir } from 'node:os';
import { basename, dirname, join, resolve } from 'node:path';
import { after, test } from 'node:test';
import playwright from 'playwright';
import { answer, calm, choose, CLOCK, drawn, empty, heard, later, listen, message, open, order, SITE } from './orders.mjs';
import { serve } from './serve.mjs';

const PHOTOS = join(import.meta.dirname, '../examples');
const photos = readdirSync(PHOTOS).filter(name => name.endsWith('.webp')).map(name => join(PHOTOS, name));
const temporary = mkdtempSync(join(tmpdir(), 'models-'));
after(() => rmSync(temporary, { recursive: true }));
// Parts of the names of the models, in the order in which their results are wanted
const ALL = ['detector', 'species', 'cutout', 'quality', 'joints', 'surfaces'];
const DETECTOR = ['detector', 'joints', 'surfaces'];
const isModel = ({ path }) => /^models\/|\.model$/.test(path);

// Opens the site in a browser that says this about its connection. Safari and Firefox say nothing. `find` returns the directory
// for a path.
async function visit(context, { connection, line, name = 'chromium', isPrivate = false, find = () => SITE, settings } = {}) {
  const profile = mkdtempSync(join(temporary, 'profile-'));
  const size = { viewport: { width: 390, height: 844 } };
  const browser = await (isPrivate ? playwright[name].launch() : playwright[name].launchPersistentContext(profile, size));
  const log = [], state = { isOffline: false };
  const server = await serve(path => {
    if (!state.isOffline || !isModel({ path })) return find(path);
    state.isMissed?.();
    return null;
  }, 0, { line, log });
  context.after(async () => {
    await browser.close();
    server.close();
  });
  const page = isPrivate ? await browser.newPage(size) : browser.pages()[0];
  await listen(page);
  await page.addInitScript(([connection, settings]) => {
    Object.defineProperty(navigator, 'connection', { value: connection });
    if (settings) localStorage['beaker settings'] ??= JSON.stringify(settings);
  }, [connection, settings]);
  await page.goto(`${server.address}#photos`);
  // The models that were asked for, in this order
  const asked = () => log.filter(isModel).map(({ path }) => ALL.find(name => path.includes(name)));
  const add = async (some = photos.slice(0, 2)) => (await choose(page))(some);
  return { page, log, server, state, asked, add };
}

// The site with other versions of some files, for `find` of `visit`
function withChanges(changes) {
  const folder = mkdtempSync(join(temporary, 'changes-')), changed = new Set();
  for (const [pattern, change] of Object.entries(changes)) {
    for (const path of globSync(pattern, { cwd: SITE })) {
      mkdirSync(dirname(join(folder, path)), { recursive: true });
      writeFileSync(join(folder, path), change(readFileSync(join(SITE, path), 'utf8')));
      changed.add(`/beaker/${path}`);
    }
  }
  return path => (changed.has(path) ? folder : SITE);
}
const RUNS_MODELS = 'app-*/snippets/*/src/session_web.js';
// The worker waits half a minute for a connection that is broken. Here it is faster.
const isHasty = {
  [RUNS_MODELS]: text => `${text}
    if (!globalThis.document) {
      const wait = setTimeout;
      globalThis.setTimeout = (act, time) => wait(act, time / 20);
    }`,
};

// Whether all analyses so far have ended well
const hasEnded = async page => {
  const ends = await heard(page, 'Ended');
  return ends.length > 0 && ends.every(end => 'Ok' in end);
};
const show = (page, hash) => page.evaluate(hash => { location.hash = hash; }, hash);
const address = page => page.evaluate(() => location.hash);

const FAST = { effectiveType: '4g', downlink: 10, saveData: false };
const SLOW = { bits: 10e6, trip: 50 };
// Elements on a canvas cannot be found by their names: "Add photos" or "Find birds", and the buttons of the sheets
const ADD = [320, 25], LEFT = [100, 811], RIGHT = [290, 811];

test('the models are downloaded while somebody still chooses photos, in the order in which they are needed', async context => {
  const { page, log, asked } = await visit(context);
  await calm(page);
  assert.deepEqual(asked(), [], 'this browser says nothing about the connection');
  const add = await choose(page);
  await calm(page);
  assert.deepEqual(asked(), ALL);
  const first = pattern => log.findIndex(({ path }) => pattern.test(path));
  assert.ok(first(/^runtime.*\.wasm/) < first(/species-model/), 'what runs the models comes with the first one');
  assert.equal(first(/ort|onnx/), -1, 'only a GPU needs ONNX Runtime and its files');
  await add(photos.slice(0, 2));
  await calm(page);
  assert.ok(await hasEnded(page));
  assert.deepEqual(asked(), ALL, 'nothing is downloaded twice');
  assert.equal(await address(page), '#photos', 'there is no question');
  const cached = await page.evaluate(async () => {
    const caches = await Promise.all((await window.caches.keys()).map(name => window.caches.open(name)));
    return (await Promise.all(caches.map(cache => cache.keys()))).flat().map(({ url }) => url);
  });
  assert.ok(cached.some(url => url.endsWith('models.json')) && !cached.some(url => url.endsWith('.model')), 'beaker stores the models itself');
});

test('on a good connection the detector comes after the examples, and the others when somebody adds photos', async context => {
  const { page, log, asked } = await visit(context, { connection: FAST });
  await calm(page);
  assert.deepEqual(asked(), DETECTOR);
  const small = readdirSync(join(PHOTOS, 'small')).filter(name => log.some(({ path }) => path.endsWith(`small/${name}`)));
  assert.deepEqual(small, readdirSync(join(PHOTOS, 'small')), 'so that no tile waits beside the models');
  const examples = log.filter(({ path }) => path.startsWith('examples'));
  assert.ok(Math.max(...examples.map(({ end }) => end)) < log.find(isModel).start);
  await choose(page);
  await calm(page);
  assert.deepEqual(asked(), [...DETECTOR, 'species', 'cutout', 'quality']);
});

for (const connection of [{ ...FAST, saveData: true }, { ...FAST, type: 'cellular' }]) {
  test(`beaker asks first with ${JSON.stringify(connection)}`, async context => {
    const { page, asked, add } = await visit(context, { connection });
    await add();
    await calm(page);
    assert.match(await address(page), /!models$/);
    assert.deepEqual(asked(), []);
    await page.mouse.click(...LEFT); // "Not now"
    await calm(page);
    assert.doesNotMatch(await address(page), /!/);
    await add();
    await calm(page);
    assert.equal(await address(page), '#photos', 'it asks only once');
    assert.deepEqual(asked(), []);
    await page.mouse.click(...ADD);
    await calm(page);
    assert.match(await address(page), /!models$/);
    await page.mouse.click(...RIGHT); // "Download"
    await calm(page);
    assert.deepEqual(asked(), ALL);
  });
}

test('a download that somebody stops goes on only when they want it, where it was', async context => {
  const { page, log, asked, add } = await visit(context, { line: SLOW });
  const downloads = () => log.filter(({ path }) => path.includes('detector'));
  await choose(page);
  await page.waitForFunction(() => told.some(({ kind, value }) => kind === 'Fetching' && value.Downloading?.done > 1e6));
  await show(page, '#photos!work');
  await drawn(page);
  await page.mouse.click(...LEFT); // "Stop"
  await calm(page);
  const [stopped] = downloads();
  await stopped.closed;
  const { size } = statSync(join(SITE, stopped.path));
  assert.ok(stopped.bytes < size, `all ${size} bytes were sent before the stop, so this tests nothing`);
  await page.reload();
  await add();
  await calm(page);
  assert.deepEqual(asked(), ['detector'], 'it goes on by itself on the next visit');
  await page.mouse.click(...ADD);
  await calm(page);
  assert.deepEqual(asked(), ['detector', ...ALL]);
  assert.equal(downloads()[1].status, 206, 'the rest of the file');
});

test('a download that breaks is tried again', async context => {
  const { page, state, asked, add } = await visit(context, { find: withChanges(isHasty) });
  state.isOffline = true;
  await add();
  await calm(page);
  assert.ok((await heard(page, 'Ended')).at(-1).Err);
  assert.deepEqual(asked(), []);
  state.isOffline = false;
  await show(page, '#photos!work');
  await calm(page);
  await page.mouse.click(...RIGHT); // "Try again"
  await calm(page);
  assert.ok('Ok' in (await heard(page, 'Ended')).at(-1));
  assert.deepEqual(asked().slice(0, 2), ALL.slice(0, 2));
});

test('after a break, the other models follow as soon as there is a connection', async context => {
  const { page, state, asked } = await visit(context, { find: withChanges(isHasty) });
  state.isOffline = true;
  const add = await choose(page);
  await calm(page);
  const isMissed = new Promise(resolve => { state.isMissed = resolve; });
  await add(photos.slice(0, 2));
  await isMissed;
  state.isOffline = false;
  await calm(page);
  assert.ok(await hasEnded(page));
  assert.deepEqual(asked(), ALL);
});

test('after a GPU has failed, the downloads for the CPU are shown, and the next visit downloads nothing', async context => {
  const [listed] = globSync('runtime-*/models.json', { cwd: SITE });
  const sizes = Object.values(JSON.parse(readFileSync(join(SITE, listed)))).map(({ bytes }) => bytes);
  const { page, log, add } = await visit(context, {
    line: { bits: 100e6, trip: 20 },
    // A GPU that ONNX Runtime cannot use
    find: withChanges({
      [RUNS_MODELS]: text => `Object.defineProperty(navigator, 'gpu', { value: { requestAdapter: async () => ({ info: {} }) } });\n${text}`,
      'runtime-*/ort.*.mjs': () => `export const env = { wasm: {}, webgpu: {} };
        export const InferenceSession = { create() { throw new Error('This GPU does not work'); } };`,
    }),
  });
  await add();
  await calm(page);
  assert.ok(await hasEnded(page));
  const shown = (await heard(page, 'Doing')).map(({ Downloading }) => Downloading?.total);
  assert.ok(sizes.filter(size => shown.includes(size)).length >= 2, `${shown} are not ${sizes}`);
  const files = () => log.filter(isModel).map(({ path }) => path);
  const once = files();
  assert.equal(new Set(once).size, once.length);
  await page.reload();
  await add();
  await calm(page);
  assert.ok(await hasEnded(page));
  assert.deepEqual(files(), once);
});

test('while a new version lacks what runs the models, the page says so, and Stop works', async context => {
  const [now, next] = ['now', 'next'].map(name => join(temporary, name));
  [now, next].forEach(folder => mkdirSync(folder));
  const [app, runtime] = ['app-', 'runtime-'].map(start => readdirSync(SITE).find(name => name.startsWith(start)));
  const changed = text => text.replaceAll(app, 'app-next').replaceAll(runtime, 'runtime-next');
  for (const name of readdirSync(SITE)) symlinkSync(resolve(SITE, name), join(next, changed(name)));
  [app, 'index.html', 'sw.js'].forEach(name => rmSync(join(next, changed(name))));
  cpSync(join(SITE, app), join(next, 'app-next'), { recursive: true });
  for (const name of ['index.html', `${app}/page.js`]) writeFileSync(join(next, changed(name)), changed(readFileSync(join(SITE, name), 'utf8')));
  for (const folder of [now, next]) writeFileSync(join(folder, 'sw.js'), readFileSync(join(SITE, 'sw.js'), 'utf8') + CLOCK);

  let find = path => (path.endsWith('/sw.js') ? now : SITE);
  const { page, server, add } = await visit(context, { find: path => find(path) });
  await add();
  await calm(page);
  assert.ok(await hasEnded(page));
  find = path => (path.includes('runtime-next') ? temporary : next);
  await later(page);
  await page.reload();
  // It is downloaded ahead, although the models are here.
  await server.seen(log => log.some(({ path }) => path === 'runtime-next/engine.js'));

  find = () => null;
  await page.context().setOffline(true);
  await (await choose(page, ['models']))(photos.slice(2, 3));
  const failed = kind => page.waitForFunction(
    kind => told.some(one => one.kind === kind && one.value.Err?.includes('there is no network connection')), kind,
  );
  await failed('Fetched');
  await failed('Ended');

  find = path => (/runtime-next.(?!models.json)/.test(path) ? temporary : next); // Now only the program is missing
  await page.context().setOffline(false);
  // Beaker remembers a failure for a moment, so the first tries can end like the one before.
  for (let isTried = false; !isTried;) {
    await show(page, '#photos!work');
    await calm(page);
    await page.evaluate(() => { told.length = 0; });
    await page.mouse.click(...RIGHT); // "Try again"
    const kind = await page.waitForFunction(() => told.find(({ kind }) => ['Fetching', 'Doing', 'Ended'].includes(kind))?.kind);
    isTried = await kind.jsonValue() !== 'Ended';
  }
  await show(page, '#photos!work');
  await drawn(page); // It still waits for the program
  assert.deepEqual(await heard(page, 'Ended'), []);
  await page.mouse.click(...LEFT); // "Stop"
  await calm(page);
  assert.deepEqual(await heard(page, 'Ended'), [{ Ok: null }]);
});

// In a private window, WebKit stores neither photos nor models.
test('a private window downloads only what its photos need, and finds the birds in photos that are added later, too', async context => {
  const { page, asked, add } = await visit(context, { name: 'webkit', isPrivate: true });
  const crashes = [];
  page.on('console', message => message.text().includes('starting the worker again') && crashes.push(message.text()));
  await calm(page);
  assert.deepEqual(asked(), []);
  // More than the ten crashes after which beaker gives up
  for (const count of [6, 12]) {
    await show(page, '#photos');
    await add(photos.slice(count - 6, count));
    await calm(page);
    const found = (await heard(page, 'Analyzed')).filter(([, { Ok }]) => Ok?.birds).map(([, { Ok }]) => Ok.photo);
    assert.equal(new Set(found).size, count);
  }
  assert.ok(!asked().includes('cutout'));
  assert.deepEqual(crashes, []);
});

test('the analysis goes on after it was stopped at any time', { timeout: 600_000 }, async context => {
  const browser = await playwright.chromium.launch();
  const server = await serve(() => SITE);
  context.after(() => (browser.close(), server.close()));
  // While the worker works, it only hears the page when it takes a breath. This makes it hear an order at a certain one.
  const stops = `{
    const { breathe } = beaker;
    let left = 0, order;
    beaker.breathe = () => {
      if (--left === 0) {
        queueMicrotask(() => {
          answers.order(order);
          postMessage({ hasStopped: order });
        });
      }
      return breathe();
    };
    answers.stopAt = (breath, text) => { [left, order] = [breath, text]; };
  }`;
  const page = await empty(await browser.newContext(), server.address, { 'worker.js': text => `${text}\n${stops}` });
  const paths = await page.evaluate(async () => beaker.add(await Promise.all(
    Array.from({ length: 6 }, (_, k) => photo(`${k}.jpg`, 'gray', { size: [4000, 3000] })), // Decoding takes long
  )));
  const options = { names: false, quality: false, device: 'cpu' };
  const breaths = [1, 2, 3, 4]; // The worker takes about two for each photo
  for (const [k, breath] of breaths.entries()) {
    const stop = message(1, 'Stop', k + 1);
    await page.evaluate(([breath, stop]) => worker.postMessage(['stopAt', breath, stop]), [breath, stop]);
    await open(page, 1, paths, { may_download: true, options, run: k + 1, is_first: k === 0 });
    await page.waitForFunction(stop => told.some(({ hasStopped }) => hasStopped === stop), stop);
  }
  assert.ok(new Set((await heard(page, 'Analyzed')).map(([photo]) => photo)).size < paths.length, 'nothing is left');
  await open(page, 1, paths, { may_download: true, options, run: breaths.length + 1, is_first: false });
  await page.waitForFunction(
    count => new Set(told.filter(({ kind }) => kind === 'Analyzed').map(({ value: [photo] }) => photo)).size === count, paths.length,
  );
  await order(page, 1, 'Full', [0, paths[0], 300]);
  await answer(page, 1, 'Full');
});

test('a second detector changes nothing but the time, also if it fails', async context => {
  const browser = await playwright.chromium.launch();
  const server = await serve(() => SITE);
  context.after(() => (browser.close(), server.close()));
  const paths = photos.slice(0, 6).map(path => `examples/${basename(path)}`);
  // Returns how many detectors were used, and what was found in each photo.
  const analyze = async (cores, fails) => {
    const page = await empty(await browser.newContext(), server.address, {
      'session_web.js': text => `Object.defineProperty(navigator, 'hardwareConcurrency', { value: ${cores} });
        ${text}
        const detectors = [], { run } = WebModel.prototype;
        WebModel.prototype.run = async function (inputs) {
          if (this.onnx.role === 'detect' && !detectors.includes(this)) detectors.push(this);
          postMessage({ detectors: detectors.length });
          if (${fails} && this === detectors[1]) throw new Error('out of memory');
          return run.call(this, inputs);
        };`,
    });
    await open(page, 1, paths, { may_download: true, options: { device: 'cpu', names: true, quality: true } });
    assert.deepEqual((await answer(page, 1, 'Ended'))[0], { Ok: null });
    const result = await page.evaluate(() => {
      const last = {};
      for (const { kind, value } of told) if (kind === 'Analyzed') last[value[0]] = value[1];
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
  const { page } = await visit(context, { settings: { options: { fresh_examples: true } } });
  await calm(page);
  assert.ok(await hasEnded(page));
  assert.equal(new Set((await heard(page, 'Analyzed')).map(([photo]) => photo)).size, photos.length);
  assert.deepEqual(await heard(page, 'Cutting'), []);
  await show(page, '#collages');
  await calm(page);
  const cuts = (await heard(page, 'Cut')).map(([, result]) => result);
  assert.ok(cuts.length > 0 && cuts.every(result => 'Ok' in result), 'not all birds were cut out');
  assert.notDeepEqual(await heard(page, 'Cutting'), [], 'the model for cutouts has worked');
});
