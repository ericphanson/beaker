// What the tests in real browsers share: how they wait for the page, and how they give orders to the web worker without it.

import assert from 'node:assert/strict';
import { cpSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { basename, join } from 'node:path';

export const SITE = process.env.SITE ?? join(import.meta.dirname, '../../target/site');
const APP = readdirSync(SITE).find(name => name.startsWith('app-'));
const LONGEST = 120_000; // Only a test that fails takes this long

// ── The page ───────────────────────────────────────────────────────────────

let calls = 0;

// Waits until nothing is to come by itself any more, as the page says: see `open` in page.js. A test never waits for a time. If
// something must not happen, it looks before and after this. `but` are the words for what may still be on its way.
export const calm = (page, but = []) => rests(page, { but });

// Waits until the page shows what it knows, while work goes on.
export const drawn = page => rests(page, { only: ['start', 'frame'] });

async function rests(page, about) {
  // Something from outside, such as a finger, is only known to the program in its next frame. So one look is not enough.
  const hasRested = ({ but, only, call }) => {
    if (window.rest?.call !== call) window.rest = { call, frames: 0, open: [] };
    // Before page.js, this name belongs to the canvas.
    const open = window.beaker?.open?.() ?? ['start'];
    rest.open = open.filter(what => (only ? only.includes(what) : !but.includes(what)));
    rest.frames = rest.open.length ? 0 : rest.frames + 1;
    return rest.frames > 4;
  };
  await page.waitForFunction(hasRested, { ...about, call: calls++ }, { timeout: LONGEST, polling: 'raf' }).catch(async cause => {
    const look = page.evaluate(() => ({
      open: window.rest?.open, crossOriginIsolated, loading: document.getElementById('loading')?.textContent,
    }));
    const wait = new Promise(resolve => { setTimeout(resolve, 5000, 'it does not answer').unref(); });
    throw new Error(`The page does not come to rest: ${JSON.stringify(await Promise.race([look, wait]))}`, { cause });
  });
}

// Waits for this many frames of the browser.
export const frames = (page, count) => page.evaluate(count => new Promise(resolve => {
  const next = () => (count-- > 0 ? requestAnimationFrame(next) : resolve());
  next();
}), count);

// For sw.js. The tests set the clock of the service worker, which asks past the CDN every few seconds, and it never waits by itself.
export const CLOCK = `
{
  const [now, wait] = [Date.now, setTimeout];
  let ahead = 0;
  Date.now = () => now() + ahead;
  self.setTimeout = (act, time) => {
    ahead += time;
    return wait(act);
  };
  addEventListener('message', ({ data, ports: [port] }) => {
    if (!data.later) return;
    ahead += data.later;
    port.postMessage(null);
  });
}`;

// A few seconds pass for the service workers that have that clock, so that they ask past the CDN again.
export const later = page => page.evaluate(async () => {
  for (const { active } of await navigator.serviceWorker.getRegistrations()) {
    const { port1, port2 } = new MessageChannel();
    active.postMessage({ later: 5000 }, [port2]);
    await new Promise(resolve => { port1.onmessage = resolve; });
  }
});

const temporary = mkdtempSync(join(tmpdir(), 'chosen-'));
process.on('exit', () => rmSync(temporary, { recursive: true }));

// Opens the dialog for a folder, and returns what chooses one called "photos" with these files.
export async function choose(page, but) {
  await calm(page, but);
  await page.focus('canvas');
  const [chooser] = await Promise.all([page.waitForEvent('filechooser'), page.keyboard.press('Control+o')]);
  return files => {
    const folder = join(mkdtempSync(join(temporary, 'folder-')), 'photos');
    mkdirSync(folder);
    for (const file of files) cpSync(file, join(folder, basename(file)));
    return chooser.setFiles(folder);
  };
}

// Notes what the worker answers in all pages that are opened from now on, in a browser or a page.
export const listen = where => where.addInitScript(() => {
  window.told = [];
  const Real = Worker;
  window.Worker = class extends Real {
    constructor(...details) {
      super(...details);
      if (details[1]?.name !== 'beaker photos') return;
      window.worker = this;
      this.addEventListener('message', ({ data }) => {
        const [collection, answer = {}] = data.text ? JSON.parse(data.text) : [];
        const [kind, value] = typeof answer === 'string' ? [answer] : Object.entries(answer)[0] ?? [];
        told.push({ ...data, collection, kind, value });
      });
    }
  };
});

// ── Messages ───────────────────────────────────────────────────────────────

// The program writes one sample of each message: see src/work/messages.rs.
const [ORDERS, ANSWERS] = JSON.parse(readFileSync(join(import.meta.dirname, 'messages.json'), 'utf8'));
const kindOf = message => (typeof message === 'string' ? message : Object.keys(message)[0]);

function find(all, kind) {
  const message = all.find(message => kindOf(message) === kind);
  assert.ok(message, `beaker has no message ${kind}`);
  return message;
}

// What an order of this kind says
export const sample = kind => find(ORDERS, kind)[kind];

// A sample with other values. Objects keep what is not mentioned.
export function fill(sample, changes) {
  const isObject = value => value !== null && typeof value === 'object' && !Array.isArray(value);
  if (!isObject(sample) || !isObject(changes)) return changes;
  const unknown = Object.keys(changes).filter(name => !(name in sample));
  assert.deepEqual(unknown, [], 'the messages of beaker do not have this');
  return { ...sample, ...Object.fromEntries(Object.entries(changes).map(([name, value]) => [name, fill(sample[name], value)])) };
}

// All answers of this kind so far
export function heard(page, kind) {
  find(ANSWERS, kind);
  return page.evaluate(kind => told.filter(one => one.kind === kind).map(({ value }) => value), kind);
}

// ── The worker without the GUI ─────────────────────────────────────────────

// Opens a page of the site that has page.js and the worker, but not the GUI. `changes` has functions that change the texts of some
// files, by their names.
export async function empty(context, address, changes = {}) {
  const page = await context.newPage();
  const body = '<div id="safe"></div><canvas id="beaker"></canvas><input type="file">';
  await page.route('**/empty.html', route => route.fulfill({ contentType: 'text/html', body }));
  for (const [file, change] of Object.entries(changes)) {
    await page.route(`**/${file}`, async route => {
      const response = await route.fetch();
      await route.fulfill({ response, body: change(await response.text()) });
    });
  }
  await listen(page);
  await page.addInitScript(() => {
    // `more` bytes at the end make a photo as large as those of a camera.
    window.photo = async (name, color, { more = 0, size = [300, 200] } = {}) => {
      const canvas = new OffscreenCanvas(...size);
      const context = canvas.getContext('2d');
      context.fillStyle = color;
      context.fillRect(0, 0, ...size);
      return new File([await canvas.convertToBlob({ type: 'image/jpeg' }), new Uint8Array(more)], name);
    };
    // The sizes of the stored photos
    window.originals = async () => {
      const sizes = [];
      try {
        let folder = await navigator.storage.getDirectory();
        for (const name of ['beaker', 'gui', 'originals']) folder = await folder.getDirectoryHandle(name);
        for await (const file of folder.values()) sizes.push((await file.getFile()).size);
      } catch {} // Nothing is stored yet
      return sizes;
    };
  });
  await page.goto(`${address}empty.html`);
  await begin(page);
  return page;
}

// Such a device, for example a phone, runs one model at a time.
const LITTLE = `Object.defineProperty(navigator, 'deviceMemory', { value: 2, configurable: true });`;
export const littleMemory = Object.fromEntries(['beaker-work.js', 'session_web.js'].map(file => [file, text => `${LITTLE}\n${text}`]));

// Starts page.js and the worker in an empty page.
const begin = page => page.evaluate(async app => {
  ({ beaker: window.beaker } = await import(`./${app}/page.js`));
  const ignore = () => {};
  beaker.begin({ hear: ignore, hear_own: ignore, has_program: ignore, resume: ignore, give_up: ignore }, Promise.resolve());
  beaker.load();
}, APP);

// Loads an empty page again, as after the tab was closed.
export async function again(page) {
  await page.reload();
  await begin(page);
}

// An order about a collection, as the page sends it. `changes` is what differs from the sample.
export const message = (collection, kind, changes) => JSON.stringify([collection, { [kind]: fill(sample(kind), changes) }]);

export const order = (page, ...about) => page.evaluate(text => beaker.order(text), message(...about));

export const open = (page, collection, paths, changes) => order(page, collection, 'Open', { paths, run: collection, ...changes });

// Waits for the first answer of a kind about a collection, and returns what it says and the color of its picture.
export async function answer(page, collection, kind) {
  find(ANSWERS, kind);
  const handle = await page.waitForFunction(([collection, kind]) => {
    const one = told.find(one => one.collection === collection && one.kind === kind);
    return one && [one.value, one.pixels && [...one.pixels.slice(0, 3)]];
  }, [collection, kind], { timeout: LONGEST });
  return handle.jsonValue();
}
