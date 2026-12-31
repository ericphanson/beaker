// Gives orders to the site's web worker from a test, in the place of the page.

import { readdirSync } from 'node:fs';
import { join } from 'node:path';

export const SITE = process.env.SITE ?? join(import.meta.dirname, '../../target/site');
const NAMES = ['app-', 'runtime-', 'examples-'].map(start => readdirSync(SITE).find(name => name.startsWith(start)));

// Waits until the site runs in the page, with threads. If it does not, the error says how far it came.
export async function started(page) {
  await page.waitForFunction(() => crossOriginIsolated && window.started).catch(async cause => {
    const look = page.evaluate(() => ({
      crossOriginIsolated, started: window.started, hasServiceWorker: !!navigator.serviceWorker?.controller,
      loading: document.getElementById('loading')?.textContent,
    }));
    const wait = new Promise(resolve => setTimeout(resolve, 5000, 'it does not answer'));
    throw new Error(`The site does not run: ${JSON.stringify(await Promise.race([look, wait]))}`, { cause });
  });
}

// Opens an empty page of the site. `before` is a script that runs in the worker before anything else. A device with little
// memory, such as a phone, runs one model at a time.
export async function empty(context, address, { before = '', hasLittleMemory = false } = {}) {
  const page = await context.newPage();
  await page.route('**/empty.html', route => route.fulfill({ contentType: 'text/html', body: '<input type="file">' }));
  await page.route('**/worker.js', async route => {
    const response = await route.fetch();
    await route.fulfill({ response, body: `${await response.text()}\n${before}` });
  });
  if (hasLittleMemory) {
    const little = `Object.defineProperty(navigator, 'deviceMemory', { value: 2, configurable: true });`;
    for (const file of ['**/beaker-work.js', '**/session_web.js']) {
      await page.route(file, async route => {
        const response = await route.fetch();
        await route.fulfill({ response, body: `${little}\n${await response.text()}` });
      });
    }
  }
  await page.goto(`${address}empty.html`);
  await page.evaluate(() => {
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
  return page;
}

// Starts a worker, and ends the one before.
export const begin = (page, site = {}) => page.evaluate(async ([[name, ...others], site]) => {
  const module = await WebAssembly.compileStreaming(fetch(`./${name}/beaker-work_bg.wasm`));
  window.worker?.terminate();
  window.told = [];
  window.worker = new Worker(`./${name}/worker.js`, { type: 'module' });
  worker.onmessage = ({ data }) => {
    const [collection, answer] = data.text ? JSON.parse(data.text) : [];
    told.push({ ...data, collection, answer });
    window.hears?.(answer);
  };
  const [models, runtime, examples] = ['models', ...others].map(name => new URL(`./${name}/`, location).href);
  worker.postMessage(['start', { models, runtime, examples, density: 1, avoid: [], lines: {}, ...site }]);
  worker.postMessage(['program', module]);
}, [NAMES, site]);

export const order = (page, collection, order) => page.evaluate(
  text => worker.postMessage(['order', text]),
  JSON.stringify([collection, order]),
);

export const open = (page, collection, paths, more) => order(page, collection, {
  Open: { paths, options: {}, failed: [], may_download: false, is_first: true, run: collection, ...more },
});

// Waits for the first answer of a kind about a collection, and returns what it says and the color of its picture.
export async function answer(page, collection, kind, timeout = 20_000) {
  const handle = await page.waitForFunction(([collection, kind]) => {
    const all = told.filter(({ answer }) => answer && kind in answer);
    const one = all.find(one => one.collection === collection);
    return one && [one.answer[kind], one.pixels && [...one.pixels.slice(0, 3)]];
  }, [collection, kind], { timeout });
  return handle.jsonValue();
}
