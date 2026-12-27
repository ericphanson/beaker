// Tests wasm threads on a host that sends no isolation headers, on the same host with a service worker that adds them, and
// on one that sends them.
//
//   node isolation.mjs PKG_DIR THREADED_PKG_DIR MODEL_DIR ORT_DIR PHOTO_DIR [THREADS] [BROWSERS]
//
// PKG_DIR and THREADED_PKG_DIR are the output of `build.sh beaker-web beaker_web`, without and with THREADS=1.

import { readdirSync } from 'node:fs';
import { createRequire } from 'node:module';
import { serve } from './serve.mjs';

const playwright = createRequire(import.meta.url)('playwright');
const [pkg, threaded, models, ort, photos, threads = '4', browsers = 'chromium,firefox,webkit'] = process.argv.slice(2);
const photo = readdirSync(photos).find(name => name.endsWith('.jpg'));
// Below the root, as on GitHub Pages
const folders = { '/beaker/': import.meta.dirname, '/beaker/pkg/': pkg, '/beaker/pkg-threads/': threaded, '/beaker/models/': models, '/beaker/ort/': ort, '/beaker/photos/': photos };

for (const browser of browsers.split(',')) {
  const started = await playwright[browser].launch();
  for (const way of ['nothing', 'service worker', 'headers']) {
    const server = await serve(folders, { isolated: way === 'headers' });
    const context = await started.newContext();
    const page = await context.newPage();
    page.on('console', message => message.type() === 'error' && console.log('  problem:', message.text().slice(0, 300)));
    await page.goto(server.url + '/beaker/blank.html');
    const start = Date.now();
    if (way === 'service worker') {
      await page.evaluate(async () => {
        await navigator.serviceWorker.register('./isolate-sw.js');
        await navigator.serviceWorker.ready;
      });
      await page.reload();
    }
    const setUp = Date.now() - start;
    const answer = await page.evaluate(message => new Promise(resolve => {
      const worker = new Worker('./isolation-worker.js', { type: 'module' });
      worker.onerror = event => resolve({ error: event.message ?? 'the worker does not start' });
      worker.onmessage = ({ data }) => resolve(data);
      worker.postMessage(message);
    }), { threads: Number(threads), photo });
    const again = way === 'service worker' ? `, set up in ${setUp} ms` : '';
    console.log(`${browser} ${started.version()}, ${way}${again}:`, JSON.stringify(answer, (_, value) => typeof value === 'number' ? Math.round(value * 10) / 10 : value));
    await context.close();
    server.close();
  }
  await started.close();
}
process.exit(0);
