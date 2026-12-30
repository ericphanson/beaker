// How often does a browser crash in the first runs of a model, and how long does one run take? Beaker uses one thread in
// WebKit because of what this shows. Try it again with a new version of WebKit.
//
//   node crashes.mjs ORT_DIR MODEL [THREADS] [ATTEMPTS] [BROWSER]
//
// THREADS are the numbers of threads to compare (1,2,4). Each attempt (20 per number) starts the browser anew. The model
// needs one input, an image. Its content does not matter.

import { mkdtempSync, rmSync } from 'node:fs';
import { createRequire } from 'node:module';
import { tmpdir } from 'node:os';
import { basename, dirname, join } from 'node:path';
import { serve } from './serve.mjs';

const playwright = createRequire(import.meta.url)('playwright');
const [ort, model, threads = '1,2,4', attempts = '20', name = 'webkit'] = process.argv.slice(2);
const server = await serve({ '/': import.meta.dirname, '/ort/': ort, '/model/': dirname(model) }, { isolated: true });
const counts = new Map(threads.split(',').map(number => [Number(number), { crashes: 0, times: [] }]));

for (let i = 0; i < Number(attempts); i++) for (const [number, count] of counts) {
  const folder = mkdtempSync(join(tmpdir(), 'beaker-'));
  const context = await playwright[name].launchPersistentContext(folder);
  const page = await context.newPage();
  await page.goto(server.url + '/blank.html');
  const crash = new Promise(resolve => page.on('crash', () => resolve()));
  const times = await Promise.race([crash, page.evaluate(runs, { number, file: '/model/' + basename(model) }).catch(async error => {
    if (!/crashed|closed/.test(error.message)) throw error;
  })]);
  if (times) count.times.push(...times);
  else count.crashes++;
  // After a crash, WebKit can take a long time to close
  await Promise.race([context.close(), new Promise(resolve => setTimeout(resolve, 15_000))]);
  rmSync(folder, { recursive: true, force: true });
}
for (const [number, { crashes, times }] of counts) {
  const median = times.sort((a, b) => a - b)[times.length >> 1];
  console.log(`${name}, threads: ${number}, crashes: ${crashes} of ${attempts}, median of one run: ${median?.toFixed()} ms`);
}
process.exit();

// In the page: the times of the runs after the first one, in milliseconds
async function runs({ number, file }) {
  const code = `onmessage = async ({ data: { number, file, base } }) => {
    const ort = await import(base + 'ort/ort.wasm.min.mjs');
    Object.assign(ort.env.wasm, { wasmPaths: base + 'ort/', numThreads: number });
    const session = await ort.InferenceSession.create(base + file.slice(1), { executionProviders: ['wasm'] });
    const [{ name, shape }] = session.inputMetadata, dims = shape.map(size => (size > 0 ? size : 1));
    const image = Float32Array.from({ length: dims.reduce((a, b) => a * b) }, (_, i) => Math.sin(i / 50));
    const times = [];
    for (let i = 0; i < 5; i++) {
      const start = performance.now();
      await session.run({ [name]: new ort.Tensor('float32', image, dims) });
      times.push(performance.now() - start);
    }
    postMessage(times.slice(1));
  }`;
  const worker = new Worker(URL.createObjectURL(new Blob([code], { type: 'text/javascript' })), { type: 'module' });
  return new Promise((resolve, reject) => {
    worker.onmessage = ({ data }) => resolve(data);
    worker.onerror = event => reject(new Error(event.message));
    worker.postMessage({ number, file, base: location.origin + '/' });
  });
}
