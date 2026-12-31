// How often does a browser crash in the first runs of a model, and how long does one run take? Beaker uses one thread in
// WebKit because of what this shows. Try it again with a new version of WebKit.
//
//   node crashes.mjs RUNTIME_DIR MODEL [THREADS] [ATTEMPTS] [BROWSER]
//
// RUNTIME_DIR is what `just web-runtime` made, and MODEL the name of a model there (detector). THREADS are the numbers of threads to
// compare (1,2,4). Each attempt (20 per number) starts the browser anew. The content of the photo does not matter.

import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { createRequire } from 'node:module';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { serve } from './serve.mjs';

const playwright = createRequire(import.meta.url)('playwright');
const [runtime, model, threads = '1,2,4', attempts = '20', name = 'webkit'] = process.argv.slice(2);
const server = await serve({ '/': import.meta.dirname, '/runtime/': runtime }, { isolated: true });
const converted = Object.values(JSON.parse(readFileSync(join(runtime, 'models.json'))));
const { file } = converted.find(({ file }) => file.includes(model));
const counts = new Map(threads.split(',').map(number => [Number(number), { crashes: 0, times: [] }]));

for (let i = 0; i < Number(attempts); i++) for (const [number, count] of counts) {
  const folder = mkdtempSync(join(tmpdir(), 'beaker-'));
  const context = await playwright[name].launchPersistentContext(folder);
  const page = await context.newPage();
  await page.goto(server.url + '/blank.html');
  const crash = new Promise(resolve => page.on('crash', () => resolve()));
  const times = await Promise.race([crash, page.evaluate(runs, { number, file }).catch(async error => {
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
    const [{ open, program }, { decompress }] = await Promise.all(['engine', 'fzstd'].map(name => import(base + name + '.js')));
    const module = await WebAssembly.compileStreaming(fetch(base + program(number)));
    const model = await open(module, decompress(new Uint8Array(await (await fetch(base + file)).arrayBuffer())), number);
    const inputs = model.facts.inputs.map(shape => Float32Array.from({ length: shape.reduce((a, b) => a * b) }, (_, i) => Math.sin(i / 50)));
    const times = [];
    for (let i = 0; i < 5; i++) {
      await new Promise(resolve => setTimeout(resolve, 50)); // WebKit starts the other threads while this one is idle
      const start = performance.now();
      model.run(inputs);
      times.push(performance.now() - start);
    }
    postMessage(times.slice(1));
  }`;
  const worker = new Worker(URL.createObjectURL(new Blob([code], { type: 'text/javascript' })), { type: 'module' });
  return new Promise((resolve, reject) => {
    worker.onmessage = ({ data }) => resolve(data);
    worker.onerror = event => reject(new Error(event.message));
    worker.postMessage({ number, file, base: location.origin + '/runtime/' });
  });
}
