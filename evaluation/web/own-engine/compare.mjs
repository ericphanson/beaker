// Compares engines in a browser: time to open and run a model, wasm memory, and the largest difference in the outputs.
//
//   node compare.mjs BROWSER THREADS ROUNDS INPUT ENGINE=MODEL ENGINE=MODEL ...
//
// An ENGINE is a directory with a build of ONNX Runtime Web (see ../models/builds.mjs), or with the files of build.sh. INPUT is a
// file with the inputs of the model as 32-bit floats, one after the other (inputs.py makes one).
// The engines run in turns, because the speed of a shared computer changes all the time, and the best time of each one counts.
// The first engine has the outputs that the others are compared with.
import { existsSync, readFileSync, readdirSync, statSync } from 'node:fs';
import { createServer } from 'node:http';
import { createRequire } from 'node:module';
import { basename, extname, resolve } from 'node:path';

const playwright = createRequire(new URL('../../../beaker-gui/web/', import.meta.url))('playwright');
const [name, threads, rounds, input, ...pairs] = process.argv.slice(2);
const HERE = import.meta.dirname;
const engines = pairs.map((pair, number) => {
  const [folder, model] = pair.split('=');
  const wasm = existsSync(`${folder}/one.wasm`) ? null : readdirSync(folder).find(file => file.endsWith('.wasm'));
  return { folder, model, wasm, number, label: basename(resolve(folder)), times: [] };
});
const TYPES = { '.js': 'text/javascript', '.mjs': 'text/javascript', '.wasm': 'application/wasm' };
const server = createServer(({ url }, response) => {
  const [, kind, number, file] = url.split('/');
  response.setHeader('Content-Type', TYPES[extname(url)] ?? 'text/html');
  response.setHeader('Cross-Origin-Opener-Policy', 'same-origin');
  response.setHeader('Cross-Origin-Embedder-Policy', 'require-corp');
  const find = {
    engine: () => (existsSync(`${engines[number].folder}/${file}`) ? `${engines[number].folder}/${file}` : `${HERE}/${file}`),
    model: () => engines[number].model,
    input: () => input,
    'compare-worker.js': () => `${HERE}/compare-worker.js`,
  }[kind];
  response.end(find ? readFileSync(find()) : '<!DOCTYPE html>');
}).listen(0, '127.0.0.1');
await new Promise(resolve => server.on('listening', resolve));

const browser = await playwright[name].launch();
const ask = (page, message) => page.evaluate(message => new Promise((resolve, reject) => {
  worker.onmessage = ({ data }) => resolve(data);
  worker.onerror = event => reject(new Error(event.message));
  worker.postMessage(message);
}), message);
for (const engine of engines) {
  const page = engine.page = await browser.newPage();
  page.on('console', message => console.log(engine.label, message.text()));
  page.on('pageerror', error => console.log(engine.label, error.message));
  await page.goto(`http://127.0.0.1:${server.address().port}/`);
  await page.evaluate(() => { window.worker = new Worker('/compare-worker.js', { type: 'module' }); });
  const { wasm, number } = engine;
  engine.opened = await ask(page, { kind: 'open', folder: `/engine/${number}`, wasm, model: `/model/${number}`, threads: +threads });
}
for (let round = 0; round < rounds; round++) for (const { page, times } of engines) times.push(await ask(page, { kind: 'run' }));
let first;
for (const { page, label, model, opened, times } of engines) {
  const { outputs, size } = await ask(page, { kind: 'outputs' });
  first ??= outputs;
  const largest = all => all.reduce((a, b) => Math.max(a, Math.abs(b)), 0);
  const off = first.length === outputs.length ? largest(outputs.map((value, i) => value - first[i])).toPrecision(2) : 'another size';
  const [best, middle] = [Math.min(...times), times.toSorted((a, b) => a - b)[times.length >> 1]];
  console.log(name, threads, label.padEnd(8), basename(model).slice(0, 24).padEnd(24), `open ${opened.toFixed(0).padStart(4)} ms`,
    `run ${best.toFixed(0).padStart(5)} ms, median ${middle.toFixed(0).padStart(5)} ms`, `${size.toFixed(0).padStart(4)} MB`,
    `differs by ${off} of ${largest(first).toPrecision(2)}`, `(${(statSync(model).size / 1e6).toFixed(1)} MB)`);
}
await browser.close();
server.close();
