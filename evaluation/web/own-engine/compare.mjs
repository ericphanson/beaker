// Compares engines in a browser: time to open and run a model, wasm memory, and the largest difference in the outputs.
//
//   node compare.mjs BROWSER ROUNDS INPUT ENGINE=MODEL ENGINE=MODEL ...
//
// An ENGINE is a directory with a build of ONNX Runtime Web (see ../models/builds.mjs), or a .wasm file with the functions of
// src/lib.rs. INPUT is a file with the inputs of the model as 32-bit floats, one after the other (inputs.py makes one).
// The engines run in turns, because the speed of a shared computer changes all the time, and the best time of each one counts.
// The first engine has the outputs that the others are compared with.
import { readFileSync, readdirSync, statSync } from 'node:fs';
import { createServer } from 'node:http';
import { createRequire } from 'node:module';
import { basename, dirname, extname } from 'node:path';

const playwright = createRequire(new URL('../../../beaker-gui/web/', import.meta.url))('playwright');
const [name, rounds, input, ...pairs] = process.argv.slice(2);
const engines = pairs.map(pair => {
  const [engine, model] = pair.split('=');
  const isOurs = extname(engine) === '.wasm';
  const wasm = isOurs ? basename(engine) : readdirSync(engine).find(file => file.endsWith('.wasm'));
  return { isOurs, model, wasm, folder: isOurs ? dirname(engine) : engine, label: basename(engine) };
});
const TYPES = { '.mjs': 'text/javascript', '.wasm': 'application/wasm' };
const server = createServer(({ url }, response) => {
  const [, kind, number, file] = url.split('/');
  response.setHeader('Content-Type', TYPES[extname(url)] ?? 'text/html');
  response.end(kind === 'engine' ? readFileSync(`${engines[number].folder}/${file}`)
    : kind === 'model' ? readFileSync(engines[number].model) : kind === 'input' ? readFileSync(input) : '');
}).listen(0, '127.0.0.1');
await new Promise(resolve => server.on('listening', resolve));

/** Opens the model in the page. After that, `once` runs it and returns the milliseconds. */
async function open({ isOurs, number, wasm }) {
  const memories = [];
  const { Memory } = WebAssembly;
  WebAssembly.Memory = function (...all) { memories.push(new Memory(...all)); return memories.at(-1); };
  WebAssembly.Memory.prototype = Memory.prototype;
  const read = async url => new Uint8Array(await (await fetch(url)).arrayBuffer());
  const content = await read(`/model/${number}`);
  const values = new Float32Array((await read('/input')).buffer);
  let start;
  if (isOurs) {
    const env = { say: (at, size) => console.log(new TextDecoder().decode(new Uint8Array(memories[0].buffer, at, size))) };
    const module = await WebAssembly.compileStreaming(fetch(`/engine/${number}/${wasm}`));
    const { exports } = await WebAssembly.instantiate(module, { env });
    memories.push(exports.memory);
    window.once = () => {
      new Float32Array(exports.memory.buffer, window.at, values.length).set(values);
      const start = performance.now();
      const count = exports.run(window.at);
      window.all = [performance.now() - start, count];
      window.outputs = [...new Float32Array(exports.memory.buffer, exports.output(), count)];
      return window.all[0];
    };
    start = performance.now();
    const at = exports.alloc(content.length);
    new Uint8Array(exports.memory.buffer, at, content.length).set(content);
    window.at = exports.open(at, content.length) || exports.alloc(4 * values.length);
  } else {
    const ort = await import(`/engine/${number}/ort.wasm.min.mjs`);
    ort.env.wasm.wasmPaths = { wasm: `/engine/${number}/${wasm}`, mjs: `/engine/${number}/${wasm.replace('.wasm', '.mjs')}` };
    ort.env.wasm.numThreads = 1;
    const options = { executionProviders: ['wasm'], logSeverityLevel: 3 };
    await (await ort.InferenceSession.create(content, options)).release(); // compiles ONNX Runtime
    start = performance.now();
    const session = await ort.InferenceSession.create(content, options);
    const feeds = {};
    let at = 0;
    for (const { name, shape } of session.inputMetadata) {
      const size = shape.reduce((a, b) => a * b);
      feeds[name] = new ort.Tensor('float32', values.slice(at, at += size), shape);
    }
    window.once = async () => {
      const start = performance.now();
      const outputs = await session.run(feeds);
      const time = performance.now() - start;
      window.outputs = session.outputNames.flatMap(name => [...outputs[name].data]);
      return time;
    };
  }
  window.size = () => memories.reduce((sum, { buffer }) => sum + buffer.byteLength, 0) / 1e6;
  return performance.now() - start;
}

const browser = await playwright[name].launch();
for (const [number, engine] of engines.entries()) {
  engine.page = await browser.newPage();
  engine.page.on('console', message => console.log(engine.label, message.text()));
  engine.page.on('pageerror', error => console.log(engine.label, error.message));
  await engine.page.goto(`http://127.0.0.1:${server.address().port}/`);
  engine.opened = await engine.page.evaluate(open, { isOurs: engine.isOurs, wasm: engine.wasm, number });
  engine.times = [];
}
for (let round = 0; round < rounds; round++) {
  for (const { page, times } of engines) times.push(await page.evaluate(() => window.once()));
}
let first;
for (const { page, label, model, opened, times } of engines) {
  const { outputs, size } = await page.evaluate(() => ({ outputs: window.outputs, size: window.size() }));
  first ??= outputs;
  const largest = all => all.reduce((a, b) => Math.max(a, Math.abs(b)), 0);
  const off = first.length === outputs.length ? largest(outputs.map((value, i) => value - first[i])).toPrecision(2) : 'another size';
  const [best, middle] = [Math.min(...times), times.toSorted((a, b) => a - b)[times.length >> 1]];
  console.log(name, label.padEnd(16), basename(model).slice(0, 24).padEnd(24), `open ${opened.toFixed(0).padStart(4)} ms`,
    `run ${best.toFixed(0).padStart(5)} ms, median ${middle.toFixed(0).padStart(5)} ms`, `${size.toFixed(0).padStart(4)} MB`,
    `differs by ${off} of ${largest(first).toPrecision(2)}`, `(${(statSync(model).size / 1e6).toFixed(1)} MB)`);
}
await browser.close();
server.close();
