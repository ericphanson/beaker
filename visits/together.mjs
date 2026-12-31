// Runs several models at the same time, each in a worker of its own, as the GUI does: node together.mjs BROWSER SECONDS ROUNDS THREADS MODELS NAME=DIR...
// DIR is the runtime of a site, or a directory with ort.wasm.min.mjs. MODELS are parts of the names in MODELDIR, with commas. Prints the runs per second.
import { readFileSync, readdirSync, existsSync, globSync } from 'node:fs';
import { createServer } from 'node:http';
import { createRequire } from 'node:module';
const p = createRequire(import.meta.url)('playwright');
const [name, seconds, rounds, threads, models, onnx, ...pairs] = process.argv.slice(2);
const T = { js: 'text/javascript', mjs: 'text/javascript', wasm: 'application/wasm' };
const engines = pairs.map(x => x.split('='));
const files = globSync(`${onnx}/*/*.onnx`);
const worker = `const read = async url => new Uint8Array(await (await fetch(url)).arrayBuffer());
let run;
onmessage = async ({ data: { k, wasm, threads, model, seconds } }) => {
  if (seconds) { const end = performance.now() + seconds * 1000, start = performance.now(); let n = 0; while (performance.now() < end) { await run(); await new Promise(r => setTimeout(r)); n++; } return postMessage(n / (performance.now() - start) * 1000); }
  let content = await read('/model/' + k + '/' + model); const fill = shape => new Float32Array(shape.reduce((a, b) => a * b)).map((_, i) => 0.5 + 0.4 * Math.sin(i / 99));
  if (wasm) { const ort = await import('/engine/' + k + '/ort.wasm.min.mjs'); ort.env.wasm.wasmPaths = { wasm: '/engine/' + k + '/' + wasm, mjs: '/engine/' + k + '/' + wasm.replace('.wasm', '.mjs') }; ort.env.wasm.numThreads = threads;
    const s = await ort.InferenceSession.create(content, { executionProviders: ['wasm'], logSeverityLevel: 3 }); const feeds = {};
    for (const { name, shape } of s.inputMetadata) feeds[name] = new ort.Tensor('float32', fill(shape), shape); run = () => s.run(feeds);
  } else { const { open } = await import('/engine/' + k + '/engine.js'); if (content[0] === 0x28) content = (await import('/engine/' + k + '/fzstd.js')).decompress(content); const m = await open(content, { threads }); const x = m.facts.inputs.map(fill); run = async () => m.run(x); }
  for (let i = 0; i < 3; i++) { await run(); await new Promise(r => setTimeout(r, 30)); }
  postMessage('ready'); };`;
const server = createServer(({ url }, r) => { const [, kind, k, f] = url.split('/');
  r.setHeader('Content-Type', T[url.split('.').pop()] ?? 'text/html'); r.setHeader('Cross-Origin-Opener-Policy', 'same-origin'); r.setHeader('Cross-Origin-Embedder-Policy', 'require-corp');
  const folder = engines[k]?.[1];
  const model = () => (existsSync(`${folder}/engine.js`) ? `${folder}/${readdirSync(folder).find(n => n.includes(f) && n.endsWith('.model'))}` : files.find(n => n.includes(f)));
  try { r.end(kind === 'engine' ? readFileSync(`${folder}/${f}`) : kind === 'model' ? readFileSync(model()) : kind === 'w.js' ? worker : '<!DOCTYPE html>'); } catch (e) { console.log(url, e.message); r.writeHead(404).end(); } }).listen(0, '127.0.0.1');
await new Promise(r => server.on('listening', r));
const all = new Map();
for (let round = 0; round < Number(rounds); round++) for (const t of threads.split(',').map(Number)) for (const [k, [label, folder]] of engines.entries()) {
  const b = await p[name].launch(); const g = await b.newPage(); await g.goto(`http://127.0.0.1:${server.address().port}/`);
  const wasm = existsSync(`${folder}/engine.js`) ? null : readdirSync(folder).find(f => /relaxed.*\.wasm$/.test(f)) ?? readdirSync(folder).find(f => f.endsWith('.wasm'));
  const rates = await g.evaluate(async ({ k, wasm, threads, models, seconds }) => {
    const ask = (w, m) => new Promise((ok, no) => { w.onmessage = e => ok(e.data); w.onerror = e => no(new Error(e.message)); w.postMessage(m); });
    const workers = models.map(() => new Worker('/w.js', { type: 'module' }));
    for (const [i, model] of models.entries()) await ask(workers[i], { k, wasm, threads, model });
    return Promise.all(workers.map(w => ask(w, { seconds })));
  }, { k, wasm, threads: t, models: models.split(','), seconds: +seconds });
  const id = `${label} ${t}`; all.set(id, [...all.get(id) ?? [], rates]);
  await b.close();
}
for (const [id, runs] of all) console.log('TABLE', name, id.padEnd(16), models.split(',').map((m, i) => { const v = runs.map(r => r[i]).sort((a, b) => a - b); return `${m} ${v[v.length >> 1].toFixed(2)} (${v[0].toFixed(2)} to ${v.at(-1).toFixed(2)})`; }).join('  '));
process.exit();
