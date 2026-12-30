// node open.mjs MODEL... : how long opening and running take, by the level of optimization
import { readFile } from 'node:fs/promises';
const dir = process.env.ORT ?? new URL('../../../beaker-gui/web/node_modules/onnxruntime-web/dist/', import.meta.url).href;
const ort = await import(dir + 'ort.wasm.min.mjs');
ort.env.wasm.numThreads = 1; ort.env.wasm.wasmPaths = dir;
const levels = (process.env.LEVELS ?? 'all extended basic disabled').split(' ');
for (const file of process.argv.slice(2)) for (const level of levels) {
  const content = new Uint8Array(await readFile(file));
  const opens = [], runs = []; let sum = 0;
  for (let k = 0; k < 3; k++) {
    let t = performance.now();
    const s = await ort.InferenceSession.create(content, { executionProviders: ['wasm'], graphOptimizationLevel: level, logSeverityLevel: 3 });
    opens.push(performance.now() - t);
    const feeds = Object.fromEntries(s.inputMetadata.map(({ name, shape }) => [name, new ort.Tensor('float32', new Float32Array(shape.reduce((a, b) => a * b)).map((_, i) => Math.sin(i * .37)), shape)]));
    for (let r = 0; r < 3; r++) { t = performance.now(); const o = await s.run(feeds); runs.push(performance.now() - t); sum = Object.values(o).reduce((a, v) => a + v.data.reduce((x, y) => x + Math.abs(y), 0), 0); }
    await s.release();
  }
  const best = v => Math.min(...v).toFixed(0);
  console.log(file.split('/').at(-1), level, 'open', opens.map(v => v.toFixed(0)).join(' '), 'run', best(runs), 'sum', sum.toFixed(4));
}
process.exit(0);
