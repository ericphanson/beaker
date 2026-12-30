// Times ONNX files in ONNX Runtime Web without a browser:
//     node speed.mjs THREADS RUNS FILE...      (NODE_PATH or a node_modules directory with onnxruntime-web)
// Prints one JSON line per file: the median in milliseconds and the size of the WebAssembly memory.
import fs from 'node:fs';
import path from 'node:path';
import { spawnSync } from 'node:child_process';

const [threads, runs, ...files] = process.argv.slice(2);
if (files.length > 1) { // each in a process of its own, because WebAssembly memory never shrinks
    for (const file of files) spawnSync(process.execPath, [process.argv[1], threads, runs, file], { stdio: 'inherit' });
    process.exit(0);
}
const memories = [];
const Memory = WebAssembly.Memory;
WebAssembly.Memory = new Proxy(Memory, { construct: (type, given) => (memories.push(new type(...given)), memories.at(-1)) });
const start = WebAssembly.instantiate;
WebAssembly.instantiate = async (...given) => {
    const made = await start.apply(WebAssembly, given);
    for (const value of Object.values((made.instance ?? made).exports)) if (value instanceof Memory) memories.push(value);
    return made;
};
const megabytes = () => Math.round(Math.max(0, ...memories.map((m) => m.buffer.byteLength)) / 1e6);
const ort = await import(path.join(process.env.ORT, 'ort.node.min.mjs'));
ort.env.wasm.numThreads = +threads;
ort.env.logLevel = 'error';
const file = files[0];
const session = await ort.InferenceSession.create(fs.readFileSync(file), { executionProviders: ['wasm'] });
const side = +(process.env.SIDE ?? path.basename(file).match(/-(\d+)\.onnx$/)?.[1] ?? 576);
const values = Float32Array.from({ length: 3 * side * side }, () => Math.random());
const feeds = { [session.inputNames[0]]: new ort.Tensor('float32', values, [1, 3, side, side]) };
const times = [];
for (let k = 0; k < +runs + 1; k++) {
    const before = performance.now();
    await session.run(feeds);
    if (k) times.push(performance.now() - before);
}
times.sort((a, b) => a - b);
console.log(JSON.stringify({ name: path.basename(file, '.onnx'), threads: +threads, ms: +times[times.length >> 1].toFixed(0), least: +times[0].toFixed(0), mb: megabytes(), size: +(fs.statSync(file).size / 1e6).toFixed(1) }));
process.exit(0);
