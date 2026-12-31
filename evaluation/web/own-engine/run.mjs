// Runs a converted model in Node with one thread: node run.mjs ENGINE.wasm MODEL.own INPUT OUTPUT
//
// INPUT has the inputs of any number of runs, one after the other, as 32-bit floats, and OUTPUT gets the outputs in the same way.
import { readFileSync, writeFileSync } from 'node:fs';

const [engine, model, input, output] = process.argv.slice(2);
const file = readFileSync(model), all = readFileSync(input), results = [];
const memory = new WebAssembly.Memory({ initial: Math.ceil(file.length / 65536) + 4 });
const env = { memory, sleep() {}, wake() {} };
const { exports } = (await WebAssembly.instantiate(readFileSync(engine), { env })).instance;
const at = exports.__heap_base.value + 63 & -64;
new Uint8Array(memory.buffer).set(file, at);
const opened = exports.open(at, file.length, 1);
if (!opened) throw new Error(`cannot open ${model}`);
const size = 4 * new Uint32Array(file.buffer, file.byteOffset, 9)[8];
for (let start = 0; start < all.length; start += size) {
  new Uint8Array(memory.buffer).set(all.subarray(start, start + size), exports.inputs(opened));
  exports.run(opened);
  results.push(new Uint8Array(memory.buffer, exports.outputs(opened), 4 * exports.output_count(opened)).slice());
}
writeFileSync(output, Buffer.concat(results));
