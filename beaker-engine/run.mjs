// Runs a converted model in Node with one thread, for convert.py and test.py: node run.mjs ENGINE.wasm MODEL INPUT OUTPUT
//
// INPUT has the inputs of any number of runs, one after the other, as 32-bit floats, and OUTPUT gets the outputs in the same way.
import { readFileSync, writeFileSync } from 'node:fs';
import { zstdDecompressSync } from 'node:zlib';

const [engine, model, input, output] = process.argv.slice(2);
const file = zstdDecompressSync(readFileSync(model)), all = readFileSync(input), results = [];
const header = new Uint32Array(file.buffer, file.byteOffset, 12);
const [size, end] = [4 * header[8], file.length - header[11]];
const memory = new WebAssembly.Memory({ initial: Math.ceil((end + 4 * header[6]) / 65536) + 4 });
const env = { memory, sleep() {}, wake() {} };
const { exports } = (await WebAssembly.instantiate(readFileSync(engine), { env })).instance;
const start = exports.__heap_base.value + 63 & -64;
new Uint8Array(memory.buffer).set(file.subarray(0, end), start);
const opened = exports.open(start, end, 1);
if (!opened) throw new Error(`cannot open ${model}`);
for (let at = 0; at < all.length; at += size) {
  new Uint8Array(memory.buffer).set(all.subarray(at, at + size), exports.inputs(opened));
  exports.run(opened);
  results.push(new Uint8Array(memory.buffer, exports.outputs(opened), 4 * exports.output_count(opened)).slice());
}
writeFileSync(output, Buffer.concat(results));
