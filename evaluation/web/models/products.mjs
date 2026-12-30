// Whether a build of ONNX Runtime Web multiplies matrices right: products.mjs BUILD_DIR MODEL, with the files of products.py
import { readFile, readdir } from 'node:fs/promises';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
const [folder, model] = process.argv.slice(2);
const ort = await import(new URL('../../../beaker-gui/web/node_modules/onnxruntime-web/dist/ort.node.min.mjs', import.meta.url));
const wasm = pathToFileURL(resolve(folder, (await readdir(folder)).find(file => file.endsWith('.wasm')))).href;
ort.env.wasm.wasmPaths = { wasm, mjs: wasm.replace('.wasm', '.mjs') };
ort.env.wasm.numThreads = 2;
const floats = async file => new Float32Array(new Uint8Array(await readFile(file)).buffer);
const x = await floats(`${model}.input`);
const right = await floats(`${model}.right`);
const session = await ort.InferenceSession.create(new Uint8Array(await readFile(model)), { graphOptimizationLevel: 'disabled', logSeverityLevel: 3 });
const { products } = await session.run({ x: new ort.Tensor('float32', x, [x.length]) });
// A result that is not a number is never close to the right one
const wrong = right.filter((value, k) => !(Math.abs(products.data[k] - value) < 1e-4));
console.log(`${right.length} numbers, ${wrong.length} of them wrong (${process.arch})`);
process.exit(wrong.length || products.data.length !== right.length ? 1 : 0);
