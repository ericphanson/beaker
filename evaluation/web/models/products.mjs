// Whether a build of ONNX Runtime Web multiplies matrices right: products.mjs BUILD_DIR MODEL, with the file of products.py
import { readFile, readdir } from 'node:fs/promises';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
const [folder, model] = process.argv.slice(2);
const ort = await import(new URL('../../../beaker-gui/web/node_modules/onnxruntime-web/dist/ort.wasm.min.mjs', import.meta.url));
const wasm = pathToFileURL(resolve(folder, (await readdir(folder)).find(file => file.endsWith('.wasm')))).href;
ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = { wasm, mjs: wasm.replace('.wasm', '.mjs') };
const options = { graphOptimizationLevel: 'disabled', logSeverityLevel: 3 };
const session = await ort.InferenceSession.create(new Uint8Array(await readFile(model)), options);
const [{ name, shape }] = session.inputMetadata;
const input = new Float32Array((await readFile(`${model}.input`)).buffer.slice(0));
const { data } = (await session.run({ [name]: new ort.Tensor('float32', input.slice(0, shape[0] * shape[1]), shape) }))['squared errors'];
const worst = Math.sqrt(Math.max(...data));
console.log(`${data.length} products, largest error ${worst.toExponential(1)}`);
process.exit(worst < 1e-4 ? 0 : 1); // Also if it is not a number
