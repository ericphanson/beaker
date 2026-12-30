// Whether a build of ONNX Runtime Web multiplies matrices right: products.mjs MODEL, with the file of products.py
import { readFile } from 'node:fs/promises';
const ort = await import(process.env.ORT + 'ort.wasm.min.mjs');
ort.env.wasm.numThreads = 1; ort.env.wasm.wasmPaths = process.env.ORT;
const session = await ort.InferenceSession.create(new Uint8Array(await readFile(process.argv[2])), { graphOptimizationLevel: 'disabled', logSeverityLevel: 3 });
const [{ name, shape }] = session.inputMetadata;
const input = new Float32Array((await readFile(`${process.argv[2]}.input`)).buffer.slice(0));
const { data } = (await session.run({ [name]: new ort.Tensor('float32', input.slice(0, shape[0] * shape[1]), shape) }))['squared errors'];
const worst = Math.sqrt(Math.max(...data));
console.log(`${data.length} products, largest error ${worst.toExponential(1)}`);
process.exit(worst < 1e-4 ? 0 : 1); // Also if it is not a number
