// Runs the models that convert.py has written, on the CPU. `await open(file, { threads })` returns
//
//   facts         what convert.py knows of the model: the shapes of its `inputs` and `outputs`, and the `metadata` of the ONNX file
//   run(inputs)   the outputs. Both are arrays with a Float32Array for each input or output. If one of the other threads dies, this
//                 throws an error after ten seconds, and then the model has to be opened again.
//   close()       ends the use of the model. Its memory is freed when nobody refers to it any more.
//
// Only for web workers, because `run` returns when the model is ready. `threads` includes this one. More than one needs a page that
// is cross-origin isolated. The others are workers of this worker (helper.js): they wait for messages between the runs, so they
// cost nothing then, and they end with this one.

const PAGE = 65536;
const HEADER = 12; // Words. The one at 6 is the size of the array for the numbers, and at 11 that of the facts

/** A program with one function that uses `f32x4.relaxed_madd`, which multiplies and adds with one instruction */
const RELAXED = new Uint8Array([
  0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 19, 1, 17, 0,
  65, 1, 253, 15, 65, 1, 253, 15, 65, 1, 253, 15, 253, 133, 2, 11,
]);

/** The name of the program that suits this browser */
export const program = threads => `${threads > 1 ? 'threads' : 'one'}${WebAssembly.validate(RELAXED) ? '-relaxed' : ''}.wasm`;

const NOT_A_MODEL = 'this file is not a model for this engine';

const compiled = new Map();
function compile(name) {
  if (!compiled.has(name)) {
    const module = WebAssembly.compileStreaming(fetch(new URL(name, import.meta.url)));
    module.catch(() => compiled.delete(name)); // Another attempt may succeed
    compiled.set(name, module);
  }
  return compiled.get(name);
}

export async function connect(module, memory) {
  const numbers = () => new Int32Array(memory.buffer);
  const env = {
    memory,
    sleep: (at, value) => +(Atomics.wait(numbers(), at >> 2, value, 1000) === 'timed-out'),
    wake: at => Atomics.notify(numbers(), at >> 2),
  };
  return (await WebAssembly.instantiate(module, { env })).exports;
}

const helpers = [];
let count = 0;

export async function open(file, { threads = 1 } = {}) {
  const module = await compile(program(threads));
  const header = new Uint32Array(file.slice(0, 4 * HEADER).buffer);
  const end = file.length - header[11];
  // Four pages are enough for the engine's own numbers. Each helper has a stack of one page
  const pages = Math.ceil((end + 4 * header[6]) / PAGE) + 4 + threads - 1;
  if (!(pages <= PAGE)) throw new Error(NOT_A_MODEL);
  const memory = new WebAssembly.Memory({ initial: pages, maximum: pages, shared: threads > 1 });
  const engine = await connect(module, memory);
  const start = engine.__heap_base.value + 63 & -64;
  new Uint8Array(memory.buffer).set(file.subarray(0, end), start);
  const model = engine.open(start, end, threads);
  if (!model) throw new Error(NOT_A_MODEL);
  const facts = JSON.parse(new TextDecoder().decode(file.subarray(end)));

  const id = count++;
  const mine = Array.from({ length: threads - 1 }, (_, k) => {
    helpers[k] ??= new Worker(new URL('helper.js', import.meta.url), { type: 'module' });
    helpers[k].postMessage({ id, module, memory, model, stack: engine.stack(model, k) });
    return helpers[k];
  });
  const size = shape => shape.reduce((a, b) => a * b);
  return {
    facts,
    run(inputs) {
      let at = engine.inputs(model);
      for (const input of inputs) {
        new Float32Array(memory.buffer, at).set(input);
        at += input.byteLength;
      }
      mine.forEach(helper => helper.postMessage({ id }));
      if (!engine.run(model)) throw new Error('a thread has stopped');
      at = engine.outputs(model);
      return facts.outputs.map(shape => {
        const output = new Float32Array(memory.buffer, at, size(shape)).slice();
        at += output.byteLength;
        return output;
      });
    },
    close: () => mine.forEach(helper => helper.postMessage({ id, isClosed: true })),
  };
}
