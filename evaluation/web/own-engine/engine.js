// Runs the models that convert.py has written: opens one with `open`, which returns
//
//   run(inputs)   the outputs as a Float32Array, which is valid until the next run. `inputs` is an array of numbers.
//   close()       frees the memory. No other method may be called after it.
//   memory        the bytes of the WebAssembly memory
//
// Only for web workers, because `run` returns when the model is ready. `threads` is the number of threads, with this one. More than
// one needs a page that is cross-origin isolated. The others are web workers of this one: they wait for messages between the runs,
// so they cost nothing then, and they end with this worker.

const PAGE = 65536;
const KINDS = new Map(); // The compiled programs
const helpers = [];
let count = 0;

/** A program with one function that uses `f32x4.relaxed_madd` */
const RELAXED = new Uint8Array([
  0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 19, 1, 17, 0,
  65, 1, 253, 15, 65, 1, 253, 15, 65, 1, 253, 15, 253, 133, 2, 11,
]);

/** The name of the program that suits this browser */
function kind(threads) {
  return `${threads > 1 ? 'threads' : 'one'}${WebAssembly.validate(RELAXED) ? '-relaxed' : ''}`;
}

const compile = name => {
  if (!KINDS.has(name)) KINDS.set(name, WebAssembly.compileStreaming(fetch(new URL(`${name}.wasm`, import.meta.url))));
  return KINDS.get(name);
};

export function connect(module, memory) {
  const numbers = () => new Int32Array(memory.buffer);
  const env = {
    memory,
    sleep: (at, value) => +(Atomics.wait(numbers(), at >> 2, value, 1000) === 'timed-out'),
    wake: at => Atomics.notify(numbers(), at >> 2),
  };
  return WebAssembly.instantiate(module, { env });
}

export async function open(file, { threads = 1 } = {}) {
  const module = await compile(kind(threads));
  const { exports, memory } = await start(module, file, threads);
  const model = exports.open(exports.__heap_base.value + 63 & -64, file.length, threads);
  if (!model) throw new Error('this file is not a model for this engine, or there is not enough memory');
  const id = count++;
  const mine = Array.from({ length: threads - 1 }, (_, k) => {
    helpers[k] ??= new Worker(new URL('helper.js', import.meta.url), { type: 'module' });
    helpers[k].postMessage({ id, module, memory, model, stack: exports.stack(model, k) });
    return helpers[k];
  });
  return {
    get memory() { return memory.buffer.byteLength; },
    run(inputs) {
      new Float32Array(memory.buffer, exports.inputs(model)).set(inputs);
      mine.forEach(helper => helper.postMessage({ id }));
      exports.run(model);
      return new Float32Array(memory.buffer, exports.outputs(model), exports.output_count(model));
    },
    close: () => mine.forEach(helper => helper.postMessage({ id, isClosed: true })),
  };
}

async function start(module, file, threads) {
  const most = 65536;
  const initial = Math.ceil(file.length / PAGE) + 4;
  const shared = threads > 1;
  // A shared memory has to say how large it can become
  const [, , , , , , size] = new Uint32Array(file.buffer, file.byteOffset, 12);
  const maximum = Math.min(most, initial + Math.ceil(4 * size / PAGE) + threads + 4);
  const memory = new WebAssembly.Memory({ initial, maximum, shared });
  const { exports } = await connect(module, memory);
  new Uint8Array(memory.buffer).set(file, exports.__heap_base.value + 63 & -64);
  return { exports, memory };
}
