// Runs a model that convert.py has written, on the CPU: one model in each web worker, because `run` returns when the result is ready.
//
//   program(threads)                     the name of the program for this browser, which the caller downloads and compiles
//   await open(module, file, threads)    returns
//     facts         what convert.py knows of the model: the shapes of its `inputs` and `outputs`, and the `metadata` of the ONNX file
//     run(inputs)   the outputs. Both are arrays with a Float32Array for each input or output. If one of the other threads dies, this
//                   throws an error after ten seconds, and then the model has to be opened again.
//
// `threads` includes this one. More than one needs a page that is cross-origin isolated. The others are workers of this worker
// (helper.js): they wait for messages between the runs, so they cost nothing then, and they end with this one.

//
//   join(base, file)                     the file of an add-on together with the weights of the model to which it belongs

const PAGE = 65536;
const HEADER = 12; // Words. The one at 6 is the size of the array for the numbers, and at 11 that of the facts

/** A program with one function that uses `f32x4.relaxed_madd`, which multiplies and adds with one instruction */
const RELAXED = new Uint8Array([
  0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 19, 1, 17, 0,
  65, 1, 253, 15, 65, 1, 253, 15, 65, 1, 253, 15, 253, 133, 2, 11,
]);

export const program = threads => `${threads > 1 ? 'threads' : 'one'}${WebAssembly.validate(RELAXED) ? '-relaxed' : ''}.wasm`;

/** Only for errors that come from the content of the file, so that the caller can download it again */
const unreadable = () => Object.assign(new Error('this file is not a model for this engine'), { isUnreadable: true });

const headerOf = file => new Uint32Array(file.slice(0, 4 * HEADER).buffer);

export function join(base, file) {
  const weightsOf = file => {
    const [,, words, floats, halves, size] = headerOf(file), at = 4 * (HEADER + words + floats) + 2 * halves;
    return file.subarray(at, at + size);
  };
  const weights = weightsOf(base), all = new Uint8Array(file.length + weights.length);
  const at = weightsOf(file).byteOffset - file.byteOffset;
  all.set(file.subarray(0, at));
  all.set(weights, at);
  all.set(file.subarray(at), at + weights.length);
  return all;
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

export async function open(module, file, threads = 1) {
  if (file.length < 4 * HEADER) throw unreadable();
  const header = headerOf(file);
  const end = file.length - header[11];
  // Four pages are enough for the engine's own numbers. Each helper has a stack of one page
  const pages = Math.ceil((end + 4 * header[6]) / PAGE) + 4 + threads - 1;
  if (end < 0 || pages > PAGE) throw unreadable();
  const memory = new WebAssembly.Memory({ initial: pages, maximum: pages, shared: threads > 1 });
  const engine = await connect(module, memory);
  const start = engine.__heap_base.value + 63 & -64;
  new Uint8Array(memory.buffer).set(file.subarray(0, end), start);
  const model = engine.open(start, end, threads); // Compares the size of the file with those of its parts
  let facts;
  try {
    facts = model && JSON.parse(new TextDecoder().decode(file.subarray(end)));
  } catch {} // Not JSON
  if (!facts) throw unreadable();

  const helpers = Array.from({ length: threads - 1 }, (_, k) => {
    const helper = new Worker(new URL('helper.js', import.meta.url), { type: 'module' });
    helper.onerror = () => console.warn('beaker: a thread has failed, so the models take longer');
    helper.postMessage({ module, memory, model, stack: engine.stack(model, k) });
    return helper;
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
      helpers.forEach(helper => helper.postMessage('run'));
      if (!engine.run(model)) throw new Error('a thread has stopped');
      at = engine.outputs(model);
      return facts.outputs.map(shape => {
        const output = new Float32Array(memory.buffer, at, size(shape)).slice();
        at += output.byteLength;
        return output;
      });
    },
  };
}
