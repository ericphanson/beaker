// One engine with one model, for compare.mjs. It answers to the messages 'open' and 'run' with the milliseconds, and to 'outputs'.
const memories = [];
const { Memory } = WebAssembly;
WebAssembly.Memory = function (...all) { memories.push(new Memory(...all)); return memories.at(-1); };
WebAssembly.Memory.prototype = Memory.prototype;
const read = async url => new Uint8Array(await (await fetch(url)).arrayBuffer());

// The detector's 300 birds and parts are sorted by a chance, and two swap places if theirs are almost the same. So each column is
// sorted before anything is compared. This would miss numbers in a wrong row, for which convert.py and photos.py look.
function sorted({ data, shape: [, rows, columns, ...more] }) {
  if (!columns || more.length) return data;
  return Array.from({ length: columns }, (_, column) => data.filter((_, i) => i % columns === column).sort()).flatMap(all => [...all]);
}

let run, outputs;
const answers = {
  async open({ folder, wasm, model: file, threads }) {
    const [content, inputs] = [await read(file), new Float32Array((await read('/input')).buffer)];
    if (!wasm) {
      const [{ open, program }, { decompress }] = await Promise.all(['engine', 'fzstd'].map(name => import(`${folder}/${name}.js`)));
      const model = decompress(content), module = await WebAssembly.compileStreaming(fetch(`${folder}/${program(threads)}`));
      const start = performance.now();
      const session = await open(module, model, threads);
      run = async () => {
        const start = performance.now();
        const results = session.run([inputs]);
        const time = performance.now() - start;
        outputs = results.map((data, i) => ({ data, shape: session.facts.outputs[i] }));
        return time;
      };
      return performance.now() - start;
    }
    const ort = await import(`${folder}/ort.wasm.min.mjs`);
    ort.env.wasm.wasmPaths = { wasm: `${folder}/${wasm}`, mjs: `${folder}/${wasm.replace('.wasm', '.mjs')}` };
    ort.env.wasm.numThreads = threads;
    const options = { executionProviders: ['wasm'], logSeverityLevel: 3 };
    await (await ort.InferenceSession.create(content, options)).release();
    const start = performance.now();
    const session = await ort.InferenceSession.create(content, options);
    const time = performance.now() - start;
    const feeds = {};
    let at = 0;
    for (const { name, shape } of session.inputMetadata) {
      feeds[name] = new ort.Tensor('float32', inputs.slice(at, at += shape.reduce((a, b) => a * b)), shape);
    }
    run = async () => {
      const start = performance.now();
      const results = await session.run(feeds);
      const time = performance.now() - start;
      outputs = session.outputNames.map(name => ({ data: results[name].data, shape: results[name].dims }));
      return time;
    };
    return time;
  },
  run: () => run(),
  // Of our own engine, this is the memory of the model that is open
  outputs: () => ({ outputs: outputs.flatMap(output => [...sorted(output)]), size: memories.at(-1).buffer.byteLength / 1e6 }),
};
onmessage = async ({ data }) => postMessage(await answers[data.kind](data));
