// One engine with one model, for compare.mjs. It answers to the messages 'open' and 'run' with the milliseconds, and to 'outputs'.
const memories = [];
const { Memory } = WebAssembly;
WebAssembly.Memory = function (...all) { memories.push(new Memory(...all)); return memories.at(-1); };
WebAssembly.Memory.prototype = Memory.prototype;
const read = async url => new Uint8Array(await (await fetch(url)).arrayBuffer());

let run, outputs;
const answers = {
  async open({ folder, wasm, model, threads }) {
    const [content, inputs] = [await read(model), new Float32Array((await read('/input')).buffer)];
    if (!wasm) {
      const { open } = await import(`${folder}/engine.js`);
      (await open(content, { threads })).close(); // compiles the engine and starts the threads
      const start = performance.now();
      const session = await open(content, { threads });
      run = async () => {
        const start = performance.now();
        outputs = session.run(inputs);
        return performance.now() - start;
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
      outputs = session.outputNames.flatMap(name => [...results[name].data]);
      return time;
    };
    return time;
  },
  run: () => run(),
  // Of our own engine, this is the memory of the model that is open
  outputs: () => ({ outputs: [...outputs], size: memories.at(-1).buffer.byteLength / 1e6 }),
};
onmessage = async ({ data }) => postMessage(await answers[data.kind](data));
