// Detects, identifies, culls and makes a collage of some photos in a web worker, as an app would.
import init, { Photo, Finder, Names, Collage, cull } from '/pkg/beaker_web.js';
import * as ort from '/ort/ort.wasm.min.mjs';

const lap = {};
const timed = async (step, work) => {
  const start = performance.now();
  const result = await work();
  (lap[step] ??= []).push(performance.now() - start);
  return result;
};
const bytes = async path => new Uint8Array(await (await fetch(path)).arrayBuffer());

// Returns the function that beaker calls to run a model. Inputs and outputs are in the model's order.
let running = 0;
const model = async (file, inputs) => {
  const session = await ort.InferenceSession.create(file.slice(), { executionProviders: ['wasm'] });
  return async given => {
    const start = performance.now();
    const feeds = Object.fromEntries(given.map(({ data, dims }, i) => [session.inputNames[i], new ort.Tensor('float32', data, dims)]));
    const outputs = await session.run(feeds);
    running += performance.now() - start;
    return session.outputNames.map(name => {
      const { data, dims } = outputs[name];
      return { data: data instanceof Float32Array ? data : Float32Array.from(data), dims };
    });
  };
};

onmessage = async ({ data: { names, threads, size, collage: wantsCollage } }) => {
  try {
    ort.env.wasm.wasmPaths = '/ort/';
    ort.env.wasm.numThreads = threads;
    const { memory } = await init();
    const files = await Promise.all(['detector', 'species', 'cutout'].map(name => bytes(`/models/${name}.onnx`)));
    const [find, name, cut] = await timed('open models', async () => [await model(files[0]), await model(files[1]), wantsCollage && await model(files[2])]);
    const finder = new Finder(files[0], find), namer = new Names(files[1], name);
    const collage = wantsCollage && new Collage(files[2], cut);
    const lines = [], inModels = {};
    const asks = async (step, work) => {
      running = 0;
      const result = await timed(step, work);
      (inModels[step] ??= []).push(running);
      return result;
    };
    for (const photoName of names) {
      const file = await bytes('/photos/' + encodeURIComponent(photoName));
      const photo = await timed('decode', () => new Photo(file, photoName));
      await asks('find', () => finder.find(photo, false, 0));
      const line = await asks('name', () => namer.name(photo));
      if (collage) await asks('cut out', () => collage.add(photo, ...size));
      photo.free();
      lines.push(line);
    }
    const culled = await timed('cull', () => cull(lines.join('')));
    let picture;
    if (collage) {
      const made = await timed('compose', () => collage.compose(...size, 0));
      picture = { width: made.width, height: made.height, rgba: made.rgba() };
    }
    postMessage({ culled, lap, inModels, picture, memory: memory.buffer.byteLength, isolated: self.crossOriginIsolated });
  } catch (error) {
    postMessage({ error: String(error?.stack ?? error) });
  }
};
