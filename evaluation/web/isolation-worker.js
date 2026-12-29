// Times the detector in ONNX Runtime Web, and beaker's own code with and without threads.
import * as ort from './ort/ort.wasm.min.mjs';

onmessage = async ({ data: { threads, photo } }) => {
  try {
    const answer = { isolated: crossOriginIsolated, shared: typeof SharedArrayBuffer, jspi: 'Suspending' in WebAssembly };
    ort.env.wasm.wasmPaths = new URL('./ort/', location.href).href;
    ort.env.wasm.numThreads = threads;
    const file = await (await fetch('./models/detector.onnx')).arrayBuffer();
    const session = await ort.InferenceSession.create(file, { executionProviders: ['wasm'] });
    const input = new ort.Tensor('float32', new Float32Array(3 * 576 * 576), [1, 3, 576, 576]);
    const laps = [];
    for (let i = 0; i < 6; i++) {
      const start = performance.now();
      await session.run({ [session.inputNames[0]]: input });
      laps.push(performance.now() - start);
    }
    answer.detector = Math.min(...laps);
    const bytes = new Uint8Array(await (await fetch('./photos/' + photo)).arrayBuffer());
    const measure = beaker => {
      const best = {};
      for (let i = 0; i < 8; i++) {
        for (const [step, time] of JSON.parse(beaker.parts(bytes, photo)).times) best[step] = Math.min(time, best[step] ?? Infinity);
      }
      return best;
    };
    const plain = await import('./pkg/beaker_web.js');
    await plain.default();
    answer.parts = measure(plain);
    if (answer.isolated) {
      const threaded = await import('./pkg-threads/beaker_web.js');
      await threaded.default();
      await threaded.initThreadPool(threads);
      answer.threaded = measure(threaded);
    }
    postMessage(answer);
  } catch (error) {
    postMessage({ error: String(error?.stack ?? error) });
  }
};
