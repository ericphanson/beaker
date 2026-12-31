// Compares builds of ONNX Runtime Web in a browser: the time to open and run each model, and whether the outputs are the same.
//
//   node builds.mjs BROWSER PROVIDER MODEL_DIR SCRIPT BUILD...
//
// PROVIDER is wasm (one thread) or webgpu, which Chromium emulates if there is no GPU. Then a run takes a minute. A BUILD is a
// directory with one .wasm file, its .mjs file and SCRIPT, for example ort.wasm.min.mjs.
import { readFileSync, readdirSync, globSync } from 'node:fs';
import { createServer } from 'node:http';
import { createRequire } from 'node:module';
import { basename, extname, resolve } from 'node:path';

const playwright = createRequire(new URL('../../../beaker-gui/web/', import.meta.url))('playwright');
const [name, provider, folder, script, ...builds] = process.argv.slice(2);
const models = globSync(`${folder}/*/*.onnx`).sort();
const TYPES = { '.mjs': 'text/javascript', '.wasm': 'application/wasm' };
const server = createServer(({ url }, response) => {
  const [, kind, number, file] = url.split('/');
  response.setHeader('Content-Type', TYPES[extname(url)] ?? 'text/html');
  response.end(kind === 'build' ? readFileSync(`${builds[number]}/${file}`) : kind === 'model' ? readFileSync(models[number]) : '');
}).listen(0, '127.0.0.1');
await new Promise(resolve => server.on('listening', resolve));

const args = ['--enable-unsafe-webgpu', '--use-webgpu-adapter=swiftshader', '--enable-features=Vulkan', '--ignore-gpu-blocklist'];
const browser = await playwright[name].launch(provider === 'webgpu' ? { args } : {});
for (const [k, model] of models.entries()) {
  let first;
  for (const [b, build] of builds.entries()) {
    const wasm = readdirSync(build).find(file => file.endsWith('.wasm'));
    const page = await browser.newPage();
    await page.goto(`http://127.0.0.1:${server.address().port}/`);
    const { opened, runs, all } = await page.evaluate(async ([build, script, wasm, model, provider]) => {
      const ort = await import(build + script);
      ort.env.wasm.wasmPaths = { wasm: build + wasm, mjs: build + wasm.replace('.wasm', '.mjs') };
      ort.env.wasm.numThreads = 1;
      const content = new Uint8Array(await (await fetch(model)).arrayBuffer());
      const isGpu = provider === 'webgpu';
      const options = { executionProviders: [provider], enableGraphCapture: isGpu, freeDimensionOverrides: { birds: 1 }, logSeverityLevel: 3 };
      if (isGpu) options.preferredOutputLocation = 'gpu-buffer';
      const opened = [], runs = [];
      let session;
      for (let round = 0; round < (isGpu ? 1 : 3); round++) {
        await session?.release();
        const start = performance.now();
        session = await ort.InferenceSession.create(content, options);
        opened.push(performance.now() - start);
      }
      const device = isGpu && await ort.env.webgpu.device;
      const feeds = {};
      for (const { name, shape } of session.inputMetadata) {
        const values = new Float32Array(shape.reduce((a, b) => a * b)).map((_, i) => Math.sin(i * 0.37));
        feeds[name] = new ort.Tensor('float32', values, shape);
        if (!isGpu) continue;
        const { STORAGE, COPY_SRC, COPY_DST } = GPUBufferUsage;
        const buffer = device.createBuffer({ size: Math.ceil(values.byteLength / 16) * 16, usage: STORAGE | COPY_SRC | COPY_DST });
        device.queue.writeBuffer(buffer, 0, values);
        feeds[name] = ort.Tensor.fromGpuBuffer(buffer, { dataType: 'float32', dims: shape });
      }
      let outputs;
      for (let round = 0; round < (isGpu ? 1 : 6); round++) {
        const start = performance.now();
        outputs = await session.run(feeds);
        runs.push(performance.now() - start);
      }
      const all = [];
      for (const name of session.outputNames) for (const value of await outputs[name].getData()) all.push(value);
      return { opened, runs, all };
    }, [`/build/${b}/`, script, wasm, `/model/${k}`, provider]);
    await page.close();
    first ??= all;
    const [off, size] = [all.map((value, i) => Math.abs(value - first[i])), first.map(Math.abs)].map(all => all.reduce((a, b) => Math.max(a, b), 0));
    const times = `open ${opened.map(ms => ms.toFixed(0)).join(' ')} run ${Math.min(...runs).toFixed(0)} ms`;
    console.log(name, basename(model).slice(0, 25).padEnd(25), basename(resolve(build)).padEnd(14), times.padEnd(36), `differs by ${off.toPrecision(2)} of ${size.toPrecision(2)}`);
  }
}
await browser.close();
server.close();
