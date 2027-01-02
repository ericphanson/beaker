// Tests how beaker/src/session_web.js downloads, stores and opens models when something goes wrong, with the quality and the
// species model. Exits with status 1 if a test fails.
//
//   node engine.mjs MODEL_DIR RUNTIME_DIR [BROWSERS]
//
// MODEL_DIR contains the ONNX files for browsers as <release>/<file>, and RUNTIME_DIR what `just web-runtime` made. BROWSER_ARGS
// has arguments for the browsers. ONLY runs the tests whose names contain it. GPU=1 adds tests for Chromium with WebGPU. Without a
// GPU, Chromium can emulate one, which is slow:
//
//   GPU=1 ONLY=GPU BROWSER_ARGS="--enable-unsafe-webgpu --use-webgpu-adapter=swiftshader" node engine.mjs MODEL_DIR RUNTIME_DIR chromium

import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { globSync, mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { createServer } from 'node:http';
import { createRequire } from 'node:module';
import { tmpdir } from 'node:os';
import { basename, join } from 'node:path';

const playwright = createRequire(import.meta.url)('playwright');
const [models, runtime, browsers = 'chromium,firefox,webkit'] = process.argv.slice(2);
const TYPES = { js: 'text/javascript', mjs: 'text/javascript', wasm: 'application/wasm' };

// The server notes the requests for models, and `trouble` can change its answers. It also notes who asks for anything that only a
// GPU needs.
let requests = [], trouble = null, forGpu = [];
// The names of other files whose first request fails
let absent = new Set();
// How many bytes the models may reserve in all, and what they have reserved. Like Safari on an iPhone, this does not return
// anything after a worker has ended.
let room = Infinity, reserved = [];
// What to break: `share` for shared memory, `help` for other threads, `die` for such a thread while it works, `store` for the
// storage, which is full for a moment
let broken = '';
// Imitates a GPU on which ONNX Runtime can open a model (`works`) or not (`fails`)
let gpu = '';
const PRELUDE = () => `if (globalThis.name === 'beaker model') {
  const { Memory } = WebAssembly;
  WebAssembly.Memory = function (limits) {
    if (!limits.maximum) return new Memory(limits);
    if (limits.shared && ${broken === 'share'}) throw new Error('Nothing can be shared');
    const request = new XMLHttpRequest();
    request.open('GET', '/memory?' + limits.maximum, false);
    request.send();
    if (request.status !== 200) throw new RangeError('Out of memory');
    return new Memory(limits);
  };
  WebAssembly.Memory.prototype = Memory.prototype;
  if (${broken === 'help'}) globalThis.Worker = function () { throw new Error('Workers do not work'); };
  let isFull = ${broken === 'store'};
  const { write } = FileSystemSyncAccessHandle.prototype;
  FileSystemSyncAccessHandle.prototype.write = function (part, options) {
    if (!isFull || options.at < 100_000) return write.call(this, part, options);
    isFull = false;
    throw new DOMException('The storage is full', 'QuotaExceededError');
  };
}
if (${!!gpu}) Object.defineProperty(navigator, 'gpu', { value: { requestAdapter: async () => ({ info: {} }) } });
if (${!!gpu}) globalThis.GPUBufferUsage ??= {};
if (globalThis.GPUAdapterInfo) Object.defineProperty(GPUAdapterInfo.prototype, 'isFallbackAdapter', { value: false });
`;
const DIES = `Atomics.wait = () => { throw new Error('This thread dies'); };\n`;
const RUNTIME = () => `export const env = { wasm: {}, webgpu: { device: { lost: new Promise(() => {}), queue: {} } } };
export const InferenceSession = { create() {
  if (${gpu === 'fails'}) throw new Error('This GPU does not work');
  return { inputMetadata: [], outputMetadata: [] };
} };`;
const server = createServer(async (request, response) => {
  const name = request.url.split('/').pop();
  const headers = { 'Content-Type': TYPES[name.split('.').pop()] ?? 'text/html' };
  // Only pages in the directory `isolated` may use threads
  if (request.url === '/isolated/') headers['Cross-Origin-Opener-Policy'] = 'same-origin';
  if (/^\/(isolated|runtime)/.test(request.url)) headers['Cross-Origin-Embedder-Policy'] = 'require-corp';
  if (name === 'favicon.ico') return response.writeHead(404).end();
  if (name === '') return response.writeHead(200, headers).end('<!doctype html>');
  if (name === 'session_web.js') return response.writeHead(200, headers).end(PRELUDE() + readFileSync(join(import.meta.dirname, '../../beaker/src', name)));
  if (name.startsWith('memory?')) {
    const bytes = Number(name.slice(7)) * 65536;
    const isThere = reserved.reduce((a, b) => a + b, bytes) <= room;
    if (isThere) reserved.push(bytes);
    return response.writeHead(isThere ? 200 : 507).end();
  }
  if (absent.delete(name)) return response.writeHead(503).end();
  if (name.startsWith('ort.') && gpu) return response.writeHead(200, headers).end(RUNTIME());
  const isOnnx = name.endsWith('.onnx');
  if (!gpu && (isOnnx || name.startsWith('ort'))) forGpu.push(name);
  let file = readFileSync(isOnnx ? join(models, decodeURIComponent(request.url)) : join(runtime, name));
  if (!isOnnx && !name.endsWith('.model')) {
    return response.writeHead(200, headers).end(name === 'helper.js' && broken === 'die' ? DIES + file : file);
  }
  const from = Number(request.headers.range?.match(/\d+/)[0] ?? 0);
  requests.push(from);
  const answer = trouble;
  if (answer?.once) trouble = null;
  if (answer?.status) return response.writeHead(answer.status).end();
  if (answer?.damage) (file = Buffer.from(file))[file.length >> 1] ^= 1;
  if (answer?.wait) await new Promise(resolve => setTimeout(resolve, answer.wait));
  response.writeHead(from ? 206 : 200, { 'Content-Length': file.length - from });
  if (!answer?.cut) return response.end(file.subarray(from));
  response.write(file.subarray(from, from + answer.cut), () => setTimeout(() => response.destroy(), 200));
});
await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
const url = `http://127.0.0.1:${server.address().port}/`;

// What a model has besides its ways
const file = kind => {
  const [path] = globSync(`*/*${kind}*.onnx`, { cwd: models });
  const bytes = readFileSync(join(models, path));
  return [kind, basename(path), url + path, bytes.length, createHash('sha256').update(bytes).digest('hex')];
};
const QUALITY = file('quality'), SPECIES = file('species');
const converted = Object.values(JSON.parse(readFileSync(join(runtime, 'models.json')))).find(({ file }) => file.startsWith('quality'));
const HALF = converted.bytes >> 1;

const closedAtAnyTime = way => async open => {
  for (const after of [0, 30, 100, 300]) {
    const page = await open();
    const [first, second] = await page.evaluate(async ([files, way, after]) => {
      const [first, second] = files.map(file => having(file, way));
      while ((await first.load()) !== undefined);
      const opened = first.open().then(() => 'open', error => error.message);
      await new Promise(resolve => setTimeout(resolve, after));
      first.close();
      const late = new Promise(resolve => setTimeout(resolve, 60_000, 'nothing happens'));
      return Promise.all([opened, second.open().then(() => 'open', error => error.message)].map(one => Promise.race([one, late])));
    }, [[SPECIES, QUALITY], way, after]);
    assert.ok(first === 'the model was closed' || (first === 'open' && after > 0), first);
    assert.equal(second, 'open', `after ${after} ms`);
    await page.close();
  }
};

const tests = {
  async 'a download continues after the connection breaks'(open) {
    const page = await open();
    trouble = { cut: HALF, once: true };
    assert.equal(await page.evaluate(score, QUALITY), 'ok');
    assert.equal(requests.length, 2);
    assert.ok(requests[1] > 0);
  },
  async 'a download continues on the next visit'(open) {
    const page = await open();
    trouble = { cut: HALF };
    // How much the model needs is only known when the list of models has arrived, so the test brings the number.
    await page.evaluate(async ([file, part]) => {
      const model = onCpu(file);
      while ((await model.load()) < part);
    }, [QUALITY, converted.bytes / 3]);
    await page.close();
    trouble = null, requests = [];
    const second = await open();
    assert.equal(await second.evaluate(score, QUALITY), 'ok');
    assert.ok(requests.length === 1 && requests[0] > 0, String(requests));
  },
  async 'a later visit downloads nothing, also if the site has a new version'(open) {
    const page = await open();
    const missing = page => page.evaluate(file => onCpu(file).missing(), QUALITY);
    assert.equal(await missing(page), converted.bytes);
    assert.equal(await page.evaluate(score, QUALITY), 'ok');
    requests = [];
    const later = await open({ runtime: 'runtime-2/' });
    assert.equal(await missing(later), undefined);
    assert.equal(await later.evaluate(score, QUALITY), 'ok');
    assert.deepEqual(requests, []);
  },
  async 'the files of older versions are removed'(open) {
    const names = await (await open()).evaluate(async file => {
      const root = await navigator.storage.getDirectory();
      const files = await (await root.getDirectoryHandle('beaker', { create: true })).getDirectoryHandle(file[0], { create: true });
      for (const name of [file[1], `${file[1]}.whole`]) await files.getFileHandle(name, { create: true });
      const model = onCpu(file);
      await model.open();
      return Array.fromAsync(files.keys());
    }, QUALITY);
    assert.deepEqual(names.sort(), [converted.file, `${converted.file}.whole`]);
  },
  async 'two tabs share one download'(open) {
    const pages = [await open(), await open()];
    trouble = { cut: HALF, once: true }; // So that it takes a second
    assert.deepEqual(await Promise.all(pages.map(page => page.evaluate(score, QUALITY))), ['ok', 'ok']);
    assert.ok(requests.length === 2 && requests[1] > 0, String(requests));
  },
  async 'a damaged file is downloaded again'(open) {
    const page = await open();
    trouble = { damage: true, once: true };
    assert.equal(await page.evaluate(score, QUALITY), 'ok');
    assert.deepEqual(requests, [0, 0]);
  },
  async 'a file that is damaged in the storage is downloaded again'(open) {
    const page = await open();
    assert.equal(await page.evaluate(score, QUALITY), 'ok');
    for (const damage of ['write(new Uint8Array(1000), { at: 0 })', 'truncate(10)']) {
      requests = [];
      await page.evaluate(([role, name, damage]) => new Promise((resolve, reject) => {
        const source = `onmessage = async () => {
          let files = await navigator.storage.getDirectory();
          for (const name of ['beaker', '${role}']) files = await files.getDirectoryHandle(name);
          const file = await (await files.getFileHandle('${name}')).createSyncAccessHandle();
          file.${damage};
          file.close();
          postMessage('done');
        }`;
        const worker = new Worker(URL.createObjectURL(new Blob([source])));
        worker.onmessage = resolve;
        worker.onerror = reject;
        worker.postMessage('start');
      }), [QUALITY[0], converted.file, damage]);
      assert.equal(await page.evaluate(score, QUALITY), 'ok', damage);
      assert.equal(requests.at(-1), 0, damage);
    }
  },
  async 'a program that does not arrive is tried again, without the model'(open) {
    const programs = ['one.wasm', 'one-relaxed.wasm', 'engine.js'];
    for (const names of [['models.json', 'fzstd.js', ...programs], programs]) {
      absent = new Set(names);
      const page = await open();
      assert.equal(await page.evaluate(score, QUALITY), 'ok');
      assert.equal(absent.size, 1, 'only one of the programs is needed');
      assert.deepEqual(requests, [0]);
      await page.close();
    }
  },
  async 'a file with a gap is not used'(open) {
    trouble = { cut: HALF, once: true };
    broken = 'store';
    assert.equal(await (await open()).evaluate(score, QUALITY), 'ok');
    assert.equal(requests.length, 2);
    broken = '';
    assert.equal(await (await open()).evaluate(score, QUALITY), 'ok');
    assert.ok(requests.length === 3 && requests[2] > 0, String(requests));
  },
  async 'a missing file is an error that says so'(open) {
    const page = await open();
    trouble = { status: 404 };
    assert.match(await page.evaluate(score, QUALITY), /quality-model.*404/);
  },
  // WebKit does not store files in a private window
  async 'a private window works, too'(open) {
    const page = await open({ isPrivate: true });
    assert.equal(await page.evaluate(score, QUALITY), 'ok');
  },
  async 'with little memory, all models are open on the CPU'(open) {
    const page = await open({ memory: 4 });
    const [inMemory, scores] = await page.evaluate(async files => {
      const [a, b] = files.map(onCpu);
      const pixels = Array.from([224, 280], side => new Float32Array(3 * side * side).fill(0.5));
      await a.open(), await b.open();
      const answers = await Promise.all([a.run([pixels[0]]), b.run([pixels[1], new Float32Array(3)]), a.run([pixels[0]])]);
      return [[a, b].map(model => model.isInMemory), [0, 2].map(i => answers[i][0][0])];
    }, [QUALITY, SPECIES]);
    assert.deepEqual(inMemory, [true, true]);
    assert.ok(scores[0] > 0 && scores[1] === scores[0], String(scores));
  },
  async 'without any memory there is an error that says so'(open) {
    const page = await open({ isIsolated: true });
    room = 0;
    assert.match(await page.evaluate(score, QUALITY), /out of memory/i);
  },
  async 'a model waits until there is memory'(open) {
    const page = await open();
    room = 0;
    setTimeout(() => { room = 2 ** 30; }, 1000);
    assert.equal(await page.evaluate(score, QUALITY), 'ok');
    assert.equal(reserved.length, 1);
  },
  async 'a GPU that fails is tried again on the next visit, which downloads nothing'(open) {
    const visit = async file => {
      const model = having(file, 'webgpu cpu');
      const missing = await model.missing();
      const { sizes } = await opened(model);
      return [missing, model.way, sizes];
    };
    trouble = { wait: 300 }; // So that there is some progress
    gpu = 'fails';
    assert.deepEqual(await (await open()).evaluate(visit, QUALITY), [QUALITY[3], 'cpu', [QUALITY[3], converted.bytes]]);
    // While `load` waits for the program, it may return a size, too
    const again = async () => (await (await open()).evaluate(visit, QUALITY)).slice(0, 2);
    assert.deepEqual(await again(), [undefined, 'cpu']);
    gpu = '';
    if (process.env.GPU) assert.deepEqual(await again(), [undefined, 'webgpu']);
    assert.equal(requests.length, 2);
  },
  async 'if ONNX Runtime does not arrive, it is tried again before the CPU'(open) {
    gpu = 'works';
    for (const name of ['ort.jspi.min.mjs', 'ort-wasm-simd-threaded.jspi.mjs', 'ort-wasm-simd-threaded.jspi.wasm']) {
      absent.add(name).add(name.replace('.jspi.min', '.webgpu.min').replace('.jspi', '.asyncify')); // For browsers without JSPI
    }
    const way = await (await open()).evaluate(async file => {
      const model = having(file, 'webgpu cpu');
      await opened(model);
      return model.way;
    }, QUALITY);
    assert.deepEqual([way, absent.size, requests], ['webgpu', 3, [0]]);
  },
  async 'a model comes back after its worker has failed'(open) {
    const isSame = await (await open()).evaluate(async file => {
      const model = onCpu(file), input = [new Float32Array(3 * 224 * 224).fill(0.5)];
      const [[before]] = await model.run(input);
      model.helper.worker.dispatchEvent(new ErrorEvent('error', { message: 'it is gone' }));
      return (await model.run(input))[0][0] === before;
    }, QUALITY);
    assert.ok(isSame);
  },
  async 'closing a model stops what it is doing'(open) {
    const page = await open();
    const errors = await page.evaluate(async file => {
      const model = onCpu(file);
      const opened = model.open().catch(error => error.message);
      model.close();
      return [await opened, await model.run([]).catch(error => error.message), model.isInMemory];
    }, SPECIES);
    assert.deepEqual(errors, ['the model was closed', 'the model was closed', false]);
  },
  'a model that is closed at any time does not hold up the next one': closedAtAnyTime('cpu'),
  // WebKit has one thread anyway
  async 'if several threads do not work, the models run with one'(open) {
    for (const what of ['', 'share', 'help', 'die']) {
      broken = what;
      const page = await open({ isIsolated: true, cores: 8 });
      const warnings = [];
      page.on('console', message => warnings.push(message.text()));
      const scores = await page.evaluate(async files => {
        const [a, b, c] = files.map(onCpu), input = [new Float32Array(3 * 224 * 224).fill(0.5)];
        const scores = [];
        // The thread that dies does so when it has to wait for the others, which it does not in each run
        for (let round = 0; round < 10; round++) scores.push((await a.run(input))[0][0]);
        for (const model of [b, c]) scores.push((await model.run(input))[0][0]);
        return scores;
      }, [QUALITY, QUALITY, QUALITY]);
      assert.ok(scores[0] > 0 && scores.every(score => score === scores[0]), `${what}: ${scores}`);
      const about = warnings.filter(text => text.includes('4 threads, trying one'));
      assert.equal(about.length, what && browser !== 'webkit' ? 1 : 0, `${what}: ${warnings}`);
      await page.close();
    }
  },
};
if (process.env.GPU) {
  tests['a model on the GPU that is closed at any time does not hold up the next one'] = closedAtAnyTime('webgpu'); // They take turns
  tests['a model comes back after the GPU process crashes'] = async open => {
    const page = await open();
    await page.evaluate(async file => {
      window.model = having(file, 'webgpu');
      await model.open();
      window.input = Float32Array.from({ length: 3 * 224 * 224 }, (_, i) => Math.sin(i / 99));
      window.before = (await model.run([input]))[0][0];
    }, QUALITY);
    const warnings = [];
    page.on('console', message => warnings.push(message.text()));
    const browser = await page.context().browser().newBrowserCDPSession();
    await browser.send('Browser.crashGpuProcess').catch(() => {});
    await new Promise(resolve => setTimeout(resolve, 2000));
    assert.equal(await page.evaluate(async () => (await model.run([input]))[0][0] - before), 0);
    assert.match(warnings.join(), /loading quality-model.* again/);
  };
  tests['models that take turns on the GPU give the same outputs as alone'] = async open => {
    const visit = async ([files, rounds]) => {
      const models = files.map(file => having(file, 'webgpu'));
      const answers = [];
      for (let round = 0; round < rounds; round++) {
        for (const [i, model] of models.entries()) {
          const { inputs } = JSON.parse(await model.open());
          const pixels = inputs.map(shape => Float32Array.from({ length: shape.reduce((a, b) => a * b) }, (_, k) => 0.5 + 0.4 * Math.sin(k / 99)));
          for (const again of [1, 2]) answers.push([i, (await model.run(pixels)).map(output => Array.from(output.filter((_, k) => k % 97 === 0)))]);
        }
      }
      const isInMemory = models.map(model => model.isInMemory);
      models.forEach(model => model.close());
      return [answers, isInMemory];
    };
    const files = ['detector', 'species', 'quality', 'cutout'].map(file);
    const [alone] = await (await open()).evaluate(visit, [files, 1]);
    reserved = [];
    const [turns, isInMemory] = await (await open({ memory: 4 })).evaluate(visit, [files, 3]);
    assert.deepEqual([reserved, isInMemory], [[2 ** 30], [false, false, false, true]]);
    const values = answers => answers.flat(Infinity);
    for (const [i, answer] of turns) {
      const right = values(alone.find(([k]) => k === i)[1]);
      const most = values(answer).reduce((most, value, k) => Math.max(most, Math.abs(value - right[k])), 0);
      assert.ok(right.some(Boolean) && most < 1e-3 * Math.max(...right.map(Math.abs)), `${files[i][1]} differs by ${most}`);
    }
  };
  tests['ONNX Runtime waits until there is memory'] = async open => {
    const page = await open();
    room = 0;
    setTimeout(() => { room = 2 ** 30; }, 1500);
    assert.equal(await page.evaluate(async file => (await having(file, 'webgpu').run([new Float32Array(3 * 224 * 224)])).length, QUALITY), 1);
    assert.equal(reserved.length, 1);
  };
  tests['half of the memory is enough for ONNX Runtime'] = async open => {
    const page = await open();
    room = 2 ** 29;
    await page.evaluate(file => having(file, 'webgpu').open(), SPECIES);
    assert.deepEqual(reserved, [2 ** 29]);
  };
  tests['a GPU with wrong outputs is not used again, and the next visit downloads nothing'] = async open => {
    const visit = async file => {
      const model = having(file, 'webgpu cpu'), ways = [];
      const missing = await model.missing();
      await model.open();
      ways.push(model.way);
      if (model.way === 'webgpu') {
        await model.judge(false);
        await model.open();
        ways.push(model.way);
      }
      return [missing, ways];
    };
    assert.deepEqual(await (await open()).evaluate(visit, QUALITY), [QUALITY[3], ['webgpu', 'cpu']]);
    assert.equal(requests.length, 2);
    assert.deepEqual(await (await open()).evaluate(visit, QUALITY), [undefined, ['cpu']]);
    assert.equal(requests.length, 2);
  };
  tests['a GPU that fails while it is checked is an error, and then the CPU runs the model'] = async open => {
    const [error, way, { facts }] = await (await open()).evaluate(async file => {
      const model = having(file, 'webgpu cpu');
      await model.open();
      const helper = Object.getPrototypeOf(model.helper), { ask } = helper;
      helper.ask = function ([question, ...details], content) {
        return question === 'run' ? Promise.reject(new Error('the GPU is gone')) : ask.call(this, [question, ...details], content);
      };
      const error = await model.run([]).catch(error => error.message);
      return [error, model.way, await opened(model)];
    }, QUALITY);
    assert.deepEqual([error, way, facts.inputs.length], ['another file is needed', 'cpu', 1]);
  };
} else {
  tests['without a GPU, the CPU runs the models'] = async open => {
    const [way, takes] = await (await open({ memory: 4 })).evaluate(async file => {
      const model = having(file, 'webgpu cpu');
      await model.open();
      await fetchRuntime('webgpu cpu', runtime);
      return [model.way, await takesTurns('webgpu cpu')];
    }, QUALITY);
    assert.deepEqual([way, takes], ['cpu', false]);
  };
}

// Runs in the page. Returns `ok` or an error message.
async function score(file) {
  try {
    const model = onCpu(file);
    const { inputs, outputs, metadata } = (await opened(model)).facts;
    const [[score]] = await model.run(inputs.map(shape => new Float32Array(shape.reduce((a, b) => a * b)).fill(0.5)));
    model.close();
    return Number.isFinite(score) && score < 100 && outputs[0].length === 2 && metadata ? 'ok' : `score ${score}`;
  } catch (error) {
    return error.message;
  }
}

let browser;
for (browser of browsers.split(',')) {
  for (const [name, test] of Object.entries(tests)) {
    if (!name.includes(process.env.ONLY ?? '')) continue;
    const profile = mkdtempSync(join(tmpdir(), 'beaker-'));
    const context = await playwright[browser].launchPersistentContext(profile, { args: process.env.BROWSER_ARGS?.split(' ') });
    let hidden;
    const open = async ({ memory, cores, isPrivate, isIsolated, runtime = 'runtime/' } = {}) => {
      if (isPrivate) hidden = await playwright[browser].launch();
      const page = await (isPrivate ? hidden : context).newPage();
      await page.goto(isIsolated ? `${url}isolated/` : url);
      await page.evaluate(async ([device, runtime]) => {
        for (const [key, value] of Object.entries(device)) if (value) Object.defineProperty(navigator, key, { value });
        Object.assign(window, await import('./session_web.js'), { runtime });
        window.having = (file, ways) => new WebModel(...file, ways, runtime);
        window.onCpu = file => having(file, 'cpu');
        // Like session_web.rs. `sizes` are those of the files that it has shown during the downloads.
        window.opened = async model => {
          for (const sizes = new Set(); ; ) {
            while ((await model.load()) !== undefined) if (model.bytes) sizes.add(model.bytes);
            const facts = await model.open();
            if (facts) return { facts: JSON.parse(facts), sizes: [...sizes] };
          }
        };
      }, [{ deviceMemory: memory, hardwareConcurrency: cores }, url + runtime]);
      return page;
    };
    [requests, trouble, absent, reserved, room, broken, gpu, forGpu] = [[], null, new Set(), [], Infinity, '', '', []];
    const start = performance.now();
    try {
      await test(open);
      if (!process.env.GPU) assert.deepEqual(forGpu, [], 'nothing of this is needed on the CPU');
      console.log(`${browser}: ${name}: ok, ${((performance.now() - start) / 1000).toFixed(1)} s`);
    } catch (error) {
      console.log(`${browser}: ${name}: FAILED\n${error.stack}`);
      process.exitCode = 1;
    }
    await hidden?.close();
    await context.close();
    rmSync(profile, { recursive: true, force: true });
  }
}
server.close();
