// Runs beaker's models with ONNX Runtime Web, for session_web.rs.
//
// Models run in web workers. This keeps the page responsive, and ending a worker is the only way to free the memory of a
// WebAssembly module. This file contains the code for both sides: the page (or another worker) imports it, and the
// workers run it.

const WORKER = 'beaker model';
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));

// The page's side ------------------------------------------------------------------------------------------------------

// Browsers close pages that use too much memory, and phones allow less. On these devices, only one model is open at a time.
const isPhone = /Android|iPhone|iPad/.test(navigator.userAgent);
const IS_WEBKIT = /AppleWebKit/.test(navigator.userAgent) && !/Chrome/.test(navigator.userAgent);
const LITTLE_MEMORY = (navigator.deviceMemory ?? (isPhone ? 4 : 8)) <= 4;
export const hasLittleMemory = () => LITTLE_MEMORY;

// ONNX Runtime reserves the addresses for as much memory as it may ever use, which are 4 GB. Safari on an iPhone soon has
// none left, because it returns those of a worker that has ended late or never. No model needs more than 450 MB.
const MB = 2 ** 20;
const MOST_MEMORY = 1024 * MB;
// If there is not enough memory, try again after so many milliseconds, with a smaller reservation.
const RETRIES = [[500, MOST_MEMORY], [2000, 512 * MB], [4000, 512 * MB]];
// How long a phone keeps ONNX Runtime for the next model, in milliseconds
const PATIENCE = 30_000;

// Models run one after the other, since they share the GPU or the CPU cores.
let turn = Promise.resolve();
const inTurn = work => (turn = turn.then(work, work));

// A web worker that answers questions in their order.
class Helper {
  waiting = [];

  constructor() {
    this.worker = new Worker(import.meta.url, { type: 'module', name: WORKER });
    this.worker.onmessage = ({ data }) => {
      const { resolve, reject } = this.waiting.shift();
      if ('error' in data) reject(Object.assign(new Error(data.error), data));
      else resolve(data.answer);
    };
    this.worker.onerror = event => this.fail(event.message ?? 'the worker does not start');
  }

  ask(question, transfer = []) {
    return new Promise((resolve, reject) => {
      this.waiting.push({ resolve, reject });
      this.worker.postMessage(question, transfer);
    });
  }

  fail(message) {
    this.waiting.splice(0).forEach(({ reject }) => reject(new Error(message)));
  }

  end() {
    this.model = undefined;
    this.worker.terminate();
    this.fail('the model was closed');
  }
}

// With little memory, all models take turns in this worker, so that ONNX Runtime starts only once.
let shared;
// The ways that have worked, and those that no other model has to try, because this browser or this page does not have
// them. With little memory, all models use the same way, because each change starts ONNX Runtime again.
const working = new Set(), missing = new Set();

export class WebModel {
  // `ways` lists how to run the model, separated by spaces, in the order in which to try them: webgpu, threads (wasm with
  // several threads) and thread. `ort` is the URL of the directory with ONNX Runtime Web.
  constructor(role, name, url, bytes, sha256, ways, ort) {
    this.file = { role, name, url, bytes, sha256 };
    this.ways = ways.split(' ');
    this.ort = ort;
  }

  get way() {
    return this.ways[0];
  }

  get isInMemory() {
    return this.runtime?.model === this;
  }

  // Starts ONNX Runtime, because `open` can only come after the whole file is here. If this fails, `open` tries again.
  begin() {
    inTurn(async () => {
      while (!this.isClosed && !(LITTLE_MEMORY && shared)) {
        this.skipMissing();
        const { way } = this;
        this.takeRuntime();
        try {
          await this.runtime.ask(['begin', way, this.ort, MOST_MEMORY]);
          this.begun = way;
          return;
        } catch (error) {
          this.stop();
          if (!error.isMissing) return;
          this.giveUp(error);
        }
      }
    }).catch(() => {});
  }

  // Downloads for about 100 ms and returns the number of bytes that are here, or undefined once the file is complete.
  async load() {
    if (this.content) return;
    this.loader ??= new Helper();
    let answer;
    try {
      answer = await this.loader.ask(['load', this.file]);
    } finally {
      if (typeof answer !== 'number') {
        this.loader.end();
        this.loader = undefined;
      }
    }
    if (typeof answer === 'number') return answer;
    this.content = answer;
  }

  // Returns JSON with the shapes of `inputs` and `outputs`, the `metadata`, and `trusted`: whether the outputs on this GPU
  // were found to be right before.
  open() {
    return inTurn(() => this.start());
  }

  // Takes and returns an array with a Float32Array for each input or output.
  run(inputs) {
    return inTurn(async () => {
      for (let again = false; ; again = true) {
        if (!this.isInMemory) await this.start();
        try {
          return await this.runtime.ask(['run', inputs]);
        } catch (error) {
          // The first time, try the same way again, because phones take the GPU away from pages in the background
          this.stop();
          if (again) this.giveUp(error);
          else console.warn(`beaker: loading ${this.file.name} again: ${error.message}`);
        }
      }
    });
  }

  // Remembers whether the outputs are right on this GPU. If not, the next call of `open` uses the next way.
  async judge(isRight) {
    if (this.way !== 'webgpu') return;
    await this.runtime.ask(['judge', isRight]);
    if (isRight) return;
    this.stop();
    this.giveUp(new Error('the outputs on this GPU are wrong'));
  }

  close() {
    this.isClosed = true;
    this.loader?.end();
    const { runtime } = this;
    if (!this.isInMemory || runtime !== shared || runtime.waiting.length) return this.stop();
    // Another model may come soon
    runtime.model = undefined;
    runtime.ask(['release']).catch(() => {});
    clearTimeout(runtime.rest);
    runtime.rest = setTimeout(() => {
      if (shared !== runtime || runtime.model) return;
      runtime.end();
      shared = undefined;
    }, PATIENCE);
  }

  // Frees the memory. The next run starts the model again.
  stop() {
    if (!this.isInMemory) return;
    this.runtime.end();
    if (this.runtime === shared) shared = undefined;
  }

  // Switches to the next way.
  giveUp(error) {
    if (this.isClosed || this.ways.length === 1) throw error;
    const failed = this.ways.shift();
    if (LITTLE_MEMORY || (error.isMissing && !working.has(failed))) missing.add(failed);
    console.warn(`beaker: cannot run ${this.file.name} with ${failed}, trying ${this.way}: ${error.message}`);
  }

  skipMissing() {
    while (this.ways.length > 1 && missing.has(this.way)) this.ways.shift();
  }

  // Returns whether ONNX Runtime has to start.
  takeRuntime() {
    if (!LITTLE_MEMORY) {
      this.stop();
      this.runtime = new Helper();
    } else {
      // A worker can start only one version of ONNX Runtime, with a fixed number of threads
      if (shared?.way !== this.way) {
        shared?.end();
        shared = undefined;
      }
      this.runtime = shared ?? Object.assign(new Helper(), { way: this.way });
    }
    const isNew = this.runtime !== shared;
    if (LITTLE_MEMORY) shared = this.runtime;
    this.runtime.model = this;
    return isNew;
  }

  async start() {
    for (let tries = 0, most = MOST_MEMORY; ; ) {
      if (this.isClosed) throw new Error('the model was closed');
      this.skipMissing();
      while ((await this.load()) !== undefined);
      const { content } = this;
      this.content = undefined;
      const isNew = !(this.begun === this.way && this.isInMemory) && this.takeRuntime();
      this.begun = undefined;
      try {
        const facts = await this.runtime.ask(['open', this.file, content, this.way, this.ort, most], [content.buffer]);
        working.add(this.way);
        return facts;
      } catch (error) {
        this.stop();
        this.content = error.content;
        if (!isNew) continue; // The worker may have lost the GPU or run out of memory with the models before
        if (!/memory/i.test(error.message) || tries === RETRIES.length) {
          this.giveUp(error);
          continue;
        }
        console.warn(`beaker: waiting for memory to open ${this.file.name}: ${error.message}`);
        let wait;
        [wait, most] = RETRIES[tries++];
        await sleep(wait);
      }
    }
  }
}

// The size of the part of a file that was downloaded before.
export async function stored(role, name) {
  try {
    return (await (await (await directory(role)).getFileHandle(name)).getFile()).size;
  } catch {
    return 0; // Not downloaded, or this browser does not store files, for example in a private window
  }
}

// The browser's private file system, which belongs to the site. Each model has a directory, with its file and with an
// empty file for each GPU that was checked.
async function directory(role) {
  const root = await navigator.storage.getDirectory();
  return (await root.getDirectoryHandle('beaker', { create: true })).getDirectoryHandle(role, { create: true });
}

// The worker's side ----------------------------------------------------------------------------------------------------

if (globalThis.name === WORKER) {
  let file, loading, run, release, note;
  let mostMemory;
  // ONNX Runtime has no option for this
  const { Memory } = WebAssembly;
  WebAssembly.Memory = function (limits) {
    return new Memory(limits.shared ? { ...limits, maximum: Math.min(limits.maximum, mostMemory / 65536) } : limits);
  };
  WebAssembly.Memory.prototype = Memory.prototype;

  const answers = {
    // Returns the number of bytes that are here, and at last all of them.
    async load(wanted) {
      loading ??= download(wanted);
      return (await loading.next()).value;
    },
    async begin(way, ort, most) {
      mostMemory = most;
      if (way === 'webgpu') return void await findGpu();
      const { InferenceSession } = await startOnCpu(ort, way);
      // There is no function for this. A file that is not a model fails, but only after the start.
      await InferenceSession.create(new Uint8Array(8), ON_CPU).catch(() => {});
    },
    // Takes the place of the model before.
    async open(wanted, content, way, ort, most) {
      await answers.release();
      file = wanted;
      mostMemory = most;
      const opened = await (way === 'webgpu' ? openOnGpu(content, ort) : openOnCpu(content, ort, way));
      ({ run, release } = opened);
      const facts = { inputs: opened.inputs, outputs: opened.outputs, metadata: metadata(content), trusted: false };
      if (opened.gpu) {
        // The outputs depend on the browser and its version, ONNX Runtime and the GPU
        const about = [navigator.userAgent, ort, opened.gpu].join();
        note = `${file.name}.${await digest(new TextEncoder().encode(about))}`;
        const has = async verdict => (await directory(file.role)).getFileHandle(`${note}.${verdict}`).then(() => true, () => false);
        if (await has('wrong').catch(() => false)) throw new Error('the outputs on this GPU were wrong before');
        facts.trusted = await has('right').catch(() => false);
      }
      return JSON.stringify(facts);
    },
    run: inputs => run(inputs),
    async release() {
      const last = release;
      run = release = undefined;
      await last?.();
    },
    async judge(isRight) {
      try {
        await (await directory(file.role)).getFileHandle(`${note}.${isRight ? 'right' : 'wrong'}`, { create: true });
      } catch {} // Then the next visit checks again
    },
  };
  let last = Promise.resolve();
  onmessage = ({ data: [question, ...details] }) => {
    last = last.then(async () => {
      try {
        const answer = await answers[question](...details);
        postMessage({ answer }, answer instanceof Uint8Array ? [answer.buffer] : []);
      } catch (error) {
        const content = details.find(detail => detail instanceof Uint8Array && detail.length); // For the next attempt
        postMessage({ error: error?.message ?? String(error), isMissing: error?.isMissing, content }, content ? [content.buffer] : []);
      }
    });
  };
}

const missingHere = message => Object.assign(new Error(message), { isMissing: true });

async function digest(bytes) {
  const sum = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
  return sum.reduce((text, byte) => text + byte.toString(16).padStart(2, '0'), '');
}

// Yields the number of bytes that are here about every 100 ms, and returns the content of the file. Everything that arrives
// is stored, so an interrupted download continues later.
async function* download({ role, name, url, bytes, sha256 }) {
  const content = new Uint8Array(bytes);
  let disk;
  for (const start = performance.now(); !disk; ) {
    try {
      disk = await (await (await directory(role)).getFileHandle(name, { create: true })).createSyncAccessHandle();
    } catch (error) {
      // Another tab is downloading it, or this browser does not store files
      if (error.name !== 'NoModificationAllowedError' || performance.now() - start > 60_000) break;
      yield 0;
      await sleep(100);
    }
  }
  try {
    let have = disk?.read(content, { at: 0 }) ?? 0;
    for (let wait = 1000, from = url; ; wait *= 2) {
      const before = have;
      try {
        if (have < bytes) {
          for await (have of fetched(from, content, have, disk)) yield have;
        }
        if ((await digest(content)) === sha256) break;
        have = 0;
        disk?.truncate(0);
        throw new Error('the file is damaged');
      } catch (error) {
        if (have > before) wait = 1000;
        if (wait > 16_000) throw new Error(`${url}: ${error.message}`);
        for (let left = wait; left > 0; left -= 100) {
          yield have;
          await sleep(100);
        }
        from = another(url);
      }
    }
  } finally {
    disk?.close();
  }
  await removeOthers(role, name).catch(() => {});
  return content;
}

// The same address for a retry. After a deployment, GitHub's CDN can report for ten minutes that a new file does not exist,
// but it takes a path with more slashes for another file (see `fresh` in beaker-gui/web/sw.js).
function another(url) {
  const slashes = '/'.repeat(1 + Math.floor(Date.now() / 5000) % 121);
  return url.replace(/[^/]*$/, name => slashes + name);
}

// Yields the number of bytes that are here, and at last all of them.
async function* fetched(url, content, have, disk) {
  // Without `no-store`, the browser's cache would keep a second copy
  const headers = have ? { Range: `bytes=${have}-` } : {};
  const response = await fetch(url, { headers, cache: disk ? 'no-store' : 'default' });
  if (!response.ok) throw new Error(`the server responds with status ${response.status}`);
  if (response.status !== 206) have = 0;
  const reader = response.body.getReader();
  let told = performance.now();
  for (let next = reader.read(); have < content.length; ) {
    const chunk = await Promise.race([next, sleep(100)]);
    if (chunk?.done) throw new Error('the connection was interrupted');
    if (chunk) {
      content.set(chunk.value, have);
      try {
        disk?.write(chunk.value, { at: have });
      } catch {
        disk = undefined; // The storage is full
      }
      have += chunk.value.length;
      next = reader.read();
    }
    if (performance.now() - told > 100) {
      yield have;
      told = performance.now();
    }
  }
  yield have;
}

// Removes the previous versions of a model, and what was found out about them.
async function removeOthers(role, name) {
  const files = await directory(role);
  for await (const other of files.keys()) {
    if (!other.startsWith(name)) await files.removeEntry(other);
  }
}

// The metadata of an ONNX file, which ONNX Runtime Web does not expose. It is field 14 of a Protocol Buffers message.
function metadata(file) {
  const found = {};
  const fields = (at, end, each) => {
    const number = () => {
      for (let value = 0, scale = 1; ; scale *= 128) {
        const byte = file[at++];
        value += (byte & 127) * scale;
        if (byte < 128) return value;
      }
    };
    while (at < end) {
      const tag = number();
      const size = number(); // Or the value, if the field is a number
      if (tag % 8 !== 2) continue;
      each(tag >> 3, at, at + size);
      at += size;
    }
  };
  fields(0, file.length, (field, start, end) => {
    if (field !== 14) return;
    const entry = ['', ''];
    fields(start, end, (part, start, end) => (entry[part - 1] = new TextDecoder().decode(file.subarray(start, end))));
    found[entry[0]] = entry[1];
  });
  return found;
}

const shapes = values => values.map(({ shape }) => shape);

const ON_CPU = { executionProviders: ['wasm'], logSeverityLevel: 3 }; // Only errors

async function startOnCpu(path, way) {
  if (way === 'threads' && !crossOriginIsolated) throw missingHere('this page may not use threads');
  const ort = await import(`${path}ort.wasm.min.mjs`);
  ort.env.wasm.wasmPaths = path;
  // By default half of the cores, but at most 4. With 3 or 4, all of 9 test pages in Playwright's WebKit on Linux crashed
  // after a few models. With 2, none of 5 did.
  if (way === 'thread') ort.env.wasm.numThreads = 1;
  else if (IS_WEBKIT) ort.env.wasm.numThreads = 2;
  return ort;
}

async function openOnCpu(content, path, way) {
  const ort = await startOnCpu(path, way);
  const session = await ort.InferenceSession.create(content, ON_CPU);
  const run = async inputs => {
    const tensors = session.inputMetadata.map(({ name, shape }, i) => [name, new ort.Tensor('float32', inputs[i], shape)]);
    const outputs = await session.run(Object.fromEntries(tensors));
    return session.outputNames.map(name => outputs[name].data);
  };
  return { inputs: shapes(session.inputMetadata), outputs: shapes(session.outputMetadata), run, release: () => session.release() };
}

async function findGpu() {
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw missingHere('WebGPU is not available');
  if (adapter.info.isFallbackAdapter) throw missingHere('the browser only emulates a GPU');
  return adapter.info;
}

// Uses graph capture: ONNX Runtime records the GPU commands of the first run and replays them in later runs, which saves
// much of the time. The inputs and outputs have to stay in the same buffers for that.
async function openOnGpu(content, path) {
  const { vendor, architecture, device: model, description } = await findGpu();
  // The JSPI build is smaller and starts faster, but not all browsers support it
  const ort = await import(`${path}${'Suspending' in WebAssembly ? 'ort.jspi.min.mjs' : 'ort.webgpu.min.mjs'}`);
  ort.env.wasm.wasmPaths = path;
  ort.env.wasm.numThreads = 1;
  ort.env.webgpu.powerPreference = 'high-performance';
  const session = await ort.InferenceSession.create(content, {
    executionProviders: ['webgpu'],
    enableGraphCapture: true,
    logSeverityLevel: 3, // Only errors
  });
  const device = await ort.env.webgpu.device;
  const lost = device.lost.then(({ message }) => Promise.reject(new Error(`the GPU is gone: ${message}`)));
  lost.catch(() => {});

  const { STORAGE, COPY_SRC, COPY_DST, MAP_READ } = GPUBufferUsage;
  const place = ({ name, shape }) => {
    const size = shape.reduce((a, b) => a * b, 4);
    // ONNX Runtime needs a multiple of 16 bytes
    const buffer = device.createBuffer({ size: Math.ceil(size / 16) * 16, usage: STORAGE | COPY_SRC | COPY_DST });
    return { name, size, buffer, tensor: ort.Tensor.fromGpuBuffer(buffer, { dataType: 'float32', dims: shape }) };
  };
  const from = session.inputMetadata.map(place);
  const to = session.outputMetadata.map(place);
  const tensors = places => Object.fromEntries(places.map(({ name, tensor }) => [name, tensor]));
  const copies = to.map(({ buffer }) => device.createBuffer({ size: buffer.size, usage: MAP_READ | COPY_DST }));

  // ONNX Runtime Web 1.31.1 counts the users of these buffers in a property of theirs, and releases them after the first
  // run, although the recording still needs them. So this adds one user, as soon as the first run submits its commands.
  const { queue } = device;
  let held = 0;
  queue.submit = commands => {
    delete queue.submit;
    for (const { buffer } of [...from, ...to]) {
      for (const key of Object.getOwnPropertySymbols(buffer)) if (++buffer[key][1]) held++;
    }
    queue.submit(commands);
  };

  const run = async inputs => {
    from.forEach(({ buffer }, i) => queue.writeBuffer(buffer, 0, inputs[i]));
    await session.run(tensors(from), tensors(to));
    if (held !== from.length + to.length) throw new Error('graph capture works differently in this version of ONNX Runtime Web');
    const encoder = device.createCommandEncoder();
    to.forEach(({ buffer }, i) => encoder.copyBufferToBuffer(buffer, 0, copies[i], 0, buffer.size));
    queue.submit([encoder.finish()]);
    await Promise.all(copies.map(copy => copy.mapAsync(GPUMapMode.READ)));
    return copies.map((copy, i) => {
      const values = new Float32Array(copy.getMappedRange().slice(0, to[i].size));
      copy.unmap();
      return values;
    });
  };
  return {
    inputs: shapes(session.inputMetadata),
    outputs: shapes(session.outputMetadata),
    gpu: [vendor, architecture, model, description].join(),
    run: inputs => Promise.race([run(inputs), lost]),
    async release() {
      await session.release();
      for (const { buffer } of [...from, ...to]) buffer.destroy();
      for (const copy of copies) copy.destroy();
    },
  };
}
