// Runs beaker's models with ONNX Runtime Web, for session_web.rs.
//
// Each open model has its own web worker. This keeps the page responsive, and it is the only way to free the memory of a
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
const inMemory = new Set();

// Models run one after the other, since they share the GPU or the CPU cores.
let turn = Promise.resolve();
const inTurn = work => (turn = turn.then(work, work));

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

  // Downloads for about 100 ms and returns the number of bytes that are here, or undefined once the file is complete.
  load() {
    this.worker ??= new Worker(import.meta.url, { type: 'module', name: WORKER });
    return this.ask('load', this.file);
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
        try {
          if (!inMemory.has(this)) await this.start();
          return await this.ask('run', inputs);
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
    await this.ask('judge', isRight);
    if (isRight) return;
    this.stop();
    this.giveUp(new Error('the outputs on this GPU are wrong'));
  }

  close() {
    this.isClosed = true;
    this.stop();
  }

  // Frees the memory. The next run starts the model again.
  stop() {
    inMemory.delete(this);
    this.worker?.terminate();
    this.worker = undefined;
    this.fail?.(new Error('the model was closed'));
  }

  // Switches to the next way.
  giveUp(error) {
    if (this.isClosed || this.ways.length === 1) throw error;
    const failed = this.ways.shift();
    console.warn(`beaker: cannot run ${this.file.name} with ${failed}, trying ${this.way}: ${error.message}`);
  }

  async start() {
    if (LITTLE_MEMORY) inMemory.forEach(other => other.stop());
    for (;;) {
      if (this.isClosed) throw new Error('the model was closed');
      while ((await this.load()) !== undefined);
      try {
        const facts = await this.ask('open', this.way, this.ort);
        inMemory.add(this);
        return facts;
      } catch (error) {
        this.stop();
        this.giveUp(error);
      }
    }
  }

  ask(...question) {
    return new Promise((resolve, reject) => {
      this.fail = reject;
      this.worker.onerror = event => reject(new Error(event.message ?? 'the worker does not start'));
      this.worker.onmessage = ({ data }) => ('error' in data ? reject(new Error(data.error)) : resolve(data.answer));
      this.worker.postMessage(question);
    });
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
  let file, loading, content, run, note;
  const answers = {
    async load(wanted) {
      if (content) return;
      file = wanted;
      loading ??= download(file);
      const { value, done } = await loading.next();
      if (!done) return value;
      content = value;
    },
    async open(way, ort) {
      const opened = await (way === 'webgpu' ? openOnGpu(content, ort) : openOnCpu(content, ort, way));
      run = opened.run;
      const facts = { inputs: opened.inputs, outputs: opened.outputs, metadata: metadata(content), trusted: false };
      if (opened.gpu) {
        // The outputs depend on the browser and its version, ONNX Runtime and the GPU
        const about = [navigator.userAgent, ort, opened.gpu].join();
        note = `${file.name}.${await digest(new TextEncoder().encode(about))}`;
        const has = async verdict => (await directory(file.role)).getFileHandle(`${note}.${verdict}`).then(() => true, () => false);
        if (await has('wrong').catch(() => false)) throw new Error('the outputs on this GPU were wrong before');
        facts.trusted = await has('right').catch(() => false);
      }
      content = undefined;
      return JSON.stringify(facts);
    },
    run: inputs => run(inputs),
    async judge(isRight) {
      try {
        await (await directory(file.role)).getFileHandle(`${note}.${isRight ? 'right' : 'wrong'}`, { create: true });
      } catch {} // Then the next visit checks again
    },
  };
  onmessage = async ({ data: [question, ...details] }) => {
    try {
      postMessage({ answer: await answers[question](...details) });
    } catch (error) {
      postMessage({ error: error?.message ?? String(error) });
    }
  };
}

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

async function openOnCpu(content, path, way) {
  if (way === 'threads' && !crossOriginIsolated) throw new Error('this page may not use threads');
  const ort = await import(`${path}ort.wasm.min.mjs`);
  ort.env.wasm.wasmPaths = path;
  // By default half of the cores, but at most 4. With 3 or 4, all of 8 test pages in Playwright's WebKit on Linux crashed
  // after a few models. With 2, none of 5 did.
  if (way === 'thread') ort.env.wasm.numThreads = 1;
  else if (IS_WEBKIT) ort.env.wasm.numThreads = 2;
  const session = await ort.InferenceSession.create(content, { executionProviders: ['wasm'], logSeverityLevel: 3 });
  const run = async inputs => {
    const tensors = session.inputMetadata.map(({ name, shape }, i) => [name, new ort.Tensor('float32', inputs[i], shape)]);
    const outputs = await session.run(Object.fromEntries(tensors));
    return session.outputNames.map(name => outputs[name].data);
  };
  return { inputs: shapes(session.inputMetadata), outputs: shapes(session.outputMetadata), run };
}

// Uses graph capture: ONNX Runtime records the GPU commands of the first run and replays them in later runs, which saves
// much of the time. The inputs and outputs have to stay in the same buffers for that.
async function openOnGpu(content, path) {
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('WebGPU is not available');
  const { vendor, architecture, device: model, description, isFallbackAdapter } = adapter.info;
  if (isFallbackAdapter) throw new Error('the browser only emulates a GPU');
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
  };
}
