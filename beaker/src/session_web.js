// Runs beaker's models, for session_web.rs: with ONNX Runtime Web on the GPU, or with beaker's own engine (beaker-engine/) on the CPU.
//
// Models run in web workers. This keeps the page responsive, and ending a worker is the only way to free the memory of a
// WebAssembly module. This file contains the code for both sides: the page (or another worker) imports it, and the
// workers run it.

const WORKER = 'beaker model';
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));

// The page's side ------------------------------------------------------------------------------------------------------

// Browsers close pages that use too much memory, and phones allow less.
const isPhone = /Android|iPhone|iPad/.test(navigator.userAgent);
const LITTLE_MEMORY = (navigator.deviceMemory ?? (isPhone ? 4 : 8)) <= 4;
export const hasLittleMemory = () => LITTLE_MEMORY;

// ONNX Runtime reserves the addresses for as much memory as it may ever use, which are 4 GB. Safari on an iPhone soon has
// none left, because it returns those of a worker that has ended late or never. No model needs more than 450 MB.
const MB = 2 ** 20;
const MOST_MEMORY = 1024 * MB;
// If there is not enough memory, try again after so many milliseconds, with a smaller reservation for ONNX Runtime.
const RETRIES = [[500, MOST_MEMORY], [2000, 512 * MB], [4000, 512 * MB]];
// How long a phone keeps ONNX Runtime for the next model, in milliseconds
const PATIENCE = 30_000;

// Models that share the GPU run one after the other.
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
    if (this.problem) return Promise.reject(new Error(this.problem));
    return new Promise((resolve, reject) => {
      this.waiting.push({ resolve, reject });
      this.worker.postMessage(question, transfer);
    });
  }

  fail(message) {
    this.problem ??= message;
    this.waiting.splice(0).forEach(({ reject }) => reject(new Error(message)));
  }

  end() {
    this.model = undefined;
    this.worker.terminate();
    this.fail('the model was closed');
  }
}

async function get(url, options) {
  const answer = await fetch(url, { priority: 'low', ...options }); // Photos on the screen are more urgent
  if (answer.ok) return answer;
  const advice = answer.status === 404 ? '. If the site has a new version, load the page again' : '';
  throw new Error(`the server responds with status ${answer.status}${advice}`);
}

// Downloads something: `work` gets the address. If this fails, it tries again after 1, 2, 4, 8 and 16 seconds, because the
// connection may come back. The waits start over whenever `progress` has grown. Without a network and any progress, it soon
// gives up.
async function retried(url, work, progress = () => 0) {
  for (let wait = 1000, from = url; ; wait *= 2) {
    const before = progress();
    try {
      return await work(from);
    } catch (error) {
      if (progress() > before) wait = 1000;
      const { onLine } = navigator;
      if (wait > (onLine || progress() ? 16_000 : 2000)) {
        throw new Error(onLine ? `${url}: ${error.message}` : 'there is no network connection');
      }
      await sleep(wait);
      from = another(url);
    }
  }
}

// The same address for a retry. After a deployment, GitHub's CDN can report for ten minutes that a new file does not exist,
// but it takes a path with more slashes for another file (see `fresh` in beaker-gui/web/sw.js). Browsers also remember that a
// script could not be imported.
function another(url) {
  const slashes = '/'.repeat(1 + Math.floor(Date.now() / 5000) % 121);
  return url.replace(/[^/]*$/, name => slashes + name);
}

// Remembers what `work` promises, for all models. It forgets a failure, but only after a moment, so that those who come right
// after it do not wait for the same once more.
const known = new Map();
function once(key, work) {
  if (known.has(key)) return known.get(key);
  const promise = work();
  known.set(key, promise);
  promise.catch(() => setTimeout(() => known.get(key) === promise && known.delete(key), 400));
  return promise;
}

const compile = (url, answer) => once(url, () => WebAssembly.compileStreaming(answer ?? get(url)));

// Downloads what runs the models in this way. Returns the addresses of the program and of its scripts.
const fetchProgram = (way, runtime, count = threads) => once(way + count, async () => {
  const read = async url => (await get(url)).arrayBuffer();
  // Compiles the program while it is downloaded. This can take much longer, so nobody waits for it here.
  const readAndCompile = async url => {
    const answer = await get(url), copy = answer.clone();
    compile(url, answer);
    await copy.arrayBuffer();
  };
  const fetched = (name, work = read) => retried(runtime + name, async from => (await work(from), from));
  if (way === 'webgpu') {
    // Without a model, the result of compiling it would stay in memory
    const program = fetched(`${BUILD.wasm}.wasm`, LITTLE_MEMORY ? read : readAndCompile);
    return Promise.all([program, fetched(BUILD.script), fetched(`${BUILD.wasm}.mjs`)]);
  }
  const scripts = await Promise.all(['engine.js', 'helper.js', 'fzstd.js'].map(name => fetched(name)));
  const { program } = await import(scripts[0]);
  return [await fetched(program(count), readAndCompile), ...scripts];
});

// With little memory, the models take turns in this worker on the GPU, so that ONNX Runtime starts only once.
let shared;
// Whether a model has run on the GPU, and why no other model has to try it, if so
let gpuWorks = false, noGpu;

// By default half of the cores, but at most 4. WebKit sometimes crashes with more than one (evaluation/web/crashes.mjs). If a
// model fails with several threads, all models have only one from then on.
const IS_WEBKIT = /AppleWebKit/.test(navigator.userAgent) && !/Chrome/.test(navigator.userAgent);
let threads = crossOriginIsolated && !IS_WEBKIT ? Math.min(4, Math.ceil(navigator.hardwareConcurrency / 2)) : 1;

// The file for beaker's engine that `just web-runtime` made of an ONNX file
async function forEngine({ role, name, url, base }, runtime, keepsOnnx) {
  const converted = await once('converted', () => retried(`${runtime}models.json`, async from => (await get(from)).json()));
  const { file, bytes, sha256 } = converted[url.split('/').slice(-2).join('/')];
  const scripts = { unpack: `${runtime}fzstd.js`, engine: `${runtime}engine.js` };
  const own = { role, name: file, url: runtime + file, bytes, sha256, ...scripts, besides: keepsOnnx ? name : undefined };
  return { ...own, base: base && await forEngine(base, runtime, keepsOnnx) };
}

// The files that a model needs. That of an add-on (tools/add_on.py) belongs after that of the model that it extends.
const partsOf = file => (file.base ? [file.base, file] : [file]);

// How many bytes of them have to be downloaded
async function missingOf(file) {
  const missing = partsOf(file).map(async part => (await isMarked(part) ? 0 : part.bytes));
  return (await Promise.all(missing)).reduce((a, b) => a + b);
}

export class WebModel {
  // `ways` lists how to run the model, separated by spaces, in the order in which to try them: webgpu, with this ONNX file, and
  // cpu. `runtime` is the URL of the directory that `just web-runtime` made. `base` is the model that an add-on extends.
  constructor(role, name, url, bytes, sha256, ways, runtime, base) {
    this.onnx = { role, name, url, bytes, sha256, base: base?.onnx };
    this.ways = ways.split(' ');
    this.runtime = runtime;
  }

  get way() {
    return this.ways[0];
  }

  // How much has to be downloaded for this way, once it is known
  get bytes() {
    return this.file && (this.total || this.file.bytes);
  }

  // An add-on that fails with several threads, or on the GPU, changes nothing for other models.
  get threads() {
    return this.hasOneThread ? 1 : threads;
  }

  get isInMemory() {
    return this.helper?.model === this;
  }

  inTurn(work) {
    if (this.way === 'webgpu') return inTurn(work);
    return (this.turn = (this.turn ?? turn).then(work, work));
  }

  // Finds out whether there is a GPU, and which file to use.
  choose() {
    this.choosing ??= (async () => {
      while (this.way === 'webgpu') {
        try {
          if (noGpu) throw noGpu;
          const gpu = await findGpu();
          for (const part of partsOf(this.onnx)) {
            if (!(await has(part, `${await noteOn(gpu, part, this.runtime)}.wrong`))) continue;
            throw new Error('the outputs on this GPU were wrong before');
          }
          break;
        } catch (error) {
          this.giveUp(error);
        }
      }
      const file = this.way === 'webgpu' ? this.onnx : await forEngine(this.onnx, this.runtime, this.keepsOnnx);
      this.total = await missingOf(file);
      this.file = file;
    })();
    this.choosing.catch(() => { this.choosing = undefined; });
    return this.choosing;
  }

  // The size of its own file, without that of `base`. Undefined if the file is here.
  async missing() {
    await Promise.race([this.choose(), sleep(1000)]).catch(() => {});
    const file = this.file ?? this.onnx; // The files for both ways are about as large
    return await isMarked(file) ? undefined : file.bytes;
  }

  // Downloads for about 100 ms and returns the number of bytes that are here, or undefined once everything that the model
  // needs is here, also the program that runs it.
  async load() {
    this.isStillOpen();
    if (!this.file && !(await Promise.race([this.choose().then(() => true), sleep(100)]))) return 0;
    const program = fetchProgram(this.way, this.runtime, this.threads);
    if (!this.content) {
      this.loader ??= new Helper();
      const answer = await this.loader.ask(['load', this.file]).catch(error => error);
      if (typeof answer === 'number') return answer;
      this.loader.end();
      this.loader = undefined;
      if (answer instanceof Error) throw answer;
      this.content = answer;
    }
    // Not all of them, because something is still missing
    return Promise.race([program.then(() => {}), sleep(100).then(() => this.bytes - 1)]);
  }

  // Returns JSON with the shapes of `inputs` and `outputs`, the `metadata`, and `trusted`: whether the outputs on this GPU
  // were found to be right before. Returns nothing if another file has to be loaded first: then call `load` and `open` again.
  async open() {
    this.isOpening = true;
    await this.choose();
    const facts = await this.inTurn(() => this.start());
    this.isOpening = !facts || (this.way === 'webgpu' && !facts.trusted); // Until `judge`
    return facts && JSON.stringify(facts);
  }

  // Takes and returns an array with a Float32Array for each input or output. If the GPU fails before `judge` has said that it
  // is right, this throws an error, and `open` uses the next way.
  run(inputs) {
    return this.inTurn(async () => {
      for (let again = false; ; again = true) {
        if (!this.isInMemory && !(await this.start())) throw new Error('another file is needed');
        try {
          return await this.helper.ask(['run', inputs]);
        } catch (error) {
          // The first time, try the same way again, because phones take the GPU away from pages in the background
          this.stop();
          if (again || (this.way === 'cpu' && this.threads > 1)) this.giveUp(error);
          else console.warn(`beaker: loading ${this.onnx.name} again: ${error.message}`);
        }
      }
    });
  }

  // Remembers whether the outputs are right on this GPU. If not, the next call of `open` uses the next way.
  async judge(isRight) {
    if (this.way !== 'webgpu') return;
    await this.helper.ask(['judge', isRight]);
    this.isOpening = !isRight;
    if (isRight) return;
    this.stop();
    this.giveUp(new Error('the outputs on this GPU are wrong'));
  }

  close() {
    this.isClosed = true;
    this.loader?.end();
    const { helper } = this;
    if (!this.isInMemory || helper !== shared || helper.waiting.length) return this.stop();
    // Another model may come soon
    helper.model = undefined;
    helper.ask(['release']).catch(() => {});
    clearTimeout(helper.rest);
    helper.rest = setTimeout(() => {
      if (shared !== helper || helper.model) return;
      helper.end();
      shared = undefined;
      known.clear();
    }, PATIENCE);
  }

  // Frees the memory. The next run starts the model again.
  stop() {
    if (!this.isInMemory) return;
    this.helper.end();
    if (this.helper === shared) shared = undefined;
  }

  // Switches to one thread or to the next way.
  giveUp(error) {
    if (this.isClosed) throw error;
    const warn = what => console.warn(`beaker: cannot run ${this.onnx.name} with ${what}: ${error.message}`);
    const isAddOn = !!this.onnx.base;
    if (this.way === 'cpu' && this.threads > 1) {
      warn(`${this.threads} threads, trying one`);
      if (isAddOn) this.hasOneThread = true;
      else threads = 1;
      return;
    }
    if (this.ways.length === 1) throw error;
    if ((LITTLE_MEMORY && !isAddOn) || (error.isMissing && !gpuWorks)) {
      noGpu = error;
      if (!error.isMissing) known.clear(); // ONNX Runtime
    }
    if (gpuWorks || !error.isMissing) this.keepsOnnx = true; // The next visit tries it again
    if (!error.isMissing) warn(`${this.way}, trying ${this.ways[1]}`);
    this.ways.shift();
    this.forget();
  }

  // Then `load` chooses the file again, and downloads it if it is not here.
  forget() {
    this.file = this.content = this.choosing = undefined;
  }

  // Returns whether the worker is new.
  takeHelper() {
    const canShare = LITTLE_MEMORY && this.way === 'webgpu';
    if (!canShare) this.stop();
    this.helper = (canShare && shared) || new Helper();
    const isNew = this.helper !== shared;
    if (canShare) shared = this.helper;
    this.helper.model = this;
    return isNew;
  }

  isStillOpen() {
    if (this.isClosed) throw new Error('the model was closed');
  }

  // Returns nothing if another file is needed while the model is opened, because the caller shows the progress of the download.
  async start() {
    let most = MOST_MEMORY;
    for (let tries = 0; ; ) {
      if (!this.file && this.isOpening) return;
      while ((await this.load()) !== undefined);
      this.isStillOpen();
      const { content, file, way } = this;
      const limit = way === 'webgpu' ? most : this.threads;
      const [program, ...scripts] = await fetchProgram(way, this.runtime, this.threads);
      const module = await compile(program);
      this.isStillOpen();
      this.content = undefined;
      const isNew = this.takeHelper();
      try {
        const facts = await this.helper.ask(['open', file, content, way, this.runtime, module, scripts, limit], [content.buffer]);
        gpuWorks ||= way === 'webgpu';
        return facts;
      } catch (error) {
        this.stop();
        this.content = error.content ?? (content.length ? content : undefined); // It is empty if the worker has it
        if (!isNew) continue; // The worker may have lost the GPU or run out of memory with the models before
        if (error.isUnreadable && !this.wasUnreadable) {
          this.wasUnreadable = true;
          this.forget(); // `load` checks the stored file, and downloads it again if it is damaged
        } else if (/memory/i.test(error.message) && tries < RETRIES.length) {
          console.warn(`beaker: waiting for memory to open ${file.name}: ${error.message}`);
          let wait;
          [wait, most] = RETRIES[tries++];
          await sleep(wait);
        } else {
          this.giveUp(error);
        }
      }
    }
  }
}

const hasGpu = async ways => ways.includes('webgpu') && !noGpu && findGpu().then(() => true, () => false);

// Downloads what is going to run the models in this browser. A service worker or the browser's cache keeps it.
export async function fetchRuntime(ways, runtime) {
  await fetchProgram(await hasGpu(ways) ? 'webgpu' : 'cpu', runtime);
}

// Whether only one model is open at a time. On the CPU, a model needs at most 52 MB.
export const takesTurns = async ways => LITTLE_MEMORY && hasGpu(ways);

// Whether it is faster to open a model twice and to run both at the same time. A GPU runs one model after the other, and with
// two cores, both are already busy.
export const fitsTwice = async ways => navigator.hardwareConcurrency > 2 && !await hasGpu(ways);

// The size of the part of a file that was downloaded before.
async function stored({ role, name }) {
  try {
    return (await (await (await directory(role)).getFileHandle(name)).getFile()).size;
  } catch {
    return 0; // Not downloaded, or this browser does not store files, for example in a private window
  }
}

// The browser's private file system, which belongs to the site. Each model has a directory, with its file, an empty file
// that says that it is complete, and an empty file for each GPU that was checked.
async function directory(role) {
  const root = await navigator.storage.getDirectory();
  return (await root.getDirectoryHandle('beaker', { create: true })).getDirectoryHandle(role, { create: true });
}

// The worker's side ----------------------------------------------------------------------------------------------------

if (globalThis.name === WORKER) {
  let file, loading, have, run, release, note;
  let mostMemory = Infinity, build;
  // ONNX Runtime has no options for these two
  const { instantiate } = WebAssembly;
  WebAssembly.instantiate = async (source, imports) => (source instanceof WebAssembly.Module
    ? instantiate(source, imports) : { module: build, instance: await instantiate(build, imports) });
  const { Memory } = WebAssembly;
  WebAssembly.Memory = function (limits) {
    return new Memory(limits.shared ? { ...limits, maximum: Math.min(limits.maximum, mostMemory / 65536) } : limits);
  };
  WebAssembly.Memory.prototype = Memory.prototype;

  const answers = {
    // Returns the number of bytes that are here after 100 ms, and at last all of them. If they are stored, there is no download,
    // so it waits for them.
    async load(wanted) {
      loading ??= assemble(wanted, now => { have = now; });
      for (;;) {
        const answer = await Promise.race([loading, sleep(100)]) ?? have;
        if (answer !== undefined) return answer;
      }
    },
    // Takes the place of the model before.
    async open(wanted, content, way, runtime, module, scripts, limit) {
      await answers.release();
      file = wanted;
      if (way === 'webgpu') [build, mostMemory] = [module, limit];
      const opened = await (way === 'webgpu' ? openOnGpu(content, file, scripts) : openOnCpu(content, module, scripts, limit));
      ({ run, release } = opened);
      note = opened.gpu && await noteOn(opened.gpu, file, runtime);
      return { ...opened.facts, trusted: !!note && await has(file, `${note}.right`) };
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
        // An unpacked base can't be checked, so it would be downloaded again. If it is damaged, its own model finds out.
        const suspects = error?.isUnreadable ? (file.engine ? [file] : partsOf(file)) : [];
        await Promise.all(suspects.map(unmark)).catch(() => {});
        const content = details.find(detail => detail instanceof Uint8Array && detail.length); // For the next attempt
        const { message = String(error), isMissing, isUnreadable } = error ?? {};
        postMessage({ error: message, isMissing, isUnreadable, content }, content ? [content.buffer] : []);
      }
    });
  };
}

const missingHere = message => Object.assign(new Error(message), { isMissing: true });

// What was found out about the outputs of a file depends on the browser and its version, ONNX Runtime and the GPU.
async function noteOn(gpu, { name }, runtime) {
  return `${name}.${await digest(new TextEncoder().encode([navigator.userAgent, runtime, gpu].join()))}`;
}

const has = ({ role }, name) => directory(role).then(files => files.getFileHandle(name)).then(() => true, () => false);

async function digest(bytes) {
  const sum = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
  return sum.reduce((text, byte) => text + byte.toString(16).padStart(2, '0'), '');
}

// Remembers that a file is complete, right and unpacked, because finding out takes seconds on a slow phone.
const mark = ({ role, name }) => directory(role).then(files => files.getFileHandle(`${name}.whole`, { create: true }));
const isMarked = file => has(file, `${file.name}.whole`);
const unmark = ({ role, name }) => directory(role).then(files => files.removeEntry(`${name}.whole`));

// Returns the content of a model that may consist of two files, and meanwhile tells how many of the missing bytes are here.
async function assemble(file, tell) {
  const contents = [];
  let before = 0;
  for (const part of partsOf(file)) {
    const isHere = await isMarked(part), start = before;
    contents.push(await download(part, now => tell(isHere ? start : start + now)));
    if (!isHere) before += part.bytes;
  }
  const [base, own] = contents;
  if (!own) return base;
  if (file.engine) return (await retried(file.engine, from => import(from))).join(base, own);
  // If a Protocol Buffers message has a field twice, readers add the lists of the second one to those of the first. An ONNX file is
  // such a message, so the two files in a row are a model with the steps, weights and outputs of both.
  const all = new Uint8Array(base.length + own.length);
  all.set(base);
  all.set(own, base.length);
  return all;
}

// Returns the content of the file, and meanwhile tells how many bytes are here. Everything that arrives is stored, so an
// interrupted download continues later. A complete file is unpacked, and takes the place of what has arrived.
async function download(file, tell) {
  const { role, name, url, bytes, sha256, unpack } = file;
  let content = new Uint8Array(bytes);
  let disk;
  for (let there = 0, moved = performance.now(); !disk; ) {
    try {
      disk = await (await (await directory(role)).getFileHandle(name, { create: true })).createSyncAccessHandle();
    } catch (error) {
      // WebKit has another name for it
      if (!['NoModificationAllowedError', 'InvalidStateError'].includes(error.name)) break; // This browser does not store files
      // Another tab or another worker is downloading it
      const now = await stored(file);
      if (now > there) [there, moved] = [Math.min(now, bytes), performance.now()];
      if (performance.now() - moved > 60_000) break;
      tell(there);
      await sleep(100);
    }
  }
  let isStored = !!disk, isNew = false;
  const store = (part, at) => {
    try {
      if (isStored) isStored = disk.write(part, { at }) === part.length;
    } catch {
      isStored = false; // The storage is full. After a gap, the rest would be useless
    }
  };
  try {
    if (disk && await isMarked(file)) {
      content = new Uint8Array(disk.getSize());
      disk.read(content, { at: 0 });
      return content;
    }
    let have = disk?.read(content, { at: 0 }) ?? 0;
    tell(have);
    await retried(url, async from => {
      if (have < bytes) {
        isNew = true;
        await fetchRest(from, have, bytes, !!disk, (part, at) => {
          content.set(part, at);
          store(part, at);
          tell(have = at + part.length);
        });
      }
      if ((await digest(content)) === sha256) return;
      have = 0;
      disk?.truncate(0);
      isStored = !!disk;
      throw new Error('the file is damaged');
    }, () => have);
    if (unpack) {
      const { decompress } = await retried(unpack, from => import(from));
      content = decompress(content);
      if (isStored) disk.truncate(0);
      store(content, 0);
    }
    if (isStored) await mark(file).catch(() => {}); // Before another tab can open the file
  } finally {
    disk?.close();
  }
  if (isNew || unpack) await removeOthers(file).catch(() => {}); // A verified file for the GPU keeps the one for the CPU
  return content;
}

// Gives the parts of the file that are not here to `take`, each with its place.
async function fetchRest(url, have, bytes, isStored, take) {
  // Without `no-store`, the browser's cache would keep a second copy.
  const headers = have ? { Range: `bytes=${have}-` } : {};
  const response = await get(url, { headers, cache: isStored ? 'no-store' : 'default' });
  const reader = response.body.getReader();
  for (let at = response.status === 206 ? have : 0; at < bytes; ) {
    const { done, value } = await reader.read();
    if (done) throw new Error('the connection was interrupted');
    take(value, at);
    at += value.length;
  }
}

// Removes the previous versions of a model, and what was found out about them. `besides` is the name of another file to keep.
async function removeOthers({ role, name, besides = name }) {
  const files = await directory(role);
  for await (const other of files.keys()) {
    if (!other.startsWith(name) && !other.startsWith(besides)) await files.removeEntry(other);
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

async function isDamaged(content, file) {
  let at = 0;
  const parts = partsOf(file).map(({ bytes, sha256 }) => [content.subarray(at, at += bytes), sha256]);
  const sums = await Promise.all(parts.map(([part]) => digest(part)));
  return sums.some((sum, k) => sum !== parts[k][1]);
}

async function create(ort, content, file, options) {
  try {
    // One bird at a time, because graph capture needs a fixed size. And only errors on the console
    const same = { freeDimensionOverrides: { birds: 1 }, logSeverityLevel: 3 };
    return await ort.InferenceSession.create(content, { ...options, ...same });
  } catch (error) {
    // The file may be damaged. If it is not, this is about the GPU
    throw Object.assign(new Error(error.message), { isUnreadable: await isDamaged(content, file) });
  }
}

async function openOnCpu(content, module, [script], threads) {
  const { open } = await import(script);
  try {
    return await open(module, content, threads);
  } catch (error) {
    throw error instanceof RangeError ? new Error(`out of memory: ${error.message}`) : error;
  }
}

// Returns what describes the GPU.
async function findGpu() {
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw missingHere('WebGPU is not available');
  if (adapter.info.isFallbackAdapter) throw missingHere('the browser only emulates a GPU');
  const { vendor, architecture, device, description } = adapter.info;
  return [vendor, architecture, device, description].join();
}

// The build of ONNX Runtime for the GPU. The one with JSPI is smaller and starts faster, but not all browsers support it.
const BUILD = 'Suspending' in WebAssembly
  ? { script: 'ort.jspi.min.mjs', wasm: 'ort-wasm-simd-threaded.jspi' }
  : { script: 'ort.webgpu.min.mjs', wasm: 'ort-wasm-simd-threaded.asyncify' };

// Uses graph capture: ONNX Runtime records the GPU commands of the first run and replays them in later runs, which saves
// much of the time. The inputs and outputs have to stay in the same buffers for that.
async function openOnGpu(content, file, [script, mjs]) {
  const gpu = await findGpu();
  const ort = await import(script);
  ort.env.wasm.wasmPaths = { mjs };
  ort.env.wasm.wasmBinary = new ArrayBuffer(1); // So it does not download the program, see `instantiate`
  ort.env.wasm.numThreads = 1;
  ort.env.webgpu.powerPreference = 'high-performance';
  const session = await create(ort, content, file, { executionProviders: ['webgpu'], enableGraphCapture: true });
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
  // Nobody needs the outputs of the model that an add-on extends
  const facts = metadata(content), own = facts[`${file.role}.outputs`]?.split(',');
  const outputs = session.outputMetadata.filter(({ name }) => !own || own.includes(name));
  const from = session.inputMetadata.map(place);
  const to = outputs.map(place);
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
    facts: { inputs: shapes(session.inputMetadata), outputs: shapes(outputs), metadata: facts },
    gpu,
    run: inputs => Promise.race([run(inputs), lost]),
    async release() {
      await session.release();
      for (const { buffer } of [...from, ...to]) buffer.destroy();
      for (const copy of copies) copy.destroy();
    },
  };
}
