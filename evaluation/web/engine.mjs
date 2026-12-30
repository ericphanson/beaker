// Tests how beaker/src/session_web.js downloads, stores and opens models when something goes wrong, with the quality and the
// species model on the CPU. Exits with status 1 if a test fails.
//
//   node engine.mjs MODEL_DIR ORT_DIR [BROWSERS]
//
// MODEL_DIR contains the models for browsers as <release>/<file>. BROWSER_ARGS has arguments for the browsers. GPU=1 adds
// tests for Chromium on a machine with a GPU.

import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { globSync, mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { createServer } from 'node:http';
import { createRequire } from 'node:module';
import { tmpdir } from 'node:os';
import { basename, join } from 'node:path';

const playwright = createRequire(import.meta.url)('playwright');
const [models, ort, browsers = 'chromium,firefox,webkit'] = process.argv.slice(2);
const TYPES = { js: 'text/javascript', mjs: 'text/javascript', wasm: 'application/wasm' };

// The server notes the requests for models, and `trouble` can change its answers
let requests = [], trouble = null;
// How many bytes ONNX Runtime may reserve in all, and what it has reserved. Like Safari on an iPhone, it does not return
// anything after a worker has ended.
let room = Infinity, reserved = [];
const COUNTS = `if (globalThis.name === 'beaker model') {
  const { Memory } = WebAssembly;
  WebAssembly.Memory = function (limits) {
    if (!limits.maximum) return new Memory(limits);
    const request = new XMLHttpRequest();
    request.open('GET', '/memory?' + limits.maximum, false);
    request.send();
    if (request.status !== 200) throw new RangeError('Out of memory');
    return new Memory(limits);
  };
  WebAssembly.Memory.prototype = Memory.prototype;
  // The storage is full for a moment
  let isFull = import.meta.url.endsWith('?full');
  const { write } = FileSystemSyncAccessHandle.prototype;
  FileSystemSyncAccessHandle.prototype.write = function (part, options) {
    if (!isFull || options.at < 100_000) return write.call(this, part, options);
    isFull = false;
    throw new DOMException('The storage is full', 'QuotaExceededError');
  };
}
`;
const server = createServer((request, response) => {
  const name = request.url.split('/').pop().replace('?full', '');
  const headers = { 'Content-Type': TYPES[name.split('.').pop()] ?? 'text/html' };
  // Only pages in the directory `isolated` may use threads
  if (request.url === '/isolated/') headers['Cross-Origin-Opener-Policy'] = 'same-origin';
  if (/^\/(isolated|ort)\//.test(request.url)) headers['Cross-Origin-Embedder-Policy'] = 'require-corp';
  if (name === 'favicon.ico') return response.writeHead(404).end();
  if (name === '') return response.writeHead(200, headers).end('<!doctype html>');
  if (name === 'session_web.js') return response.writeHead(200, headers).end(COUNTS + readFileSync(join(import.meta.dirname, '../../beaker/src', name)));
  if (name.startsWith('memory?')) {
    const bytes = Number(name.slice(7)) * 65536;
    const isThere = reserved.reduce((a, b) => a + b, bytes) <= room;
    if (isThere) reserved.push(bytes);
    return response.writeHead(isThere ? 200 : 507).end();
  }
  if (request.url.startsWith('/ort/')) return response.writeHead(200, headers).end(readFileSync(join(ort, name)));
  let file = readFileSync(join(models, decodeURIComponent(request.url)));
  const from = Number(request.headers.range?.match(/\d+/)[0] ?? 0);
  requests.push(from);
  const answer = trouble;
  if (answer?.once) trouble = null;
  if (answer?.status) return response.writeHead(answer.status).end();
  if (answer?.damage) (file = Buffer.from(file))[file.length >> 1] ^= 1;
  response.writeHead(from ? 206 : 200, { 'Content-Length': file.length - from });
  if (!answer?.cut) return response.end(file.subarray(from));
  response.write(file.subarray(from, from + answer.cut), () => setTimeout(() => response.destroy(), 200));
});
await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
const url = `http://127.0.0.1:${server.address().port}/`;

const file = kind => {
  const [path] = globSync(`*/*${kind}*.onnx`, { cwd: models });
  const bytes = readFileSync(join(models, path));
  return [kind, basename(path), url + path, bytes.length, createHash('sha256').update(bytes).digest('hex')];
};
const QUALITY = file('quality'), SPECIES = file('species');
const HALF = QUALITY[3] >> 1;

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
    await page.evaluate(async file => {
      const model = new WebModel(...file, 'thread', new URL('ort/', location).href);
      while ((await model.load()) < file[3] / 3);
    }, QUALITY);
    await page.close();
    trouble = null, requests = [];
    const second = await open();
    assert.equal(await second.evaluate(score, QUALITY), 'ok');
    assert.ok(requests.length === 1 && requests[0] > 0, String(requests));
  },
  async 'a later visit downloads nothing'(open) {
    assert.equal(await (await open()).evaluate(score, QUALITY), 'ok');
    requests = [];
    const page = await open();
    assert.equal(await page.evaluate(([role, name]) => stored(role, name), QUALITY), QUALITY[3]);
    assert.equal(await page.evaluate(score, QUALITY), 'ok');
    assert.deepEqual(requests, []);
  },
  async 'a damaged file is downloaded again'(open) {
    const page = await open();
    trouble = { damage: true, once: true };
    assert.equal(await page.evaluate(score, QUALITY), 'ok');
    assert.deepEqual(requests, [0, 0]);
  },
  async 'a file with a gap is not used'(open) {
    trouble = { cut: HALF, once: true };
    assert.equal(await (await open({ isFull: true })).evaluate(score, QUALITY), 'ok');
    assert.equal(requests.length, 2);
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
  async 'what does not work here is skipped'(open) {
    const page = await open();
    const way = await page.evaluate(async file => {
      const model = new WebModel(...file, 'webgpu threads thread', new URL('ort/', location).href);
      await model.open();
      return model.way;
    }, QUALITY);
    assert.equal(way, process.env.GPU ? 'webgpu' : 'thread');
  },
  async 'with little memory, only one model is open at a time, and the memory is reserved once'(open) {
    const page = await open({ memory: 4 });
    const [counts, scores] = await page.evaluate(async files => {
      const models = () => files.map(file => new WebModel(...file, 'thread', new URL('ort/', location).href));
      const [a, b] = models();
      const pixels = Array.from([224, 280], side => new Float32Array(3 * side * side).fill(0.5));
      const count = () => [a, b].filter(model => model.isInMemory).length;
      const counts = [];
      await a.open(), counts.push(count());
      await b.open(), counts.push(count());
      const answers = await Promise.all([a.run([pixels[0]]), b.run([pixels[1], new Float32Array(3)]), a.run([pixels[0]])]);
      counts.push(count());
      b.close(), a.close(), counts.push(count());
      const [again] = models();
      answers.push(await again.run([pixels[0]]));
      return [counts, [0, 2, 3].map(i => answers[i][0][0])];
    }, [QUALITY, SPECIES]);
    assert.deepEqual(counts, [1, 1, 1, 0]);
    assert.ok(scores[0] > 0 && scores.every(score => score === scores[0]), String(scores));
    assert.deepEqual(reserved, [2 ** 30]);
  },
  async 'with little memory, models that need different numbers of threads take turns, too'(open) {
    const page = await open({ memory: 4, isIsolated: true });
    const scores = await page.evaluate(async file => {
      const [a, b] = ['thread', 'threads'].map(way => new WebModel(...file, way, new URL('/ort/', location).href));
      const scores = [];
      for (const model of [a, b, a, b]) scores.push((await model.run([new Float32Array(3 * 224 * 224).fill(0.5)]))[0][0]);
      return scores;
    }, QUALITY);
    assert.ok(scores[0] > 0 && scores.every(score => Math.abs(score - scores[0]) < 1e-3), String(scores));
  },
  async 'beaker waits until there is memory'(open) {
    const page = await open();
    room = 0;
    setTimeout(() => { room = 2 ** 30; }, 1500);
    assert.equal(await page.evaluate(score, QUALITY), 'ok');
    assert.equal(reserved.length, 1);
  },
  async 'half of the memory is enough'(open) {
    const page = await open();
    room = 2 ** 29;
    assert.equal(await page.evaluate(score, SPECIES), 'ok');
    assert.deepEqual(reserved, [2 ** 29]);
  },
  async 'without any memory there is an error that says so'(open) {
    const page = await open();
    room = 0;
    assert.match(await page.evaluate(score, QUALITY), /out of memory/i);
  },
  // The species model is large enough that it is not open yet
  async 'closing a model stops what it is doing'(open) {
    const page = await open();
    const errors = await page.evaluate(async file => {
      const model = new WebModel(...file, 'thread', new URL('ort/', location).href);
      const opened = model.open().catch(error => error.message);
      setTimeout(() => model.close(), 100);
      return [await opened, await model.run([]).catch(error => error.message), model.isInMemory];
    }, SPECIES);
    assert.deepEqual(errors, ['the model was closed', 'the model was closed', false]);
  },
  // With little memory, models take turns
  async 'a model that is closed at any time does not hold up the next one'(open) {
    for (const after of [0, 30, 300]) {
      const page = await open({ memory: 4 });
      const both = await page.evaluate(async ([files, after]) => {
        const [first, second] = files.map(file => new WebModel(...file, 'thread', new URL('ort/', location).href));
        while ((await first.load()) !== undefined);
        const opened = first.open().then(() => 'open', error => error.message);
        await new Promise(resolve => setTimeout(resolve, after));
        first.close();
        const late = new Promise(resolve => setTimeout(resolve, 60_000, 'nothing happens'));
        return Promise.all([opened, second.open().then(() => 'open', error => error.message)].map(one => Promise.race([one, late])));
      }, [[SPECIES, QUALITY], after]);
      assert.deepEqual(both, ['the model was closed', 'open'], `after ${after} ms`);
      await page.close();
    }
  },
};
if (process.env.GPU) {
  tests['a model comes back after the GPU process crashes'] = async open => {
    const page = await open();
    await page.evaluate(async file => {
      window.model = new WebModel(...file, 'webgpu', new URL('ort/', location).href);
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
      const models = files.map(file => new WebModel(...file, 'webgpu', new URL('ort/', location).href));
      const answers = [];
      for (let round = 0; round < rounds; round++) {
        for (const [i, model] of models.entries()) {
          const { inputs } = JSON.parse(await model.open());
          const pixels = inputs.map(shape => Float32Array.from({ length: shape.reduce((a, b) => a * b) }, (_, k) => 0.5 + 0.4 * Math.sin(k / 99)));
          for (const again of [1, 2]) answers.push([i, (await model.run(pixels)).map(output => Array.from(output.filter((_, k) => k % 97 === 0)))]);
        }
      }
      models.forEach(model => model.close());
      return answers;
    };
    const files = ['detector', 'species', 'quality', 'cutout'].map(file);
    const alone = await (await open()).evaluate(visit, [files, 1]);
    reserved = [];
    const turns = await (await open({ memory: 4 })).evaluate(visit, [files, 3]);
    assert.deepEqual(reserved, [2 ** 30]);
    const values = answers => answers.flat(Infinity);
    for (const [i, answer] of turns) {
      const right = values(alone.find(([k]) => k === i)[1]);
      const most = values(answer).reduce((most, value, k) => Math.max(most, Math.abs(value - right[k])), 0);
      assert.ok(right.some(Boolean) && most < 1e-3 * Math.max(...right.map(Math.abs)), `${files[i][1]} differs by ${most}`);
    }
  };
  tests['a GPU with wrong outputs is not used again'] = async open => {
    const ways = await (await open()).evaluate(async file => {
      const ways = [];
      for (const visit of [1, 2]) {
        const model = new WebModel(...file, 'webgpu thread', new URL('ort/', location).href);
        await model.open();
        ways.push(model.way);
        if (visit === 1) {
          await model.judge(false);
          await model.open();
          ways.push(model.way);
        }
        model.close();
      }
      return ways;
    }, QUALITY);
    assert.deepEqual(ways, ['webgpu', 'thread', 'thread']);
  };
}

// Runs in the page. Returns `ok` or an error message.
async function score(file) {
  try {
    const model = new WebModel(...file, 'thread', new URL('ort/', location).href);
    while ((await model.load()) !== undefined);
    const { inputs, outputs, metadata } = JSON.parse(await model.open());
    const [[score]] = await model.run(inputs.map(shape => new Float32Array(shape.reduce((a, b) => a * b)).fill(0.5)));
    model.close();
    return Number.isFinite(score) && score < 100 && outputs[0].length === 2 && metadata['beaker.check'] ? 'ok' : `score ${score}`;
  } catch (error) {
    return error.message;
  }
}

for (const browser of browsers.split(',')) {
  for (const [name, test] of Object.entries(tests)) {
    const profile = mkdtempSync(join(tmpdir(), 'beaker-'));
    const context = await playwright[browser].launchPersistentContext(profile, { args: process.env.BROWSER_ARGS?.split(' ') });
    let hidden;
    const open = async ({ memory, isPrivate, isIsolated, isFull } = {}) => {
      if (isPrivate) hidden = await playwright[browser].launch();
      const page = await (isPrivate ? hidden : context).newPage();
      await page.goto(isIsolated ? `${url}isolated/` : url);
      await page.evaluate(async ([memory, name]) => {
        if (memory) Object.defineProperty(navigator, 'deviceMemory', { value: memory });
        Object.assign(window, await import(name));
      }, [memory, `./session_web.js${isFull ? '?full' : ''}`]);
      return page;
    };
    [requests, trouble, reserved, room] = [[], null, [], Infinity];
    try {
      await test(open);
      console.log(`${browser}: ${name}: ok`);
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
