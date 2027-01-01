// Tests the engine in browsers: RUNTIME=DIR node --test test.mjs, with the output of `just web-runtime DIR`
//
// BROWSERS are chromium firefox webkit (default: chromium firefox).
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { createRequire } from 'node:module';
import { extname, join } from 'node:path';
import { after, before, describe, test } from 'node:test';

const playwright = createRequire(new URL('../beaker-gui/web/', import.meta.url))('playwright');
const { RUNTIME, BROWSERS = 'chromium firefox' } = process.env;
const MODELS = Object.values(JSON.parse(readFileSync(join(RUNTIME, 'models.json')))).map(({ file }) => file);
const QUALITY = MODELS.find(name => name.startsWith('quality')); // The smallest one
// The joints and the surfaces are add-ons for the detector
const baseOf = name => (/^(bird-joints|stage-surfaces)/.test(name) ? MODELS.find(name => name.startsWith('bird-orientation')) : undefined);
const TYPES = { '.js': 'text/javascript', '.wasm': 'application/wasm' };
// Does what the page says, in a worker: the page sends the source of a function.
const WORKER = `import { join, open, program } from '/engine.js';
  import { decompress } from '/fzstd.js';
  const read = async name => decompress(new Uint8Array(await (await fetch('/' + name)).arrayBuffer()));
  // Errors in a promise do not reach the page
  const isRight = async work => work.catch(error => setTimeout(() => { throw error; }));
  onmessage = ({ data }) => isRight(answer(data));
  const answer = async ({ source, name, base, threads, rounds }) => {
    const file = base ? join(await read(base), await read(name)) : await read(name);
    const module = await WebAssembly.compileStreaming(fetch('/' + program(threads)));
    const inputs = shapes => shapes.map(shape => Float32Array.from({ length: shape.reduce((a, b) => a * b) }, (_, i) => Math.sin(i / 50)));
    const start = async () => {
      const { facts, run } = await open(module, file, threads);
      return () => run(inputs(facts.inputs));
    };
    postMessage({ result: await (0, eval)(source)({ start, open: file => open(module, file, threads), file, rounds, tell: postMessage }) });
  };
  postMessage('ready');`;

const server = createServer(({ url }, response) => {
  if (url === '/favicon.ico') return response.writeHead(404).end();
  response.setHeader('Content-Type', TYPES[extname(url)] ?? 'text/html');
  response.setHeader('Cross-Origin-Opener-Policy', 'same-origin');
  response.setHeader('Cross-Origin-Embedder-Policy', 'require-corp');
  response.end({ '/': '<!DOCTYPE html>', '/worker.js': WORKER }[url] ?? readFileSync(join(RUNTIME, url)));
});
before(() => new Promise(resolve => server.listen(0, '127.0.0.1', resolve)));
after(() => server.close());

for (const name of BROWSERS.split(' ')) {
  describe(name, () => {
    let browser, page;
    const most = name === 'webkit' ? 1 : 4; // threads
    before(async () => { browser = await playwright[name].launch(); });
    after(() => browser.close());
    /** Runs the function in a new worker, and returns its result, or `null` if it says "stop": then the worker is ended. */
    const run = async (work, { name = QUALITY, threads = most, rounds } = {}) => {
      await page?.close();
      page = await browser.newPage();
      page.on('pageerror', error => console.log(error));
      await page.goto(`http://127.0.0.1:${server.address().port}/`);
      return page.evaluate(order => new Promise((resolve, reject) => {
        const worker = new Worker('/worker.js', { type: 'module' });
        worker.onerror = event => reject(new Error(event.message));
        worker.onmessage = ({ data }) => {
          if (data === 'ready') return worker.postMessage(order);
          if (data === 'stop') setTimeout(() => { worker.terminate(); resolve(null); }, 20);
          else resolve(data.result);
        };
      }), { source: `(${work})`, name, base: baseOf(name), threads, rounds });
    };
    /** The share of a processor that the page and its workers use */
    const use = async () => {
      const session = await browser.newBrowserCDPSession();
      const spent = async () => {
        const { processInfo } = await session.send('SystemInfo.getProcessInfo');
        return processInfo.filter(({ type }) => type === 'renderer').reduce((sum, { cpuTime }) => sum + cpuTime, 0);
      };
      await page.waitForTimeout(500);
      const start = await spent();
      await page.waitForTimeout(2000);
      return (await spent() - start) / 2;
    };

    for (const name of MODELS) {
      test(`every number of threads gives the same outputs of ${name}, again and again`, { timeout: 120_000 }, async () => {
        const all = [];
        for (let threads = 1; threads <= most; threads++) {
          all.push(...await run(async ({ start, rounds }) => {
            const once = await start(), all = [];
            for (let round = 0; round < rounds; round++) {
              const outputs = new Blob(once());
              all.push([outputs.size, ...new Uint8Array(await crypto.subtle.digest('SHA-256', await outputs.arrayBuffer()))].join());
            }
            return all;
          }, { name, threads, rounds: name === QUALITY ? 40 : 3 }));
        }
        assert.equal(new Set(all).size, 1);
        assert.ok(parseInt(all[0]) > 0);
      });
    }

    test('a file that is not a model is an error', async () => {
      const errors = await run(async ({ open, file }) => {
        const broken = file.slice().fill(0, file.length - 9); // Its facts are not JSON
        const files = [new Uint8Array(10), new Uint8Array(100), new Uint8Array(100).fill(255), file.slice(0, 1000), broken];
        return Promise.all(files.map(file => open(file).then(() => 'open', ({ isUnreadable, message }) => `${isUnreadable} ${message}`)));
      });
      assert.deepEqual(errors, Array(5).fill('true this file is not a model for this engine'));
    });

    if (name === 'chromium') {
      test('the threads rest between the runs', async () => {
        const isRight = await run(async ({ start }) => (await start())().length > 0);
        assert.ok(isRight);
        assert.ok(await use() < 0.05);
      });

      test('nothing is left when a worker is ended in the middle of a run', async () => {
        for (let round = 0; round < 3; round++) {
          await run(async ({ start, tell }) => {
            const once = await start();
            tell('stop');
            for (;;) once();
          });
          await page.waitForTimeout(2500); // Chromium lets a busy worker go on for two seconds
          assert.ok(await use() < 0.05);
        }
      });
    }
  });
}
