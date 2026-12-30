// Tests the engine in browsers: node --test test.mjs, with these environment variables:
//
//   ENGINE   the output of build.sh
//   MODEL    a model that convert.py has written, preferably a small one, and INPUT, its inputs (see inputs.py)
//   BROWSERS chromium firefox webkit (default: chromium firefox)
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { createRequire } from 'node:module';
import { extname } from 'node:path';
import { after, before, describe, test } from 'node:test';

const playwright = createRequire(new URL('../../../beaker-gui/web/', import.meta.url))('playwright');
const { ENGINE, MODEL, INPUT, BROWSERS = 'chromium firefox' } = process.env;
const TYPES = { '.js': 'text/javascript', '.wasm': 'application/wasm' };
// Does what the page says, in a worker: the page sends the source of a function.
const WORKER = `import { open } from '/engine.js';
  const read = async url => new Uint8Array(await (await fetch(url)).arrayBuffer());
  const [model, bytes] = [await read('/model'), await read('/input')];
  const help = { open, model, inputs: new Float32Array(bytes.buffer), tell: text => postMessage(text) };
  onmessage = async ({ data }) => postMessage({ result: await (0, eval)(data)(help) });
  postMessage('ready');`;

const server = createServer(({ url }, response) => {
  if (url === '/favicon.ico') return response.writeHead(404).end();
  const path = { '/model': MODEL, '/input': INPUT }[url] ?? (existsSync(ENGINE + url) ? ENGINE + url : import.meta.dirname + url);
  response.setHeader('Content-Type', TYPES[extname(url)] ?? 'text/html');
  response.setHeader('Cross-Origin-Opener-Policy', 'same-origin');
  response.setHeader('Cross-Origin-Embedder-Policy', 'require-corp');
  response.end(url === '/' ? '<!DOCTYPE html>' : url === '/worker.js' ? WORKER : readFileSync(path));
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
    const run = async work => {
      page = await browser.newPage();
      page.on('pageerror', error => console.log(error));
      await page.goto(`http://127.0.0.1:${server.address().port}/`);
      return page.evaluate(source => new Promise((resolve, reject) => {
        const worker = new Worker('/worker.js', { type: 'module' });
        worker.onerror = event => reject(new Error(event.message));
        worker.onmessage = ({ data }) => {
          if (data === 'ready') return worker.postMessage(source);
          if (data === 'stop') setTimeout(() => { worker.terminate(); resolve(null); }, 20);
          else resolve(data.result);
        };
      }), `(${work})`.replaceAll('MOST', most));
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

    test('every number of threads gives the same outputs, again and again', { timeout: 120_000 }, async () => {
      const all = await run(async ({ open, model, inputs }) => {
        const all = [];
        for (let threads = 1; threads <= MOST; threads++) {
          const session = await open(model, { threads });
          for (let round = 0; round < 40; round++) all.push(session.run(inputs).join());
          session.close();
        }
        return [...new Set(all)];
      });
      assert.equal(all.length, 1);
      assert.ok(all[0].length > 0);
    });

    test('models can be opened, closed and used in turns', { timeout: 120_000 }, async () => {
      const all = await run(async ({ open, model, inputs }) => {
        const all = new Set(), sessions = [];
        for (let round = 0; round < 30; round++) {
          sessions.push(await open(model, { threads: 1 + round % MOST }));
          if (sessions.length > 3) sessions.shift().close();
          for (const session of sessions) all.add(session.run(inputs).join());
        }
        return all.size;
      });
      assert.equal(all, 1);
    });

    test('a file that is not a model is an error', async () => {
      const text = await run(async ({ open, model }) => {
        const files = [new Uint8Array(100), model.slice(0, 1000), model.slice(0, -1)];
        const texts = [];
        for (const file of files) await open(file, { threads: MOST }).catch(error => texts.push(error.message));
        return texts;
      });
      assert.equal(text.length, 3);
      text.forEach(message => assert.match(message, /not a model/));
    });

    if (name === 'chromium') {
      test('the threads rest between the runs', async () => {
        const isRight = await run(async ({ open, model, inputs }) => {
          self.session = await open(model, { threads: MOST });
          return session.run(inputs).length > 0;
        });
        assert.ok(isRight);
        assert.ok(await use() < 0.05);
      });

      test('nothing is left when a worker is ended in the middle of a run', async () => {
        for (let round = 0; round < 3; round++) {
          await run(async ({ open, model, inputs, tell }) => {
            const session = await open(model, { threads: MOST });
            tell('stop');
            for (;;) session.run(inputs);
          });
          await page.waitForTimeout(2500); // Chromium lets a busy worker go on for two seconds
          assert.ok(await use() < 0.05);
          await page.close();
        }
      });
    }
  });
}
