// Tests a whole visit on a phone with the site in target/site: somebody adds photos, and beaker names the birds and cuts
// them out for a collage. The browser is WebKit, which calls itself an iPhone, and as Safari does there, it does not
// return the memory that ONNX Runtime has reserved, even after the worker has ended. Needs the models, as photos.mjs does.
//
// ROOM is how much can be reserved in all, in GB, and SITE is another site to test.

import assert from 'node:assert/strict';
import { globSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { test } from 'node:test';
import playwright from 'playwright';
import { serve } from './serve.mjs';

const SITE = process.env.SITE ?? join(import.meta.dirname, '../../target/site');
const PHOTOS = join(import.meta.dirname, '../examples');
const ROOM = Number(process.env.ROOM ?? 1.5) * 2 ** 30;

// Comes before the program that runs the models. It asks the server whether there is room. Playwright changes the name of the
// browser only for the page, so workers would not know that this is a phone.
const asks = address => `Object.defineProperty(navigator, 'deviceMemory', { value: 4 });
if (globalThis.name === 'beaker model') {
  const { Memory } = WebAssembly;
  WebAssembly.Memory = function (limits) {
    const request = new XMLHttpRequest();
    request.open('GET', '${address}' + (limits.shared ? limits.maximum : 0), false);
    request.send();
    if (request.status !== 200) throw new RangeError('Out of memory');
    return new Memory(limits);
  };
  WebAssembly.Memory.prototype = Memory.prototype;
}
`;

test('a phone that returns no memory cuts out all birds', async () => {
  const folder = mkdtempSync(join(tmpdir(), 'phone-'));
  let reserved = 0, refused = 0;
  const memory = createServer((request, response) => {
    const bytes = Number(request.url.slice(1)) * 65536;
    const isThere = reserved + bytes <= ROOM;
    if (isThere) reserved += bytes;
    else refused++;
    response.writeHead(isThere ? 200 : 507, { 'Access-Control-Allow-Origin': '*' }).end();
  });
  await new Promise(resolve => memory.listen(0, '127.0.0.1', resolve));
  const [program] = globSync('app*/snippets/*/src/session_web.js', { cwd: SITE });
  mkdirSync(join(folder, dirname(program)), { recursive: true });
  writeFileSync(join(folder, program), asks(`http://localhost:${memory.address().port}/`) + readFileSync(join(SITE, program)));
  const server = await serve(path => (path.endsWith('/session_web.js') ? folder : SITE));

  const browser = await playwright.webkit.launchPersistentContext(join(folder, 'profile'), playwright.devices['iPhone 15']);
  const [page] = browser.pages();
  const warnings = [];
  page.on('console', message => message.type() === 'warning' && warnings.push(message.text()));
  await page.addInitScript(() => {
    window.answers = {};
    window.wanted = []; // The birds that the collage has asked for last
    const Real = Worker;
    window.Worker = class extends Real {
      constructor(...details) {
        super(...details);
        this.addEventListener('message', ({ data }) => {
          for (const [kind, answer] of Object.entries(data.text ? JSON.parse(data.text)[1] : {})) (answers[kind] ??= []).push(answer);
        });
      }
      postMessage(message, ...others) {
        const order = Array.isArray(message) && message.find(part => typeof part === 'string' && part.includes('{"Cut":'));
        if (order) wanted = JSON.parse(order)[1].Cut.cuts.map(cut => cut.number);
        super.postMessage(message, ...others);
      }
    };
  });
  const heard = kind => page.waitForFunction(kind => answers[kind]?.at(-1), kind, { timeout: 120_000 }).then(answer => answer.jsonValue());
  await page.goto(`${server.address}#photos`);
  await page.waitForFunction(() => crossOriginIsolated && window.started);

  const photos = readdirSync(PHOTOS).filter(name => name.endsWith('.webp')).slice(0, 8).map(name => join(PHOTOS, name));
  const { width, height } = page.viewportSize();
  const tap = (x, y) => page.touchscreen.tap(x, y);
  const taps = setInterval(() => tap(width - 70, 25), 2000); // "Add photos", once it is there
  const chooser = await page.waitForEvent('filechooser', { timeout: 60_000 });
  clearInterval(taps);
  await chooser.setFiles(photos);
  await page.waitForTimeout(3000);
  await tap(width - 105, height - 54); // "Download", in the question that comes up
  const ended = await heard('Ended');
  await page.evaluate(() => { location.hash = '#collages'; });
  const cut = await heard('AllCut');
  await page.waitForTimeout(3000);
  await page.screenshot({ path: join(tmpdir(), 'phone.png') });
  // First, each bird comes as a round piece of its photo
  const [wanted, cutOut] = await page.evaluate(() => [wanted, answers.Cut.filter(([, { Ok }]) => Ok?.[2] === false).map(([bird]) => bird)]);
  await browser.close();
  server.close();
  memory.close();
  rmSync(folder, { recursive: true });
  const report = `${reserved / 2 ** 30} GB reserved, ${refused} times refused\n${warnings.join('\n')}`;
  console.log(report);
  assert.deepEqual([ended, cut], [{ Ok: null }, { Ok: null }], report);
  assert.ok(wanted.length > 4 && wanted.every(bird => cutOut.includes(bird)), `wanted ${wanted}, cut out ${cutOut}\n${report}`);
});
