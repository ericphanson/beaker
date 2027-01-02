// Tests a whole visit on a phone with the site in target/site: somebody adds photos, and beaker names the birds and cuts
// them out for a collage. The browser is WebKit, which calls itself an iPhone, and as Safari does there, it does not
// return the memory that a model has reserved, even after its worker has ended. Needs the models, as photos.mjs does.
//
// ROOM is how much can be reserved in all, in GB, and SITE is another site to test.

import assert from 'node:assert/strict';
import { globSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { test } from 'node:test';
import playwright from 'playwright';
import { calm, choose, heard, listen, SITE } from './orders.mjs';
import { serve } from './serve.mjs';

const PHOTOS = join(import.meta.dirname, '../examples');
const ROOM = Number(process.env.ROOM ?? 1.5) * 2 ** 30;

// Comes before the program that runs the models. It asks the server whether there is room. Playwright changes the name of the
// browser only for the page, so workers would not know that this is a phone.
const asks = address => `Object.defineProperty(navigator, 'deviceMemory', { value: 4 });
if (globalThis.name === 'beaker model') {
  const { Memory } = WebAssembly;
  WebAssembly.Memory = function (limits) {
    const request = new XMLHttpRequest();
    request.open('GET', '${address}' + (limits.maximum ?? 0), false);
    request.send();
    if (request.status !== 200) throw new RangeError('Out of memory');
    return new Memory(limits);
  };
  WebAssembly.Memory.prototype = Memory.prototype;
}
`;

test('a phone that returns no memory cuts out all birds', async context => {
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
  // Also after a failure: node does not end while a browser is open
  context.after(async () => {
    await browser.close();
    server.close();
    memory.close();
    rmSync(folder, { recursive: true });
  });
  const [page] = browser.pages();
  const warnings = [];
  page.on('console', message => message.type() === 'warning' && warnings.push(message.text()));
  await listen(page);
  await page.goto(`${server.address}#photos`);
  const photos = readdirSync(PHOTOS).filter(name => name.endsWith('.webp')).slice(0, 8).map(name => join(PHOTOS, name));
  await (await choose(page))(photos);
  await calm(page);
  await page.evaluate(() => { location.hash = '#collages'; });
  await calm(page);
  await page.screenshot({ path: join(tmpdir(), 'phone.png') });
  const ends = await heard(page, 'Ended');
  const cuts = (await heard(page, 'Cut')).map(([bird, result]) => [bird, result.Err ?? (result.Ok[2] ? 'round' : 'cut out')]);
  const report = `${reserved / 2 ** 30} GB reserved, ${refused} times refused\n${warnings.join('\n')}`;
  console.log(report);
  assert.ok(ends.length > 0 && ends.every(end => 'Ok' in end), `${JSON.stringify(ends)}\n${report}`);
  // First, each bird comes as a round piece of its photo.
  const last = new Map(cuts);
  assert.ok(last.size > 4 && [...last.values()].every(how => how === 'cut out'), `${JSON.stringify([...last])}\n${report}`);
});
