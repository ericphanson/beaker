// Measures every wait of a visit to the website on a phone: how long it is, when something on the screen changes for the first time
// after somebody has done something, and the longest time in which nothing changes, in seconds. Also how many MB have been
// downloaded by then.
//
//   node waits.mjs SITE [--line poor] [--slower 4] [--short] [--shots DIRECTORY] [--json FILE]
//
// SITE is the output of `just web-build` with the models (`python3 scripts/pages.py models SITE`). The browser is Chromium,
// which sends a picture whenever something on the screen has changed. If a step fails, so does the script. --shots writes those of a wait after 0.5 seconds, 2.5
// seconds, and then after each time that is twice as long. slow.py imitates the slow processor and needs python3. --short
// ends with the collage of the added photos. --json also writes the most memory that a process of the browser needed, in MB.
// speed.mjs uses both.

import { createHash } from 'node:crypto';
import { spawn } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { parseArgs } from 'node:util';
import { serve } from '../../beaker-gui/web/serve.mjs';
import { LINES, loop, memory, playwright, sleep, watchCuts, watchTiles } from './slow.mjs';

// The photos that are added. With others, the results could not be compared with those of before.
const PHOTOS = [
  'african-oystercatcher-464715792', 'black-headed-lapwing-336495148', 'black-necked-woodpecker-316563191',
  'boat-billed-heron-283675835', 'brown-pelican-344553268', 'fasciated-tiger-heron-356713273',
].map(name => join(import.meta.dirname, '../../beaker-gui/examples', `${name}.webp`));

const { positionals: [site], values } = parseArgs({
  allowPositionals: true,
  options: {
    line: { type: 'string', default: 'poor' }, slower: { type: 'string', default: '4' },
    short: { type: 'boolean' }, shots: { type: 'string' }, json: { type: 'string' },
  },
});
if (!existsSync(join(site, 'index.html'))) throw new Error(`${site} has no website`);
const profile = mkdtempSync(join(tmpdir(), 'waits-'));

// Runs in the page before anything else, and notes what its workers answer.
const listen = () => {
  // As in Safari and Firefox. Chromium could say that the line is good, and beaker would download its models ahead.
  Object.defineProperty(navigator, 'connection', { value: undefined });
  window.heard = [];
  window.records = {}; // The last one of each photo
  const { drawElements } = WebGL2RenderingContext.prototype;
  WebGL2RenderingContext.prototype.drawElements = function (...details) {
    window.hasDrawn = true;
    return drawElements.apply(this, details);
  };
  let wanted = new Set();
  window.hasTile = (at, isLast) => {
    if (isLast && !wanted.size) heard.push('tiles');
  };
  window.hasCut = () => heard.push('cut');
  const Real = Worker;
  window.Worker = class extends Real {
    constructor(...details) {
      super(...details);
      const isStudio = details[1]?.name === 'beaker collages';
      // The page starts such a worker again.
      const fail = problem => { window.problem ??= `A worker failed: ${problem}`; };
      this.addEventListener('error', ({ message }) => fail(message));
      this.addEventListener('message', ({ data }) => {
        if (data.failed) fail(data.failed);
        const text = isStudio ? data[0] : data.text;
        const all = text ? JSON.parse(text) : [];
        const answer = isStudio ? all : all[1];
        for (const [kind, value] of Object.entries(answer ?? {})) {
          heard.push(kind);
          // Beaker goes on after most problems, and is faster then.
          const problem = kind === 'Nameless' ? value : value?.Err ?? value?.[1]?.Err;
          if (problem) window.problem ??= `${kind}: ${problem}`;
          if (kind === 'Analyzed') records[value[0]] = value[1].Ok;
          const birds = (kind === 'Analyzed' && value[1].Ok?.birds) || [];
          if (birds.length) heard.push('box');
          if (birds.some(bird => bird.species)) heard.push('name');
          if (kind === 'Tile' && wanted.delete(JSON.stringify(value[0])) && !wanted.size) heard.push('tiles');
        }
      });
    }
    postMessage(message, ...others) {
      const order = Array.isArray(message) && message[0] === 'order' && JSON.parse(message[1])[1];
      if (order?.Tiles) wanted = new Set(order.Tiles.wants.map(([want]) => JSON.stringify(want)));
      super.postMessage(message, ...others);
    }
  };
};

const log = [];
const bytes = () => log.reduce((sum, { bytes }) => sum + bytes, 0);
const server = await serve(() => site, 0, { line: { ...LINES[values.line] }, log });
const context = await playwright.chromium.launchPersistentContext(profile, {
  args: ['--enable-unsafe-swiftshader', '--window-size=390,844'], viewport: null, hasTouch: true,
});
await context.addInitScript(listen);
await context.addInitScript(watchTiles);
await context.addInitScript(watchCuts);
const slower = Number(values.slower);
const slow = slower > 1 && spawn('python3', [join(import.meta.dirname, 'slow.py'), profile, slower], { stdio: 'inherit' });
let isOver = false;
slow?.on?.('exit', () => {
  if (isOver) return;
  console.error('slow.py has ended before the visit. It needs Linux.');
  process.exit(1);
});

let most = 0;
const watching = setInterval(() => { most = Math.max(most, memory(profile)[0]); }, 1000);

let page, pictures = [];
const waits = [];
async function show() {
  page = await context.newPage();
  const session = await context.newCDPSession(page);
  let last;
  session.on('Page.screencastFrame', ({ data, sessionId }) => {
    session.send('Page.screencastFrameAck', { sessionId }).catch(() => {}); // The page may be closed
    const hash = createHash('md5').update(data).digest('hex');
    if (hash !== last) pictures.push({ at: Date.now(), data });
    last = hash;
  });
  await session.send('Page.startScreencast', { format: 'jpeg', quality: 80, everyNthFrame: 1 });
}

// Does something and waits until it has had its effect. `until` runs in the page.
async function wait(name, act, until, limit = 900_000) {
  pictures = [];
  const start = Date.now();
  await act?.();
  for (;;) { // The page may be loaded a second time meanwhile
    try {
      await page.waitForFunction(until, null, { polling: 50, timeout: limit });
      break;
    } catch (error) {
      if (!/context was destroyed|navigat/.test(error.message)) throw new Error(`${name}: ${error.message.split('\n')[0]}`);
    }
  }
  const end = Date.now();
  const problem = await page.evaluate(() => window.problem);
  if (problem) throw new Error(`${name}: ${problem}`);
  const times = [start, ...pictures.map(({ at }) => at).filter(at => at > start && at < end), end];
  const gaps = times.slice(1).map((time, k) => [time - times[k], times[k] - start]);
  const [still, at] = gaps.reduce((most, gap) => (gap[0] > most[0] ? gap : most));
  const seconds = ms => Math.round(ms / 10) / 100;
  const MB = Math.round(bytes() / 1e4) / 100;
  waits.push({ name, wait: seconds(end - start), first: seconds(gaps[0][0]), still: seconds(still), at: seconds(at), MB });
  console.log(Object.entries(waits.at(-1)).map(([key, value]) => (key === 'name' ? value.padEnd(26) : `${key} ${value}`)).join('  '));
  if (values.shots) {
    mkdirSync(values.shots, { recursive: true });
    for (let after = 500; start + after < end; after = after < 2500 ? 2500 : 2 * after) {
      const picture = pictures.findLast(({ at }) => at <= start + after);
      const file = `${String(waits.length).padStart(2, '0')}-${name.replaceAll(' ', '-')}-${after / 1000}.jpg`;
      if (picture) writeFileSync(join(values.shots, file), Buffer.from(picture.data, 'base64'));
    }
  }
}
const forget = () => page.evaluate(() => { heard.length = 0; });
const go = address => async () => {
  await forget();
  await page.evaluate(address => { location.hash = address; }, address);
};
// Elements on a canvas cannot be found by their names.
const tap = (x, y) => page.touchscreen.tap(x, y);

try {
  await show();
  await wait('first visit', () => page.goto(server.address, { waitUntil: 'commit' }), () => window.hasDrawn && crossOriginIsolated);
  await wait('photos of the first page', null, () => heard.includes('tiles'));
  await wait('list of all photos', go('#photos'), () => heard.includes('tiles'));
  await wait('one photo', go('#photos/p-5'), () => heard.includes('tiles') || heard.includes('Full'));
  // Until the browser has everything that the page wants to keep
  for (let before; before !== log.length + bytes(); await sleep(2000)) before = log.length + bytes();
  await page.close();
  await show();
  await wait('later visit', () => page.goto(server.address, { waitUntil: 'commit' }), () => window.started && heard.includes('tiles'));
  await wait('collage of the examples', go('#collages'), () => heard.includes('Layer') || heard.includes('Sticker'), 60_000);

  await go('#photos')();
  let chooser;
  for (let k = 0; k < 20 && !chooser; k++) { // "Add photos", once it is there
    [chooser] = await Promise.all([page.waitForEvent('filechooser', { timeout: 2000 }).catch(() => undefined), tap(320, 25)]);
  }
  if (!chooser) throw new Error('No button to add photos');
  await sleep(5000); // Somebody chooses
  await forget();
  await wait('photos are added', () => chooser.setFiles(PHOTOS), () => heard.includes('Tile'));
  // Versions before 0.8 ask before they download the models.
  const asks = setInterval(async () => {
    if (page.url().endsWith('!models')) await tap(285, 811);
  }, 3000);
  await wait('first bird', null, () => heard.includes('box'));
  clearInterval(asks);
  await forget(); // Those versions have ended once before the question
  await wait('first name', null, () => heard.includes('name') || heard.includes('Ended'));
  await wait('all names and scores', null, () => heard.includes('Ended'));
  const isComplete = "one => one.quality && one.birds.some(bird => bird.species)";
  const complete = await page.evaluate(`Object.values(records).filter(${isComplete}).length`);
  if (complete < PHOTOS.length) throw new Error(`Only ${complete} photos have a name and a score`);
  await wait('first birds in a collage', go('#collages'), () => heard.includes('Layer') || heard.includes('Sticker'));
  await wait('complete collage', null, () => heard.includes('cut'));
  if (!values.short) {
    await sleep(3000 * slower);
    await wait('another collage', async () => { await forget(); await page.keyboard.press('s'); }, () => heard.includes('Layer'));
    await go('#photos!save')();
    await sleep(1000 * slower);
    await tap(331, 287); // "Cutouts"
    await sleep(1000 * slower);
    await wait('six cutouts are saved', () => tap(195, 811), () => heard.includes('Saved'), 60_000);
  }
  const browser = `Chromium ${context.browser().version()}`;
  if (values.json) writeFileSync(values.json, JSON.stringify({ browser, loop: await loop(page), memory: most, waits }));
} finally {
  isOver = true;
  clearInterval(watching);
  await context.close();
  slow?.kill?.();
  server.close();
  rmSync(profile, { recursive: true, force: true });
}
