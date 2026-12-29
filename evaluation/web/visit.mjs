// Measures visits to the website on slow connections and slow processors: what is downloaded and when, how long somebody
// waits for each step, and how much memory it takes.
//
//   node visit.mjs SITE [--browsers chromium,webkit] [--lines poor,4g,wifi] [--slower 1,4,6] [--sizes phone,desktop]
//                       [--runs 3] [--photos 0] [--files] [--json FILE]
//
// SITE is the output of `just web-build`, for --photos with the models (`python3 scripts/pages.py models SITE`). Each run
// has a new profile. It opens the site twice, and then scrolls through the photos: `perSecond` counts frames, `median` and
// `worst` are the milliseconds that beaker needs for one, and `gap` is the longest time between two. --photos also adds
// that many of the example photos as somebody's own, and waits until beaker has found and named their birds and cut them
// out. --files lists every download. Needs python3 for slow.py.
//
// The local server shares the line among all requests, including those of workers and of the service worker, which the
// throttling of DevTools does not do. It opens no connections and has no slow start, so real lines are a little slower.

import { execFileSync, spawn } from 'node:child_process';
import { cpSync, mkdtempSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { availableParallelism, tmpdir } from 'node:os';
import { join } from 'node:path';
import { parseArgs } from 'node:util';
import { serve } from '../../beaker-gui/web/serve.mjs';

const playwright = createRequire(import.meta.url)('playwright');
const LINES = { poor: { bits: 1.6e6, trip: 150 }, '4g': { bits: 9e6, trip: 60 }, wifi: { bits: 50e6, trip: 10 } };
const SIZES = { phone: { width: 390, height: 844, density: 3 }, desktop: { width: 1440, height: 900, density: 1 } };
// The last button of the question whether to download the models. Elements on a canvas cannot be found by their names.
const DOWNLOAD = { phone: [285, 812], desktop: [835, 610] };
const EXAMPLES = join(import.meta.dirname, '../../beaker-gui/examples');

const { positionals: [site], values } = parseArgs({
  allowPositionals: true,
  options: {
    browsers: { type: 'string', default: 'chromium' }, lines: { type: 'string', default: 'poor,4g,wifi' },
    slower: { type: 'string', default: '1,4,6' }, sizes: { type: 'string', default: 'phone' },
    runs: { type: 'string', default: '3' }, photos: { type: 'string', default: '0' },
    files: { type: 'boolean' }, json: { type: 'string' },
  },
});
const list = name => values[name].split(',');
const examples = readdirSync(EXAMPLES).filter(name => name.endsWith('.webp')).slice(0, Number(values.photos));
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));

// Runs in the page before anything else, and calls `note` with what happens and when.
const watch = () => {
  const now = () => performance.timeOrigin + performance.now();
  const tell = (what, at = now(), value = 1) => window.note(what, at, value);
  const once = new Set();
  const first = (what, at) => { if (!once.has(what)) { once.add(what); tell(what, at); } };
  const observe = (type, act) => {
    try {
      new PerformanceObserver(all => all.getEntries().forEach(act)).observe({ type, buffered: true });
    } catch {} // Not in this browser
  };
  observe('paint', ({ name, startTime }) => name === 'first-contentful-paint' && first('paint', performance.timeOrigin + startTime));
  observe('longtask', ({ startTime, duration }) => tell('task', performance.timeOrigin + startTime, duration));
  const { drawElements } = WebGL2RenderingContext.prototype;
  WebGL2RenderingContext.prototype.drawElements = function (...details) {
    first('gui');
    return drawElements.apply(this, details);
  };
  const { pushState } = history;
  history.pushState = function (...details) {
    first('answer');
    return pushState.apply(this, details);
  };
  // The orders for tiles, and what the worker answers
  let wanted = new Set();
  const Real = Worker;
  window.Worker = class extends Real {
    constructor(...details) {
      super(...details);
      this.addEventListener('message', ({ data: { text } }) => {
        const [, answer] = text ? JSON.parse(text) : [];
        if (!answer) return;
        const [[kind, value]] = Object.entries(answer);
        if (kind === 'Tile') {
          first('tile');
          if (wanted.delete(JSON.stringify(value[0])) && !wanted.size) tell('tiles');
        }
        const birds = kind === 'Analyzed' && value[1].Ok?.birds;
        if (birds?.length) first('boxes');
        if (birds?.some(bird => bird.species)) first('name');
        if (['Ended', 'AllCut', 'Known'].includes(kind)) tell(kind);
      });
    }
    postMessage(message, ...others) {
      const text = Array.isArray(message) && message[0] === 'order' && message[1];
      const order = text && JSON.parse(text)[1];
      if (order?.Tiles) wanted = new Set(order.Tiles.wants.map(([want]) => JSON.stringify(want)));
      super.postMessage(message, ...others);
    }
  };
};

// How long a loop takes in the page, in milliseconds: how fast this processor is, and whether something else keeps it busy.
const loop = page => page.evaluate(() => {
  let start, sum = 1;
  // The first time, the browser has yet to optimize it.
  for (let round = 0; round < 2; round++) {
    start = performance.now();
    for (let k = 0; k < 2e8; k++) sum = (Math.imul(sum, 48271) + k) | 0;
  }
  return performance.now() - start + (sum && 0);
});

// The memory of the largest process of the browser with this profile and of all of them, in MB
const memory = profile => {
  const lines = execFileSync('ps', ['-eo', 'pid,ppid,rss,args'], { maxBuffer: 1e8 }).toString().split('\n').slice(1);
  const all = lines.map(line => line.trim().match(/^(\d+) +(\d+) +(\d+) (.*)/)).filter(Boolean);
  const ours = new Set(all.filter(([, , , , args]) => args.includes(profile)).map(([, pid]) => pid));
  for (let count = 0; count !== ours.size;) {
    count = ours.size;
    for (const [, pid, parent] of all) if (ours.has(parent)) ours.add(pid);
  }
  const sizes = all.filter(([, pid, , , args]) => ours.has(pid) && !args.includes('--type=gpu-process')).map(([, , , size]) => size / 1024);
  return [Math.max(0, ...sizes), sizes.reduce((sum, size) => sum + size, 0)];
};

async function run(name, size, line, slower) {
  const { width, height, density } = SIZES[size];
  const profile = mkdtempSync(join(tmpdir(), 'visit-'));
  const log = [], connection = {};
  const server = await serve(() => site, 0, { line: connection, log });
  const context = await playwright[name].launchPersistentContext(profile, name === 'chromium' ? {
    // Playwright's own scale factor would tell eframe a wrong size of the canvas.
    args: ['--enable-unsafe-swiftshader', `--force-device-scale-factor=${density}`, `--window-size=${width},${height}`],
    viewport: null, hasTouch: size === 'phone',
  } : { viewport: { width, height }, deviceScaleFactor: density });
  let notes, page;
  await context.exposeFunction('note', (what, at, value) => { notes.push({ what, at, value }); });
  await context.addInitScript(watch);
  const heard = async (what, limit = 600_000) => {
    for (let wait = 0; wait < limit; wait += 20) {
      const found = notes.find(note => note.what === what);
      if (found) return found.at;
      await sleep(20);
    }
    throw new Error(`${what} never came`);
  };
  const slow = slower > 1 && spawn('python3', [join(import.meta.dirname, 'slow.py'), profile, slower], { stdio: 'inherit' });
  Object.assign(connection, LINES[line]);
  const result = { name, size, line, slower };
  let most = [0, 0];
  const watching = setInterval(() => { most = memory(profile).map((size, k) => Math.max(size, most[k])); }, 1000);
  try {
    // Opens the site, goes to the list of the photos as soon as that is possible, and waits until they are there.
    const visit = async () => {
      page = await context.newPage();
      [notes, log.length] = [[], 0];
      const start = Date.now();
      const since = at => (at - start) / 1000;
      await page.goto(server.address, { waitUntil: 'commit' });
      const times = { paint: since(await heard('paint')), gui: since(await heard('gui')) };
      while (!notes.some(({ what }) => what === 'answer')) await page.keyboard.press('Control+2');
      times.answer = since(await heard('answer'));
      const after = notes.length;
      await sleep(500); // The orders for the tiles of the first page may still be there
      while (!notes.slice(after).some(({ what }) => what === 'tiles')) await sleep(20);
      times.tile = since(await heard('tile'));
      times.photos = since(notes.findLast(({ what }) => what === 'tiles').at);
      times.task = Math.max(0, ...notes.filter(({ what }) => what === 'task').map(({ value }) => value)) / 1000;
      await sleep(1000);
      times.MB = log.reduce((sum, { bytes }) => sum + bytes, 0) / 1e6;
      times.files = log.map(({ path, start, end, bytes, status }) => ({ path, start: since(start), end: since(end), bytes, status }));
      return [times, since];
    };
    let since;
    [result.first, since] = await visit();
    result.loop = await loop(page);
    if (examples.length) {
      const folder = join(profile, 'photos');
      const own = examples.map(name => join(folder, name));
      own.forEach((file, k) => cpSync(join(EXAMPLES, examples[k]), file));
      const [chooser] = await Promise.all([page.waitForEvent('filechooser'), page.keyboard.press('Control+o')]);
      [notes, log.length] = [[], 0];
      const added = Date.now();
      const after = async what => (await heard(what) - added) / 1000;
      const takesFolder = await chooser.element().evaluate(input => input.webkitdirectory);
      await chooser.setFiles(takesFolder ? folder : own);
      await heard('Ended'); // Each photo was looked at, and the question is there
      const looked = await after('Ended');
      await sleep(1500);
      notes = [];
      const agreed = Date.now();
      const passed = async what => (await heard(what) - agreed) / 1000;
      await page.mouse.click(...DOWNLOAD[size]);
      result.own = { looked, boxes: await passed('boxes'), name: await passed('name'), all: await passed('Ended') };
      await page.evaluate(() => { location.hash = '#collages'; });
      const asked = Date.now();
      result.own.collage = (await heard('AllCut') - asked) / 1000;
      result.own.MB = log.reduce((sum, { bytes }) => sum + bytes, 0) / 1e6;
      result.own.files = log.map(({ path, start, end, bytes, status }) => ({ path, start: since(start), end: since(end), bytes, status }));
      [result.own.process, result.own.browser] = most;
    }
    await page.close();
    [result.second] = await visit();
    [result.second.process, result.second.browser] = memory(profile);
    await page.close();
    // Scrolls down and up again. A line at the top would say how smoothly that went; see beaker-gui/web/frames.js.
    page = await context.newPage();
    await page.goto(`${server.address}?frames#photos`);
    await page.waitForFunction(() => window.started);
    await sleep(3000 * slower);
    await page.mouse.move(width / 2, height / 2);
    for (let k = 0; k < 160; k++) {
      await page.mouse.wheel(0, k < 80 ? 30 : -30);
      await sleep(16);
    }
    await page.waitForFunction(() => beaker.report().frames);
    const { perSecond, work, gap } = await page.evaluate(() => beaker.report());
    result.scroll = { perSecond, median: work.median, worst: work.worst, gap: gap.worst };
  } finally {
    clearInterval(watching);
    await context.close();
    slow?.kill?.();
    server.close();
    rmSync(profile, { recursive: true, force: true });
  }
  return result;
}

const median = all => [...all].sort((a, b) => a - b)[Math.floor(all.length / 2)];
const COLUMNS = {
  first: ['paint', 'gui', 'answer', 'tile', 'photos', 'task', 'MB'], second: ['paint', 'gui', 'answer', 'tile', 'photos', 'task', 'MB', 'process'],
  scroll: ['perSecond', 'median', 'worst', 'gap'],
  own: ['looked', 'boxes', 'name', 'all', 'collage', 'MB', 'process', 'browser'],
};
const all = [];
for (const name of list('browsers')) {
  for (const size of list('sizes')) {
    for (const line of list('lines')) {
      for (const slower of list('slower').map(Number)) {
        const runs = [];
        for (let k = 0; k < Number(values.runs); k++) {
          runs.push(await run(name, size, line, slower));
        }
        all.push(...runs);
        const each = runs.map(({ loop }) => loop.toFixed()).join(' ');
        console.log(`\n${name}, ${size}, ${line}, processor ${slower} times slower (loop: ${each} ms; ${availableParallelism()} cores)`);
        for (const [part, columns] of Object.entries(COLUMNS)) {
          if (!runs[0][part]) continue;
          const of = column => median(runs.map(run => run[part][column]));
          console.log(`  ${part.padEnd(6)} ${columns.map(column => `${column} ${of(column).toFixed(of(column) < 100 ? 2 : 0)}`).join('  ')}`);
          if (!values.files) continue;
          for (const { path, start, end, bytes, status } of runs[0][part].files ?? []) {
            console.log(`    ${start.toFixed(2).padStart(7)} to ${end.toFixed(2).padStart(7)}  ${(bytes / 1000).toFixed(1).padStart(8)} kB  ${status}  ${path}`);
          }
        }
        if (values.json) writeFileSync(values.json, JSON.stringify(all));
      }
    }
  }
}
