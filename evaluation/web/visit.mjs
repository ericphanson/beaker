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

import { spawn } from 'node:child_process';
import { cpSync, globSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { availableParallelism, tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { parseArgs } from 'node:util';
import { serve } from '../../beaker-gui/web/serve.mjs';
import { LINES, processes, sleep } from './slow.mjs';

const playwright = createRequire(import.meta.url)('playwright');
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

// Comes after session_web.js and tells the page how long each request to a model takes
const TELLS = `
const steps = new BroadcastChannel('steps');
const { ask } = Helper.prototype;
Helper.prototype.ask = async function (question, ...others) {
  const role = question[1]?.role ?? this.model?.file.role, start = performance.now();
  const answer = await ask.call(this, question, ...others);
  steps.postMessage([role + ' ' + question[0], performance.now() - start]);
  return answer;
};
`;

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
  new BroadcastChannel('steps').onmessage = ({ data: [step, duration] }) => tell('step', now(), { step, duration });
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
        const birds = (kind === 'Analyzed' && value[1].Ok?.birds) || [];
        if (birds.length) first('boxes');
        if (birds.some(bird => bird.species)) first('name');
        if (['Ended', 'AllCut'].includes(kind)) tell(kind);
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
  const sizes = processes(profile).map(({ size }) => size);
  return [Math.max(0, ...sizes), sizes.reduce((sum, size) => sum + size, 0)];
};

async function run(name, size, line, slower) {
  const { width, height, density } = SIZES[size];
  const profile = mkdtempSync(join(tmpdir(), 'visit-'));
  const log = [], connection = {};
  const patched = join(profile, 'site');
  for (const file of globSync('app*/snippets/*/src/session_web.js', { cwd: site })) {
    mkdirSync(join(patched, dirname(file)), { recursive: true });
    writeFileSync(join(patched, file), readFileSync(join(site, file)) + TELLS);
  }
  const server = await serve(path => (path.endsWith('/session_web.js') ? patched : site), 0, { line: connection, log });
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
    const megabytes = () => log.reduce((sum, { bytes }) => sum + bytes, 0) / 1e6;
    const files = since => log.map(({ start, end, ...file }) => ({ ...file, start: (start - since) / 1000, end: (end - since) / 1000 }));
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
      const after = notes.findIndex(({ what }) => what === 'answer');
      await sleep(500); // The orders for the tiles of the first page may still be there
      while (!notes.slice(after).some(({ what }) => what === 'tiles')) await sleep(20);
      times.tile = since(await heard('tile'));
      times.photos = since(notes.findLast(({ what }) => what === 'tiles').at);
      times.task = Math.max(0, ...notes.filter(({ what }) => what === 'task').map(({ value }) => value)) / 1000;
      await sleep(1000);
      return { ...times, MB: megabytes(), files: files(start) };
    };
    result.first = await visit();
    result.loop = await loop(page);
    await page.close();
    result.second = await visit();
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
    if (examples.length) {
      const folder = join(profile, 'photos');
      const own = examples.map(name => join(folder, name));
      own.forEach((file, k) => cpSync(join(EXAMPLES, examples[k]), file));
      const [chooser] = await Promise.all([page.waitForEvent('filechooser'), page.keyboard.press('Control+o')]);
      [notes, log.length] = [[], 0];
      let start = Date.now();
      const after = async what => (await heard(what) - start) / 1000;
      const takesFolder = await chooser.element().evaluate(input => input.webkitdirectory);
      await chooser.setFiles(takesFolder ? folder : own);
      const looked = await after('Ended'); // Then the question comes
      notes = [];
      do { // Until the question is there and hears it
        await sleep(2000 * slower);
        start = Date.now();
        await page.mouse.click(...DOWNLOAD[size]);
        await heard('step', 2000 * slower).catch(() => {});
      } while (!notes.some(({ what }) => what === 'step'));
      result.own = { looked, boxes: await after('boxes'), name: await after('name'), all: await after('Ended') };
      result.own.files = files(start);
      start = Date.now();
      await page.evaluate(() => { location.hash = '#collages'; });
      result.own.collage = await after('AllCut');
      result.own.MB = megabytes();
      result.steps = {}; // In milliseconds
      for (const { value: { step, duration } } of notes.filter(({ what }) => what === 'step')) (result.steps[step] ??= []).push(duration);
      [result.own.process, result.own.browser] = most;
    }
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
