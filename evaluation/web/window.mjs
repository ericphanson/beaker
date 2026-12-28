// Runs beaker-gui in browsers at desktop and phone size: adds some photos, reloads the page in the middle of the work, and
// waits until all birds have names. It measures the time between frames and the memory of the browser, checks that nothing
// is computed twice or lost, and saves screenshots.
//
//   node window.mjs SITE PHOTO_DIR SCREENSHOT_DIR [BROWSERS] [SIZES]
//
// SITE is the output of `just web-build`, with the models (`python3 scripts/pages.py models SITE`). The page is a single
// canvas without elements to click on, so this uses the keyboard shortcuts of the GUI.

import { execSync } from 'node:child_process';
import { mkdirSync, mkdtempSync, readdirSync } from 'node:fs';
import { createRequire } from 'node:module';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { serve } from '../../beaker-gui/web/serve.mjs';

const playwright = createRequire(import.meta.url)('playwright');
const [site, photos, shots, browsers = 'chromium,firefox,webkit', sizes = 'desktop,phone'] = process.argv.slice(2);
mkdirSync(shots, { recursive: true });
const server = await serve(() => site);
const files = readdirSync(photos).filter(name => /\.(jpe?g|png|webp)$/i.test(name));
const { hasTouch, ...iPhone } = playwright.devices['iPhone 15'];
const PHONE = { width: 390, height: 844 };
// Browser arguments and context options
const SIZES = {
  desktop: () => [[], { viewport: { width: 1440, height: 900 } }],
  phone: name => ({
    // Not one of Playwright's phones: with an emulated scale factor, Chromium tells eframe a wrong canvas size
    chromium: [['--force-device-scale-factor=3', `--window-size=${PHONE.width},${PHONE.height}`], { viewport: null, hasTouch }],
    firefox: [[], { viewport: PHONE }],
    webkit: [[], { ...iPhone, viewport: PHONE, hasTouch }],
  })[name],
};

// Where the button is on both screens, because elements on a canvas cannot be found by their names
const DOWNLOAD = { desktop: [835, 610], phone: [285, 790] };

// Runs in the page: notes the times between frames, and what the worker of the photos answers.
const observe = () => {
  Object.assign(window, { gaps: [], work: [], known: null, analyzed: {}, seen: {}, ends: [] });
  let last = performance.now();
  const frame = now => { gaps.push([Math.round(now - last), Math.round(now)]); last = now; requestAnimationFrame(frame); };
  requestAnimationFrame(frame);
  // Without a GPU, frames also wait for the emulated one. This is how long beaker itself took for a frame or a message.
  const timed = act => (...details) => {
    const start = performance.now();
    act(...details);
    work.push([Math.round(performance.now() - start), Math.round(start)]);
  };
  const request = requestAnimationFrame.bind(window);
  window.requestAnimationFrame = act => request(timed(act));
  const Native = Worker;
  window.Worker = class extends Native {
    constructor(...details) {
      super(...details);
      window.workers = (window.workers ?? 0) + 1;
      const { set } = Object.getOwnPropertyDescriptor(Native.prototype, 'onmessage');
      Object.defineProperty(this, 'onmessage', { set: act => set.call(this, timed(act)) });
      this.addEventListener('message', ({ data: { text, failed, rests } }) => {
        if (failed) ends.push(`failed: ${failed}`);
        const [, answer] = text ? JSON.parse(text) : [];
        if (!answer) return;
        const [[kind, value]] = Object.entries(answer);
        if (kind === 'Known') window.known = value[0].length;
        if (kind === 'Read') seen[value[0]] = performance.now();
        if (kind === 'Analyzed') (analyzed[value[0]] ??= []).push([Math.round(performance.now()), value[1].Err ?? (value[1].Ok.birds.every(bird => bird.species) ? 'named' : 'found')]);
        if (kind === 'Ended') ends.push(JSON.stringify(value));
      });
    }
  };
};

// The memory of all processes of the browser, in MB
const memory = name => {
  const pattern = { chromium: 'chrom', firefox: 'firefox', webkit: 'WPEWebProcess|WebKitWebProcess' }[name];
  const processes = execSync('ps -eo rss,args', { maxBuffer: 1e8 }).toString().split('\n').filter(line => new RegExp(pattern).test(line) && !line.includes('window.mjs'));
  return Math.round(processes.reduce((sum, line) => sum + parseInt(line), 0) / 1024);
};

for (const name of browsers.split(',')) {
  for (const size of sizes.split(',')) {
    const [args, options] = SIZES[size](name);
    const directory = mkdtempSync(join(tmpdir(), 'browser-'));
    const context = await playwright[name].launchPersistentContext(directory, {
      ...options,
      args: name === 'chromium' ? ['--enable-unsafe-swiftshader', ...args] : [], // WebGL without a GPU
      headless: name !== 'firefox', // Headless Firefox has no WebGL: use xvfb-run
    });
    const page = context.pages()[0] ?? await context.newPage();
    await page.addInitScript(observe);
    const problems = new Set();
    page.on('console', message => ['error', 'warning'].includes(message.type()) && problems.add(message.text().slice(0, 300)));
    page.on('pageerror', error => problems.add(String(error).slice(0, 300)));
    page.on('crash', () => problems.add('THE PAGE CRASHED'));
    const shot = what => page.screenshot({ path: join(shots, `${name}-${size}-${what}.png`) }).catch(error => problems.add(String(error).slice(0, 200)));
    const started = () => page.waitForFunction(() => crossOriginIsolated && window.started, null, { timeout: 20000 }).then(it => it.jsonValue(), () => NaN);
    const say = (...what) => console.log(`${name} ${size}:`, ...what);
    const longest = async since => {
      const [gaps, work] = await page.evaluate(since => [window.gaps, window.work].map(all => all.filter(([, now]) => now > since).map(([gap]) => gap)), since);
      const over = all => `${all.filter(gap => gap > 34).length} over 33 ms, longest ${all.sort((a, b) => b - a).slice(0, 6).join(' ')} ms`;
      return `${gaps.length} frames, ${over(gaps)}; beaker's part: ${over(work)}`;
    };

    await page.goto(server.address);
    say(`${context.browser()?.version() ?? ''} starts in ${(await started()).toFixed()} ms, ${memory(name)} MB`);
    await page.waitForTimeout(2500);
    await shot('1-start');

    const [chooser] = await Promise.all([page.waitForEvent('filechooser', { timeout: 5000 }), page.keyboard.press('Control+o')]);
    let start = await page.evaluate(() => performance.now());
    await chooser.setFiles(photos);
    const reads = page.waitForFunction(count => Object.keys(seen).length >= count, files.length, { timeout: 60000 });
    await reads.catch(() => problems.add('not all photos were read'));
    await page.waitForTimeout(1500);
    await shot('2-question');
    say(`all ${files.length} photos read after ${await page.evaluate(start => Math.round(Math.max(...Object.values(seen)) - start), start)} ms; ${await longest(start)}`);

    // Agree to the download: the last button of the sheet
    start = await page.evaluate(() => performance.now());
    await (size === 'phone' && name !== 'firefox' ? page.touchscreen.tap(...DOWNLOAD.phone) : page.mouse.click(...DOWNLOAD[size]));
    const some = page.waitForFunction(count => Object.values(analyzed).filter(([one]) => one).length >= count, Math.min(3, files.length - 1), { timeout: 90000 });
    await some.catch(() => problems.add('no birds'));
    await shot('3-birds');
    const before = await page.evaluate(() => Object.entries(analyzed).map(([photo, all]) => `${photo}: ${all.map(([time, what]) => `${what} ${time}`).join(', ')}`));
    say(`the first birds: ${before.join('; ')}; started ${Math.round(start)}; ${await longest(start)}`);

    await page.reload();
    await started();
    await page.waitForFunction(() => known !== null, null, { timeout: 10000 }).catch(() => problems.add('nothing is known after the reload'));
    say(`after the reload, ${await page.evaluate(() => known)} photos are known`);
    let most = 0;
    const watch = setInterval(() => { most = Math.max(most, memory(name)); }, 500);
    await page.waitForFunction(() => ends.length, null, { timeout: 180000 }).catch(() => problems.add('the work does not end'));
    clearInterval(watch);
    const after = await page.evaluate(() => Object.entries(analyzed).map(([photo, all]) => `${photo}: ${all.map(([time, what]) => `${what} ${time}`).join(', ')}`));
    say(`then ${after.join('; ')}; ended ${await page.evaluate(() => ends.join())}; at most ${most} MB; ${await longest(0)}`);
    await page.waitForTimeout(2500);
    await shot('4-done');
    for (const [key, place] of [['2', '5-photos'], ['3', '6-series']]) {
      await page.keyboard.press(`Control+${key}`);
      await page.waitForTimeout(1500);
      await shot(place);
    }
    const busy = memory(name);
    await page.waitForTimeout(12000);
    say(`${memory(name)} MB at rest, ${busy} MB before; there were ${await page.evaluate(() => workers)} workers`);
    say(problems.size ? `problems: ${[...problems].join(' | ')}` : 'no problems');
    await context.close();
  }
}
server.close();
