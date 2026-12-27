// Runs beaker-gui in browsers at desktop and phone size: opens some photos, waits until it has read the last one, and
// measures how long the page did not respond.
//
//   node window.mjs SITE PHOTO_DIR SCREENSHOT_DIR [BROWSERS]
//
// SITE is the output of `just web-build`, with the models (`python3 scripts/pages.py models SITE`). The page is a single canvas without elements, so the button's
// position is hard-coded from a screenshot.

import { mkdirSync, readdirSync } from 'node:fs';
import { createRequire } from 'node:module';
import { join } from 'node:path';
import { serve } from '../../beaker-gui/web/serve.mjs';

const playwright = createRequire(import.meta.url)('playwright');
const [site, photos, shots, browsers = 'chromium,firefox,webkit'] = process.argv.slice(2);
mkdirSync(shots, { recursive: true });
const server = await serve(() => site);
const files = readdirSync(photos).filter(name => name.endsWith('.jpg')).sort().slice(0, 8).map(name => join(photos, name));
const { hasTouch, ...iPhone } = playwright.devices['iPhone 15'];
const NARROW = { width: 412, height: 839 };
// Browser arguments, context options, and the y coordinate of the button "Open photos…"
const DESKTOP = [[], { viewport: { width: 1280, height: 800 } }, 316];
const PHONE = {
  // Not Playwright's Pixel 7: with an emulated scale factor, Chromium tells eframe a wrong canvas size
  chromium: [['--force-device-scale-factor=2.625', `--window-size=${NARROW.width},${NARROW.height}`], { viewport: null, hasTouch }, 326],
  firefox: [[], { viewport: NARROW }, 326],
  webkit: [[], { ...iPhone, hasTouch }, 295],
};

for (const name of browsers.split(',')) {
  for (const [size, [args, options, y]] of Object.entries({ desktop: DESKTOP, phone: PHONE[name] })) {
    const browser = await playwright[name].launch({
      args: name === 'chromium' ? ['--enable-unsafe-swiftshader', ...args] : [], // WebGL without a GPU
      headless: name !== 'firefox', // Headless Firefox has no WebGL: use xvfb-run
    });
    const context = await browser.newContext(options);
    const page = await context.newPage();
    const problems = new Set();
    page.on('console', message => message.type() === 'error' && problems.add(message.text().slice(0, 300)));
    page.on('pageerror', error => problems.add(String(error).slice(0, 300)));
    const shot = what => page.screenshot({ path: join(shots, `${name}-${size}-${what}.png`) });
    await page.goto(server.address);
    const started = await page.waitForFunction(() => crossOriginIsolated && window.started, null, { timeout: 15000 }).catch(() => null);
    await page.waitForTimeout(1000);
    await shot('start');
    console.log(`${name} ${browser.version()} ${size}: starts in ${(await started?.jsonValue())?.toFixed()} ms; accessibility tree: ${JSON.stringify(await page.locator('body').ariaSnapshot())}`);

    const button = [await page.evaluate(() => innerWidth / 2), y];
    const [chooser] = await Promise.all([
      page.waitForEvent('filechooser', { timeout: 5000 }).catch(() => []),
      options.hasTouch ? page.touchscreen.tap(...button) : page.mouse.click(...button),
    ]);
    if (chooser?.setFiles) {
      await page.evaluate(() => {
        window.gaps = [];
        window.count = 0;
        const { read } = window.beaker;
        window.beaker.read = path => { window.count++; return read(path); }; // It reads a photo after judging the one before
        let last = performance.now();
        const frame = now => { window.gaps.push(now - last); last = now; requestAnimationFrame(frame); };
        requestAnimationFrame(frame);
      });
      const start = Date.now();
      await chooser.setFiles(files);
      const done = await page.waitForFunction(count => window.count >= count, files.length, { timeout: 90000 }).catch(() => null);
      const seconds = (Date.now() - start) / 1000;
      await page.waitForTimeout(4000);
      await shot('photos');
      const gaps = (await page.evaluate(() => window.gaps)).sort((a, b) => b - a);
      console.log(`  ${done ? 'read' : 'did NOT read'} the last of ${files.length} photos after ${seconds.toFixed(1)} s; longest times without a frame: ${gaps.slice(0, 8).map(gap => gap.toFixed()).join(' ')} ms`);
      await page.keyboard.press('ArrowDown');
      await page.waitForTimeout(700);
      await shot('next');
    } else {
      console.log('  no dialog opened');
    }
    for (const problem of problems) console.log('  problem:', problem);
    await browser.close();
  }
}
server.close();
