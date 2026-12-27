// Runs beaker-gui in browsers at desktop and phone size: opens some photos, waits until they are judged, and measures how
// long the page did not respond.
//
//   node window.mjs PKG_DIR MODEL_DIR ORT_DIR PHOTO_DIR SCREENSHOT_DIR [BROWSERS]
//
// PKG_DIR is the output of `build.sh beaker-gui beaker-gui`. The page is a single canvas without elements, so the button's
// position is hard-coded from a screenshot.

import { mkdirSync, readdirSync } from 'node:fs';
import { createRequire } from 'node:module';
import { join } from 'node:path';
import { serve } from './serve.mjs';

const playwright = createRequire(import.meta.url)('playwright');
const [pkg, models, ort, photos, shots, browsers = 'chromium,firefox,webkit'] = process.argv.slice(2);
mkdirSync(shots, { recursive: true });
const server = await serve({ '/': join(import.meta.dirname, '../../beaker-gui/web'), '/pkg/': pkg, '/models/': models, '/ort/': ort });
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
    await page.goto(server.url + '/index.html');
    const started = await page.waitForFunction(() => window.started, null, { timeout: 15000 }).catch(() => null);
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
        window.detected = 0;
        const { detect } = window.beaker;
        window.beaker.detect = async (...input) => { const answer = await detect(...input); window.detected++; return answer; };
        let last = performance.now();
        const frame = now => { window.gaps.push(now - last); last = now; requestAnimationFrame(frame); };
        requestAnimationFrame(frame);
      });
      const start = Date.now();
      await chooser.setFiles(files);
      const done = await page.waitForFunction(count => window.detected >= count, files.length, { timeout: 90000 }).catch(() => null);
      const seconds = (Date.now() - start) / 1000;
      await page.waitForTimeout(1500);
      await shot('photos');
      const gaps = (await page.evaluate(() => window.gaps)).sort((a, b) => b - a);
      console.log(`  ${done ? 'judged' : 'NOT judged'} ${files.length} photos in ${seconds.toFixed(1)} s; longest times without a frame: ${gaps.slice(0, 8).map(gap => gap.toFixed()).join(' ')} ms`);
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
