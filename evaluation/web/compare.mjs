// Measures what a visit costs on our website and on others, on the same slow line and slow processor.
//
//   node compare.mjs OUT [--line poor] [--slower 4] [--runs 3] NAME=SITE ...
//
// A SITE is a URL or the directory of a website. Each run has a new profile and opens the page twice. If a page asks whether
// it may store cookies, a visit that is not measured declines first. OUT gets the measurements (runs.jsonl) and what was on the screen
// (NAME-RUN-VISIT/MILLISECONDS.jpg), from which `compare.py OUT` finds out when the page was there. Look at the pictures, too:
// they may show an advertisement or an error. Please open the pages of others only a few times.

import { spawn } from 'node:child_process';
import { appendFileSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { setTimeout as pause } from 'node:timers/promises';
import { parseArgs } from 'node:util';
import { serve } from '../../beaker-gui/web/serve.mjs';
import { LINES, processes, proxy, sleep } from './slow.mjs';

const { chromium } = createRequire(import.meta.url)('playwright');
const { positionals: [out, ...pages], values } = parseArgs({
  allowPositionals: true,
  options: { line: { type: 'string', default: 'poor' }, slower: { type: 'string', default: '4' }, runs: { type: 'string', default: '3' } },
});
const QUIET = 10_000; // A visit has ended when nothing has arrived for so many milliseconds, and the page has reacted.
const MOST = 150_000;

// The cookies of somebody who has declined all others
async function declined(url) {
  const browser = await chromium.launch();
  const context = await browser.newContext({ locale: 'en-US' });
  const page = await context.newPage();
  await page.goto(url).catch(() => {});
  const button = page.getByRole('button', { name: /^(reject all|do not consent)$/i }).first();
  await button.click({ timeout: 5000 }).then(() => page.waitForTimeout(3000), () => {});
  const cookies = await context.cookies();
  await browser.close();
  return cookies;
}

async function run(name, url, cookies, number) {
  const profile = mkdtempSync(join(tmpdir(), 'visit-'));
  const line = await proxy(LINES[values.line]);
  const context = await chromium.launchPersistentContext(profile, {
    args: ['--enable-unsafe-swiftshader', '--proxy-bypass-list=<-loopback>'],
    proxy: { server: line.address }, viewport: { width: 1440, height: 900 }, locale: 'en-US',
  });
  await context.addCookies(cookies);
  const slow = Number(values.slower) > 1
    && spawn('python3', [join(import.meta.dirname, 'slow.py'), profile, values.slower], { stdio: 'inherit' });
  try {
    for (const visit of ['first', 'second']) {
      const pictures = join(out, `${name}-${number}-${visit}`);
      mkdirSync(pictures, { recursive: true });
      const code = { script: 0, wasm: 0 };
      const count = async response => {
        const type = (await response.headerValue('content-type').catch(() => '')) ?? '';
        const kind = /javascript|ecmascript/.test(type) ? 'script' : /wasm/.test(type) || /\.wasm/.test(response.url()) ? 'wasm' : null;
        if (!kind) return;
        const { responseBodySize } = await response.request().sizes().catch(() => ({ responseBodySize: 0 }));
        code[kind] += Math.max(0, responseBodySize);
      };
      context.on('response', count);
      const page = await context.newPage();
      const devtools = await context.newCDPSession(page);
      const start = Date.now();
      const since = () => Date.now() - start;
      line.bytes = 0;
      devtools.on('Page.screencastFrame', ({ data, sessionId }) => {
        writeFileSync(join(pictures, `${String(since()).padStart(6, '0')}.jpg`), Buffer.from(data, 'base64'));
        devtools.send('Page.screencastFrameAck', { sessionId }).catch(() => {});
      });
      await devtools.send('Page.startScreencast', { format: 'jpeg', quality: 60, maxWidth: 720, maxHeight: 450 });
      page.goto(url, { waitUntil: 'commit', timeout: MOST }).catch(error => console.error(name, error.message));
      // How long the page takes to answer, again and again. It reacts once it no longer takes more than 200 ms.
      let busy = 0, bytes = 0, quiet = since();
      while (since() < MOST && since() < Math.max(quiet, busy) + QUIET) {
        const asked = since();
        await Promise.race([page.evaluate(() => 0).catch(() => {}), pause(MOST, null, { ref: false })]);
        if (since() - asked > 200) busy = since();
        if (line.bytes !== bytes) [bytes, quiet] = [line.bytes, since()];
        await sleep(100);
      }
      const tabs = processes(profile).filter(({ args }) => args.includes('--type=renderer'));
      const result = {
        name, visit, number, line: values.line, slower: Number(values.slower), MB: line.bytes / 1e6, script: code.script / 1e6,
        wasm: code.wasm / 1e6, reacts: busy / 1000, ends: quiet / 1000, memory: tabs.reduce((sum, { size }) => sum + size, 0),
      };
      appendFileSync(join(out, 'runs.jsonl'), `${JSON.stringify(result)}\n`);
      console.log(JSON.stringify(result));
      context.off('response', count);
      await page.close();
    }
  } finally {
    await context.close();
    slow?.kill?.();
    line.close();
    rmSync(profile, { recursive: true, force: true });
  }
}

mkdirSync(out, { recursive: true });
const sites = await Promise.all(pages.map(async page => {
  const [, name, site] = page.match(/^([^=]*)=(.*)$/);
  if (!site.startsWith('http')) return { name, server: await serve(() => site), cookies: [] };
  return { name, url: site, cookies: await declined(site) };
}));
for (let number = 1; number <= Number(values.runs); number++) {
  for (const { name, url, server, cookies } of sites) {
    await run(name, url ?? server.address, cookies, number).catch(error => console.error(name, error.message));
  }
}
for (const { server } of sites) server?.close();
