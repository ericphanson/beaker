// Compares everything that beaker does without a model between browsers and a native build: results and time.
//
//   node parts.mjs PKG_DIR PHOTO_DIR NATIVE_PROGRAM [HOW_MANY] [BROWSERS]
//
// PKG_DIR is the output of `build.sh beaker-web beaker_web`, and NATIVE_PROGRAM is the example `parts` of beaker-web.
// Rounds alternate between browsers, and each step counts with its fastest round.

import { execFileSync } from 'node:child_process';
import { readdirSync } from 'node:fs';
import { createRequire } from 'node:module';
import { join } from 'node:path';
import { serve } from './serve.mjs';

const playwright = createRequire(import.meta.url)('playwright');
const [pkg, photos, native, count = '30', browsers = 'chromium,firefox,webkit'] = process.argv.slice(2);
const ROUNDS = 3;
const names = readdirSync(photos).filter(name => !name.startsWith('.')).sort().slice(0, Number(count));
const server = await serve({ '/': import.meta.dirname, '/pkg/': pkg, '/photos/': photos });

const best = {}; // By browser (or `native`), photo and step
const answers = {};
const note = (place, line) => {
  if (!line.startsWith('{')) {
    (answers[place] ??= []).push(line);
    return;
  }
  const { times, ...answer } = JSON.parse(line);
  (answers[place] ??= []).push(JSON.stringify(answer));
  for (const [step, time] of times) {
    const steps = ((best[place] ??= {})[answer.photo] ??= {});
    steps[step] = Math.min(steps[step] ?? Infinity, time);
  }
};

const pages = {};
for (const browser of browsers.split(',')) {
  const started = await playwright[browser].launch();
  const page = await started.newPage();
  page.on('console', message => console.error(browser, message.text()));
  page.on('pageerror', error => console.error(browser, String(error)));
  await page.goto(server.url + '/blank.html');
  const ready = await page.evaluate(() => new Promise((resolve, reject) => {
    window.worker = new Worker('/parts-worker.js', { type: 'module' });
    worker.onerror = event => reject(new Error(event.message));
    worker.onmessage = ({ data }) => resolve(data.ready);
  }));
  console.log(`${browser} ${started.version()}: ready after ${ready.toFixed()} ms`);
  pages[browser] = { started, page, memory: 0 };
}
for (let round = 0; round < ROUNDS; round++) {
  const lines = execFileSync(native, names.map(name => join(photos, name)), { encoding: 'utf8', maxBuffer: 1e9 });
  lines.trim().split('\n').forEach(line => note('native', line));
  for (const [browser, state] of Object.entries(pages)) {
    for (const name of names) {
      const { line, memory } = await state.page.evaluate(name => new Promise(resolve => {
        worker.onmessage = ({ data }) => resolve(data);
        worker.postMessage(name);
      }), name);
      note(browser, line);
      state.memory = Math.max(state.memory, memory);
    }
  }
}
for (const [browser, { started, memory }] of Object.entries(pages)) {
  const same = answers[browser].filter((line, i) => line === answers.native[i]).length;
  console.log(`${browser}: ${same} of ${answers.native.length} results are identical; ${Math.round(memory / 1e6)} MB of wasm memory`);
  const different = {};
  let most = 0; // The largest relative difference between two numbers
  answers[browser].slice(0, names.length).forEach((line, i) => {
    const native = answers.native[i];
    if (line === native) return;
    const [here, there] = [line, native].map(text => text.startsWith('{') ? JSON.parse(text) : { error: text });
    for (const field of Object.keys({ ...here, ...there })) {
      if (JSON.stringify(here[field]) === JSON.stringify(there[field])) continue;
      (different[field] ??= []).push(names[i]);
      for (const [key, value] of Object.entries(Object(here[field]))) {
        if (typeof value === 'number') most = Math.max(most, Math.abs(value / there[field][key] - 1));
      }
    }
  });
  for (const [field, photos] of Object.entries(different)) {
    console.log(`  ${field} differs in ${photos.length}, such as ${photos.slice(0, 3).join(' ')}`);
  }
  if (most) console.log(`  the largest relative difference is ${most.toExponential(1)}`);
  await started.close();
}
server.close();

const median = values => values.sort((a, b) => a - b)[values.length >> 1];
const steps = Object.keys(Object.values(best.native)[0]);
console.log(['median ms per photo', ...Object.keys(best)].join('\t'));
for (const step of [...steps, 'all']) {
  const of = place => median(Object.values(best[place]).map(times => step === 'all' ? Object.values(times).reduce((a, b) => a + b) : times[step]));
  console.log([step, ...Object.keys(best).map(place => of(place).toFixed(1))].join('\t'));
}
