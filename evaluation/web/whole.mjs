// Runs detect --joints, identify, quality, cull and collage in browsers and with the native program, compares the results, and shows where
// the time goes. Each browser visits the page twice, and finds the models from the first visit in its storage the second
// time. Exits with status 1 if the results differ by more than rounding.
//
//   node whole.mjs PKG_DIR MODEL_DIR RUNTIME_DIR PHOTO_DIR NATIVE_BEAKER [HOW_MANY] [DEVICE] [BROWSERS]
//
// PKG_DIR is made by build.sh, and RUNTIME_DIR by `just web-runtime`. MODEL_DIR contains the ONNX files for browsers as
// <release>/<file>, as the site does. DEVICE is webgpu, threads (the default: the CPU, with half of the cores, but at most 4, and
// in WebKit 1) or thread. For `thread`, the server does not turn on cross-origin isolation. BROWSER_ARGS has arguments for the browsers, separated by
// spaces: Chromium needs some for WebGPU on Linux.

import { execFileSync } from 'node:child_process';
import { mkdtempSync, readdirSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { serve } from './serve.mjs';

const playwright = createRequire(import.meta.url)('playwright');
const [pkg, models, runtime, photos, native, count = '12', device = 'threads', browsers = 'chromium,firefox,webkit'] = process.argv.slice(2);
const names = readdirSync(photos).filter(name => /\.jpg$/.test(name)).sort().slice(0, Number(count));
const paths = names.map(name => join(photos, name));
const SIZE = [1500, 1000];
const options = { encoding: 'utf8', maxBuffer: 1e9 };
const records = text => text.trim().split('\n').map(line => JSON.parse(line));
const timed = (step, work) => {
  const start = performance.now();
  const result = work();
  console.log(`native ${step}: ${((performance.now() - start) / names.length).toFixed()} ms per photo, including startup`);
  return result;
};

const folder = mkdtempSync(join(tmpdir(), 'beaker-'));
const at = name => join(folder, name);
const limit = ['--threads', device === 'thread' ? '1' : '4'];
writeFileSync(at('birds'), timed('detect', () => execFileSync(native, ['detect', '--json', '--joints', '--device', 'cpu', ...limit, ...paths], options)));
writeFileSync(at('named'), timed('identify', () => execFileSync(native, ['identify', '--json', '--device', 'cpu', ...limit, at('birds')], options)));
const scores = records(timed('quality', () => execFileSync(native, ['quality', '--json', '--device', 'cpu', ...limit, ...paths], options)));
const there = records(execFileSync(native, ['cull', '--json', at('named')], options));
timed('collage', () => execFileSync(native, ['collage', '--device', 'cpu', ...limit, '--size', SIZE.join('x'), '--layout', 'packed', '--background', 'transparent', '-o', at('collage.png'), at('birds')], options));

const chance = logit => 1 / (1 + Math.exp(-logit));
const median = values => [...values].sort((a, b) => a - b)[values.length >> 1];
const server = await serve({ '/': import.meta.dirname, '/pkg/': pkg, '/models/': models, '/runtime/': runtime, '/photos/': photos, '/out/': folder }, { isolated: device !== 'thread' });
for (const browser of browsers.split(',')) {
  const context = await playwright[browser].launchPersistentContext(at(browser), { args: process.env.BROWSER_ARGS?.split(' ') });
  for (const visit of ['first', 'second']) await compare(browser, visit, context);
  await context.close();
}
console.log('results in', folder);
server.close();

async function compare(browser, visit, context) {
  const page = await context.newPage();
  page.on('pageerror', error => console.error(browser, String(error)));
  page.on('console', message => console.log(`  ${message.type()}: ${message.text()}`));
  await page.goto(server.url + '/blank.html');
  const result = await page.evaluate(async message => {
    const answer = await new Promise(resolve => {
      const worker = new Worker('/whole-worker.js', { type: 'module' });
      worker.onerror = event => resolve({ error: event.message });
      worker.onmessage = ({ data }) => resolve(data);
      worker.postMessage(message);
    });
    if (!answer.picture) return answer;
    // The fraction of pixels that differ by more than 16 levels on a white background
    const { width, height, rgba } = answer.picture;
    const picture = await createImageBitmap(await (await fetch('/out/collage.png')).blob(), { premultiplyAlpha: 'none', colorSpaceConversion: 'none' });
    const canvas = Object.assign(document.createElement('canvas'), { width: picture.width, height: picture.height });
    const context = canvas.getContext('2d', { willReadFrequently: true });
    context.drawImage(picture, 0, 0);
    const native = context.getImageData(0, 0, picture.width, picture.height).data;
    const same = { size: [width, height], native: [picture.width, picture.height], far: 0 };
    if (native.length === rgba.length) {
      const onWhite = (data, i, k) => 255 + (data[i + k] - 255) * data[i + 3] / 255;
      for (let i = 0; i < rgba.length; i += 4) {
        same.far += [0, 1, 2].some(k => Math.abs(onWhite(native, i, k) - onWhite(rgba, i, k)) > 16);
      }
      same.far /= rgba.length / 4;
    }
    canvas.width = width, canvas.height = height;
    context.putImageData(new ImageData(rgba, width, height), 0, 0);
    answer.png = canvas.toDataURL('image/png');
    answer.picture = same;
    return answer;
  }, { names, device: device === 'webgpu' ? 'webgpu' : 'cpu', size: SIZE });
  await page.close();
  if (result.error) {
    console.log(`${browser}, ${visit} visit: ${result.error}`);
    process.exitCode = 1;
    return;
  }

  const here = records(result.culled);
  const by = Object.fromEntries(here.map(record => [record.photo.split('/').pop(), record]));
  const all = { photos: names.length, sameNumberOfBirds: 0, sameHabitat: 0, birds: 0, sameName: 0, samePose: 0, sameVerdict: 0, sameKeep: 0, sameJoints: 0, boxPixels: 0, confidence: 0, quality: 0, joints: { away: 0, seen: 0, sure: 0 } };
  for (const [i, record] of there.entries()) {
    const other = by[record.photo.split('/').pop()];
    all.quality = Math.max(all.quality, Math.abs(scores[i].quality - other.quality));
    all.sameNumberOfBirds += record.birds.length === other.birds.length;
    all.sameKeep += record.cull?.keep === other.cull?.keep;
    all.sameHabitat += record.habitat?.name === other.habitat?.name;
    record.birds.forEach((bird, i) => {
      const twin = other.birds[i];
      if (!twin) return;
      all.birds++;
      for (const side of ['x1', 'y1', 'x2', 'y2']) all.boxPixels = Math.max(all.boxPixels, Math.abs(bird.bbox[side] - twin.bbox[side]));
      all.confidence = Math.max(all.confidence, Math.abs(bird.confidence - twin.confidence));
      all.sameName += bird.species.scientific === twin.species.scientific;
      all.sameVerdict += bird.sharpness?.verdict === twin.sharpness?.verdict;
      all.samePose += bird.pose?.name === twin.pose?.name;
      all.sameJoints += !!bird.joints === !!twin.joints;
      // Where nobody knows the place, a small difference can move it far
      const length = Math.max(bird.bbox.x2 - bird.bbox.x1, bird.bbox.y2 - bird.bbox.y1);
      const [marks, others] = [bird, twin].map(({ joints }) => joints ? Object.values(joints).flat(2) : []);
      marks.forEach(({ at, seen, sure }, k) => {
        const other = others[k], most = (what, value) => { all.joints[what] = Math.max(all.joints[what], value); };
        if (!other) return;
        most('sure', Math.abs(sure - other.sure));
        if (Math.max(seen, other.seen) < 0) return;
        most('seen', Math.abs(chance(seen) - chance(other.seen)));
        if (sure > 0.5) most('away', Math.hypot(at.x - other.at.x, at.y - other.at.y) / length);
      });
    });
  }
  console.log(`${browser} ${context.browser()?.version() ?? ''}, ${visit} visit, on ${result.device}, ${Math.round(result.memory / 1e6)} MB of beaker's memory`);
  console.log(`  ${result.missed ?? 0} bytes of the detector missing; progress: ${result.progress.join(', ')}`);
  console.log('  compared with native:', JSON.stringify(all));
  const birds = there.reduce((sum, record) => sum + record.birds.length, 0);
  const isSame = all.sameNumberOfBirds === names.length && all.sameKeep === names.length && all.sameHabitat === names.length && all.birds === birds
    && all.sameName === birds && all.sameVerdict === birds && all.samePose === birds
    && all.sameJoints === birds && all.joints.away < 0.005 && Math.max(all.joints.seen, all.joints.sure) < 0.05 && all.boxPixels < 2 && all.confidence < 0.02 && all.quality < 1
    && !(result.picture?.far > 0.1);
  if (!isSame) process.exitCode = 1;
  console.log(isSame ? '  the same' : '  DIFFERENT');
  for (const [step, laps] of Object.entries(result.lap)) {
    console.log(`  ${step}: ${median(laps).toFixed()} ms (median of ${laps.length}; the first: ${laps[0].toFixed()})`);
  }
  if (result.picture) {
    console.log('  collage', JSON.stringify(result.picture));
    writeFileSync(at(`${browser}-${visit}.png`), Buffer.from(result.png.split(',')[1], 'base64'));
  }
}
