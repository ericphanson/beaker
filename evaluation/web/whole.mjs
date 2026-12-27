// Runs detect, identify, cull and collage in browsers and with the native program, compares the results, and shows where
// the time goes.
//
//   node whole.mjs PKG_DIR MODEL_DIR ORT_DIR PHOTO_DIR NATIVE_BEAKER [HOW_MANY] [THREADS] [BROWSERS] [nocollage]
//
// MODEL_DIR has the files that beaker downloads, as detector.onnx, species.onnx and cutout.onnx. With more than one
// thread, the server turns on cross-origin isolation.

import { execFileSync } from 'node:child_process';
import { mkdtempSync, readdirSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { serve } from './serve.mjs';

const playwright = createRequire(import.meta.url)('playwright');
const [pkg, models, ort, photos, native, count = '12', threads = '1', browsers = 'chromium,firefox,webkit', nocollage] = process.argv.slice(2);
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
const limit = ['--threads', threads];
writeFileSync(at('birds'), timed('detect', () => execFileSync(native, ['detect', '--json', '--device', 'cpu', ...limit, ...paths], options)));
writeFileSync(at('named'), timed('identify', () => execFileSync(native, ['identify', '--json', '--device', 'cpu', ...limit, at('birds')], options)));
const there = records(execFileSync(native, ['cull', '--json', at('named')], options));
if (!nocollage) timed('collage', () => execFileSync(native, ['collage', '--device', 'cpu', ...limit, '--size', SIZE.join('x'), '--background', 'transparent', '-o', at('collage.png'), at('birds')], options));

const median = values => [...values].sort((a, b) => a - b)[values.length >> 1];
const server = await serve({ '/': import.meta.dirname, '/pkg/': pkg, '/models/': models, '/ort/': ort, '/photos/': photos, '/out/': folder }, { isolated: Number(threads) > 1 });
for (const browser of browsers.split(',')) {
  const started = await playwright[browser].launch();
  const page = await started.newPage();
  page.on('pageerror', error => console.error(browser, String(error)));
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
  }, { names, threads: Number(threads), size: SIZE, collage: !nocollage });
  if (result.error) {
    console.log(`${browser} ${started.version()}: ${result.error}`);
    await started.close();
    continue;
  }

  const here = records(result.culled);
  const by = Object.fromEntries(here.map(record => [record.photo.split('/').pop(), record]));
  const all = { photos: names.length, sameNumberOfBirds: 0, birds: 0, sameName: 0, sameVerdict: 0, sameKeep: 0, boxPixels: 0, confidence: 0 };
  for (const record of there) {
    const other = by[record.photo.split('/').pop()];
    all.sameNumberOfBirds += record.birds.length === other.birds.length;
    all.sameKeep += record.cull?.keep === other.cull?.keep;
    record.birds.forEach((bird, i) => {
      const twin = other.birds[i];
      if (!twin) return;
      all.birds++;
      for (const side of ['x1', 'y1', 'x2', 'y2']) all.boxPixels = Math.max(all.boxPixels, Math.abs(bird.bbox[side] - twin.bbox[side]));
      all.confidence = Math.max(all.confidence, Math.abs(bird.confidence - twin.confidence));
      all.sameName += bird.species.scientific === twin.species.scientific;
      all.sameVerdict += bird.sharpness?.verdict === twin.sharpness?.verdict;
    });
  }
  console.log(`${browser} ${started.version()}, ${threads} threads, isolated: ${result.isolated}, ${Math.round(result.memory / 1e6)} MB of beaker's memory`);
  console.log('  compared with native:', JSON.stringify(all));
  for (const [step, laps] of Object.entries(result.lap)) {
    const inModel = result.inModels[step];
    console.log(`  ${step}: ${median(laps).toFixed()} ms${inModel ? `, ${median(inModel).toFixed()} of them in the model` : ''} (median of ${laps.length})`);
  }
  if (result.picture) {
    console.log('  collage', JSON.stringify(result.picture));
    writeFileSync(at(`${browser}.png`), Buffer.from(result.png.split(',')[1], 'base64'));
  }
  await started.close();
}
console.log('results in', folder);
server.close();
