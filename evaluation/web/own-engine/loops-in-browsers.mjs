// The loops of ../models/loops.py in a browser: node loops-in-browsers.mjs WORK_DIR BROWSER ...
import { readFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { createRequire } from 'node:module';
const playwright = createRequire(new URL('../../../beaker-gui/web/', import.meta.url))('playwright');
const [folder, ...browsers] = process.argv.slice(2);
const server = createServer((_, response) => response.end('<!DOCTYPE html>')).listen(0, '127.0.0.1');
const all = JSON.parse(readFileSync(`${folder}/loops.json`));
const wasm = readFileSync(`${folder}/loops.wasm`).toString('base64');
const results = [];
for (const name of browsers) {
  const browser = await playwright[name].launch();
  const page = await browser.newPage();
  await page.goto(`http://127.0.0.1:${server.address().port}/`);
  results.push(await page.evaluate(async ([wasm, count]) => {
    const { run } = (await WebAssembly.instantiate(Uint8Array.fromBase64(wasm))).instance.exports;
    const best = Array(count).fill(0);
    best.forEach((_, k) => run(k, 100));
    await new Promise(resolve => setTimeout(resolve, 2000));
    for (let round = 0; round < 8; round++) best.forEach((_, k) => {
      const start = performance.now();
      const done = run(k, 600); // long, because the clock of WebKit is coarse
      best[k] = Math.max(best[k], done / (performance.now() - start) / 1e6);
    });
    return best;
  }, [wasm, all.length]));
  await browser.close();
}
console.log(''.padEnd(24), ...browsers);
all.forEach((name, k) => console.log(name.padEnd(24), ...results.map(best => best[k].toFixed(1).padStart(7))));
server.close();
