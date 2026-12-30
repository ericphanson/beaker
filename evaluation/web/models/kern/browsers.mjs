import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
const playwright = createRequire(`${process.cwd()}/beaker-gui/web/`)('playwright');
const here = new URL('.', import.meta.url);
const kern = readFileSync(new URL('kern.wasm', here)).toString('base64'), names = JSON.parse(readFileSync(new URL('names.json', here)));
for (const name of process.argv.slice(2)) {
  const browser = await playwright[name].launch(); const page = await browser.newPage();
  const best = await page.evaluate(async ([kern, count, wanted]) => {
    const { instance } = await WebAssembly.instantiate(Uint8Array.from(atob(kern), c => c.charCodeAt(0)));
    const best = Array(count).fill(0), { run } = instance.exports;
    for (let k = 0; k < count; k++) run(k, 100);
    await new Promise(r => setTimeout(r, 2000));
    for (let round = 0; round < 4; round++) for (let k = 0; k < count; k++) { if (!wanted.includes(k)) continue; const t = performance.now(), n = run(k, 1200); best[k] = Math.max(best[k], n / (performance.now() - t) / 1e6); }
    return best;
  }, [kern, names.length, names.map((n, k) => k).filter(k => /^(add|fma) (2|3|4|5|6)x16 u1|2x16 u2/.test(names[k]))]);
  console.log('RATE', name, process.arch, names.map((n, k) => `${n} ${best[k].toFixed(1)}`).filter((_, k) => best[k]).join(', '));
  await browser.close();
}
