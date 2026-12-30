import { readFileSync } from 'node:fs';
const here = new URL('.', import.meta.url);
const { instance } = await WebAssembly.instantiate(readFileSync(new URL('kern.wasm', here)));
const names = JSON.parse(readFileSync(new URL('names.json', here)));
const best = names.map(() => 0);
for (let k = 0; k < names.length; k++) instance.exports.run(k, 100);
await new Promise(r => setTimeout(r, 1500));
for (let round = 0; round < 7; round++) names.forEach((_, k) => { const t = performance.now(); const n = instance.exports.run(k, 60); best[k] = Math.max(best[k], n / (performance.now() - t) / 1e6); });
console.log('RATE', process.arch, names.map((n, k) => `${n} ${best[k].toFixed(1)}`).join(', '));
