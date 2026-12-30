import { readFileSync } from 'node:fs';
const { instance } = await WebAssembly.instantiate(readFileSync(process.argv[2]));
const names = ['add2x16', 'fma2x16', 'add3x16', 'fma3x16', 'add4x16', 'fma4x16', 'fma6x16', 'add4x8', 'fma4x8', 'add6x8', 'fma6x8'];
const best = names.map(() => 0);
for (let k = 0; k < names.length; k++) instance.exports.run(k, 200);
await new Promise(r => setTimeout(r, 300));
for (let round = 0; round < 7; round++) names.forEach((_, k) => { const t = performance.now(); const n = instance.exports.run(k, 150); best[k] = Math.max(best[k], n / (performance.now() - t) / 1e6); });
console.log(process.arch, names.map((n, k) => `${n} ${best[k].toFixed(1)}`).join('  '), 'GMAC/s');
