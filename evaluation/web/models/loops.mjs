// How fast the inner loops of loops.py are on this processor, in 10^9 multiplications a second: loops.mjs WORK_DIR
import { readFileSync } from 'node:fs';
const [wasm, json] = ['wasm', 'json'].map(ending => readFileSync(`${process.argv[2]}/loops.${ending}`));
const { run } = (await WebAssembly.instantiate(wasm)).instance.exports;
const names = JSON.parse(json);
const best = names.map((_, k) => run(k, 100) && 0); // The first runs make the browser's engine optimize the code
await new Promise(resolve => setTimeout(resolve, 2000));
for (let round = 0; round < 7; round++) {
  names.forEach((_, k) => {
    const start = performance.now();
    const count = run(k, 60);
    best[k] = Math.max(best[k], count / (performance.now() - start) / 1e6);
  });
}
names.forEach((name, k) => console.log(name.padEnd(30), best[k].toFixed(1).padStart(5)));
