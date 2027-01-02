// Build world and browser as in just world-same, then run node beaker-world/examples/flock.mjs.
import { readFile } from 'node:fs/promises';
import { execFileSync } from 'node:child_process';
import assert from 'node:assert/strict';

const target = process.env.CARGO_TARGET_DIR ?? 'target';
const file = await readFile(`${target}/wasm32-unknown-unknown/fast/examples/browser.wasm`);
const { instance } = await WebAssembly.instantiate(file);
const { gather, fly, check_flock } = instance.exports;
function report(label, times) {
  const mean = times.reduce((a, b) => a + b) / times.length;
  const slowest = times.indexOf(Math.max(...times));
  times.sort((a, b) => a - b);
  const median = times[Math.floor(times.length / 2)];
  console.log(`${label} median ${median.toFixed(2)} ms, mean ${mean.toFixed(2)} ms, max ${times.at(-1).toFixed(2)} ms at step ${slowest}`);
}
function compare(n, steps) {
  const native = execFileSync(`${target}/fast/examples/world`, ['flock', n, steps], { encoding: 'utf8' });
  const lines = native.trim().split('\n').map(line => line.split(' '));
  const times = [];
  gather(n);
  for (let i = 0; i < steps; i++) {
    const start = performance.now();
    fly();
    times.push(performance.now() - start);
    assert.equal(BigInt.asUintN(64, check_flock()), BigInt(lines[i][1]), `${n} birds, step ${i}`);
  }
  report(`${n} birds, native`, lines.map(([ms]) => Number(ms)));
  report(`${n} birds, Wasm`, times);
}
if (process.argv.includes('--check')) {
  for (const n of [7, 42, 127]) compare(n, 600);
} else {
  gather(300);
  for (let i = 0; i < 600; i++) fly();
  for (const n of [300, 1000, 3000]) compare(n, 600);
}
