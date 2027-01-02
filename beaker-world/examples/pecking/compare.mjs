// Feed the output of `pecking measure START COUNT` to this script.
import { readFile } from 'node:fs/promises';
import { createInterface } from 'node:readline';

const { instance } = await WebAssembly.instantiate(await readFile(process.argv[2]));
let max = 0;
let count = 0;
for await (const line of createInterface({ input: process.stdin })) {
  const [seed, native] = line.split(' ');
  const start = performance.now();
  const result = instance.exports.pecking(Number(seed));
  max = Math.max(max, performance.now() - start);
  if (BigInt.asUintN(64, result) !== BigInt('0x' + native)) throw Error(`Different puzzle for seed ${seed}`);
  count++;
}
if (!count) throw Error('Expected the output of pecking measure');
console.log(`${count} identical puzzles. Ten birds took at most ${max.toFixed(2)} ms in WebAssembly.`);
