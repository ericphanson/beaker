// Prints the check numbers of random games that are played as WebAssembly, in the same form as `world numbers COUNT` and
// `world play SEED --numbers`. `just world-same` compares both lists.
//
//   node same.mjs browser.wasm 200        the last number of games 0 to 199
//   node same.mjs browser.wasm seed 17    the number of each step of game 17
import { readFile } from 'node:fs/promises';

const [file, count, seed] = process.argv.slice(2);
const { instance } = await WebAssembly.instantiate(await readFile(file));
const { play, number } = instance.exports;
const print = (name, step) => console.log(`${name} ${BigInt.asUintN(64, number(step)).toString(16).padStart(16, '0')}`);
if (count === 'seed') {
  const steps = play(seed);
  for (let step = 0; step < steps; step += 1) print(step, step);
} else {
  for (let game = 0; game < count; game += 1) print(game, play(game) - 1);
}
